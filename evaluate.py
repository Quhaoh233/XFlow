"""
Load a checkpoint and compute FID via ``evaluation.pipeline.compute_metrics`` (same path as in-training validation).

Requires: torchvision (Inception v3), scipy.

Example: ``python evaluate.py --config configs/config.yaml --ckpt outputs/exp/checkpoints/xxx.pth``
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import load_config
from evaluation.pipeline import compute_metrics
from utils import add_common_args, args_to_overrides, load_checkpoint, set_seed
from utils.build import build_components


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate Flow Matching (FID)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p = add_common_args(p)
    p.add_argument("--ckpt", type=str, required=True, help="Checkpoint .pth")
    p.add_argument("--metric", type=str, default="fid", help="Only 'fid' is implemented")
    p.add_argument("--fid_num_samples", type=int, default=None)
    p.add_argument("--fid_batch_size", type=int, default=None)
    p.add_argument("--fid_real_split", type=str, default=None, choices=["train", "test"])
    return p.parse_args()


def _apply_cli_overrides(cfg, args):
    if args.fid_num_samples is not None:
        cfg.fid_num_samples = int(args.fid_num_samples)
    if args.fid_batch_size is not None:
        cfg.fid_batch_size = int(args.fid_batch_size)
    if args.fid_real_split is not None:
        cfg.fid_real_split = str(args.fid_real_split)
    if getattr(cfg, "dataset", None) != "mnist":
        return
    split = str(getattr(cfg, "fid_real_split", "test")).lower()
    if split == "test":
        cfg.mnist_train = False
    elif split == "train":
        cfg.mnist_train = True
    else:
        raise ValueError(f"fid_real_split must be 'train' or 'test', got {split!r}")


def _load_ckpt(path: str, model, device: str, conditioner=None):
    try:
        return load_checkpoint(path, model=model, conditioner=conditioner, map_location=device, strict=True)
    except RuntimeError as exc:
        msg = str(exc).lower()
        if "state_dict" not in msg and "loading state_dict" not in msg:
            raise
        print("Warning: strict checkpoint load failed; retrying strict=False.")
        return load_checkpoint(path, model=model, conditioner=conditioner, map_location=device, strict=False)


def main():
    args = parse_args()
    if args.metric != "fid":
        raise ValueError(f"Only metric='fid' is supported; got {args.metric!r}")

    cfg = load_config(args.config, overrides=args_to_overrides(args))
    _apply_cli_overrides(cfg, args)
    set_seed(cfg.seed)

    built = build_components(cfg)
    model = built["model"]
    conditioner = built["conditioner"]
    ckpt = _load_ckpt(args.ckpt, model, cfg.device, conditioner=conditioner)
    print(f"Loaded checkpoint batch={ckpt['batch']}")
    if str(getattr(cfg, "conditioner", "none")) != "none":
        if "conditioner_state_dict" in ckpt:
            print("Loaded conditioner_state_dict from checkpoint.")
        else:
            print("Note: conditioner is rebuilt from config; its weights are not in the checkpoint.")

    n = int(getattr(cfg, "fid_num_samples", 10000))
    print(
        f"FID: n={n} split={cfg.fid_real_split} steps={cfg.sample_steps} "
        f"adapter={cfg.eval_adapter!r} sampler={cfg.sampler!r}"
    )
    out = compute_metrics(
        cfg=cfg,
        dataloader=built["dataloader"],
        model=model,
        solver=built["solver"],
        conditioner=built["conditioner"],
        device=cfg.device,
        metrics=["fid"],
        fid_num_samples=n,
    )
    print("Results:", out)


if __name__ == "__main__":
    main()
