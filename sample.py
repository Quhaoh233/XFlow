"""
Load a checkpoint and generate a "real vs. fake" comparison image.

This script does NOT train. It uses the configured solver to integrate the learned vector field
from Gaussian noise ``x0`` to an approximation of the data distribution ``x1``.
"""
import argparse
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from config import load_config
from solvers.constraints import physics_sample_kwargs
from utils.pred_target import resolve_pred_target
from utils import (
    set_seed,
    build_components,
    add_common_args,
    args_to_overrides,
    load_checkpoint,
    ensure_dir,
    plot_flow_comparison,
)


def parse_args():
    """Parse CLI args for checkpoint sampling."""
    parser = argparse.ArgumentParser(
        description="Sample from a trained Flow Matching model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser = add_common_args(parser)
    parser.add_argument("--ckpt", type=str, required=True, help="Checkpoint path (.pth)")
    parser.add_argument(
        "--save_name",
        type=str,
        default="sample_from_ckpt.png",
        help="Output image filename (saved under cfg.output_dir/samples_from_ckpt/)",
    )
    parser.add_argument(
        "--constraint",
        type=str,
        default=None,
        help="Physics constraint name for physics_constrained solver (e.g. sphere)",
    )
    parser.add_argument(
        "--sphere_r2",
        type=float,
        default=None,
        help="Sphere constraint radius squared; default N = flattened dim of x",
    )
    parser.add_argument(
        "--constraint_lam",
        type=float,
        default=0.1,
        help="Penalty weight for physics_constrained solver",
    )
    parser.add_argument(
        "--constraint_tol",
        type=float,
        default=1e-2,
        help="Final ||h(x)|| tolerance for physics_constrained solver",
    )
    parser.add_argument(
        "--constraint_penalty_lr",
        type=float,
        default=0.01,
        help="Penalty gradient step size for physics_constrained solver",
    )
    return parser.parse_args()


@torch.no_grad()
def main():
    """Restore weights, sample a batch, and save an image."""
    args = parse_args()
    overrides = args_to_overrides(args)
    if args.constraint is not None:
        overrides["constraint"] = args.constraint
    if args.sphere_r2 is not None:
        overrides["sphere_r2"] = args.sphere_r2
    overrides["constraint_lam"] = float(args.constraint_lam)
    overrides["constraint_tol"] = float(args.constraint_tol)
    overrides["constraint_penalty_lr"] = float(args.constraint_penalty_lr)
    cfg = load_config(args.config, overrides=overrides)
    print("config:", cfg)

    set_seed(cfg.seed)

    built = build_components(cfg)
    model = built["model"]
    solver = built["solver"]
    dataloader = built["dataloader"]
    conditioner = built.get("conditioner", None)

    try:
        checkpoint = load_checkpoint(args.ckpt, model=model, conditioner=conditioner, map_location=cfg.device, strict=True)
    except RuntimeError as exc:
        msg = str(exc)
        if "state_dict" not in msg:
            raise
        print(
            "Warning: retrying checkpoint load with strict=False (see evaluate.py / matching conditioner)."
        )
        checkpoint = load_checkpoint(args.ckpt, model=model, conditioner=conditioner, map_location=cfg.device, strict=False)

    print(f"loaded checkpoint batch={checkpoint['batch']}")

    model.eval()

    real_batch = dataloader.sample_batch(cfg.sample_batch_size, cfg.device)
    real_x1 = real_batch["x1"]
    cond = None
    uncond_cond = None
    if conditioner is not None and "label" in real_batch:
        if hasattr(conditioner, "eval"):
            conditioner.eval()
        cond_batch, _ = conditioner({"label": real_batch["label"]}, {})
        cond = cond_batch.get("cond")
        if hasattr(conditioner, "null_embed") and cond is not None:
            uncond_cond = conditioner.null_embed.to(cond.device).expand_as(cond)

    x0 = torch.randn_like(real_x1)
    physics_kwargs = physics_sample_kwargs(cfg)
    sample_out = solver.sample(
        model=model,
        x0=x0,
        steps=cfg.sample_steps,
        device=cfg.device,
        cond=cond,
        uncond_cond=uncond_cond,
        guidance_scale=float(getattr(cfg, "guidance_scale", 1.0)),
        pred_target=resolve_pred_target(cfg),
        **physics_kwargs,
    )
    fake_x1 = sample_out["x1_hat"]

    save_dir = os.path.join(cfg.output_dir, "samples_from_ckpt")
    ensure_dir(save_dir)
    save_path = os.path.join(save_dir, args.save_name)

    plot_flow_comparison(real_x1, fake_x1, save_path, title=f"checkpoint batch {checkpoint['batch']}")
    print(f"sample plot saved to {save_path}")


if __name__ == "__main__":
    main()
