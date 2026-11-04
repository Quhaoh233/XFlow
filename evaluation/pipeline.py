from __future__ import annotations

from typing import Any

from evaluation.metrics.catalog import ensure_metric_loaded
from evaluation.adapters.catalog import ensure_eval_adapter_loaded
from evaluation.samplers.catalog import ensure_sampler_loaded
from utils.registry import METRIC_REGISTRY, EVAL_ADAPTER_REGISTRY, SAMPLER_REGISTRY


def compute_metrics(
    *,
    cfg: Any,
    dataloader: Any,
    model: Any,
    solver: Any,
    conditioner: Any,
    device: str,
    metrics: list[str],
    fid_num_samples: int | None = None,
) -> dict[str, float]:
    """
    Compute requested image metrics and return a flat dict.

    ``fid_num_samples``: when set, FID uses this many real/fake images. When ``None``,
    FID uses ``cfg.fid_num_samples_train`` (smaller default for in-training monitoring).
    """

    out: dict[str, float] = {}
    if not metrics:
        return out

    if "fid" in metrics:
        eval_adapter_key = str(getattr(cfg, "eval_adapter", "image"))
        sampler_key = str(getattr(cfg, "sampler", "fm_image"))

        ensure_eval_adapter_loaded(eval_adapter_key)
        ensure_sampler_loaded(sampler_key)
        ensure_metric_loaded("fid")

        adapter = EVAL_ADAPTER_REGISTRY.get(eval_adapter_key)(cfg)
        sampler = SAMPLER_REGISTRY.get(sampler_key)(cfg)
        metric = METRIC_REGISTRY.get("fid")(cfg)

        if fid_num_samples is not None:
            n = int(fid_num_samples)
        else:
            n = int(getattr(cfg, "fid_num_samples_train", 5000))
        bs = int(getattr(cfg, "fid_batch_size", 50))
        steps = int(getattr(cfg, "sample_steps", 10))

        reals = adapter.collect_real(dataloader, device=device, num_samples=n, batch_size=bs)
        fakes = sampler.generate_fake(
            dataloader=dataloader,
            model=model,
            solver=solver,
            conditioner=conditioner,
            device=device,
            num_samples=n,
            batch_size=bs,
            steps=steps,
        )

        fid_out = metric.compute(reals, fakes, device, batch_size=bs)
        for k, v in fid_out.items():
            try:
                out[k] = float(v)
            except Exception:
                pass

    return out
