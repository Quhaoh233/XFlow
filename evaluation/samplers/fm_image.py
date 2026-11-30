from __future__ import annotations

import torch

from solvers.constraints import solver_sample_kwargs
from utils.pred_target import resolve_pred_target
from utils.tensor_shape import flatten_x1_for_model, unflatten_x1_for_images
from utils.registry import SAMPLER_REGISTRY


@SAMPLER_REGISTRY.register("fm_image")
class FMImageSampler:
    """
    Flow-Matching image sampler using the project's solver interface.

    Uses the same conditioning convention as ``trainer.sample_and_plot``:
    if batch contains ``label``, build ``cond`` via conditioner and pass to solver.
    """

    def __init__(self, cfg):
        self.cfg = cfg

    @torch.no_grad()
    def generate_fake(
        self,
        *,
        dataloader,
        model,
        solver,
        conditioner,
        device: str,
        num_samples: int,
        batch_size: int,
        steps: int,
    ) -> torch.Tensor:
        chunks: list[torch.Tensor] = []
        total = 0
        pbar = None
        if bool(getattr(self.cfg, "progress_bar", True)):
            try:
                from tqdm.auto import tqdm

                pbar = tqdm(total=num_samples, desc="FID fake", leave=False)
            except Exception:
                pbar = None

        model.eval()
        if hasattr(conditioner, "eval"):
            conditioner.eval()

        try:
            while total < num_samples:
                bsz = min(batch_size, num_samples - total)
                batch = dataloader.sample_batch(bsz, device)
                x1 = flatten_x1_for_model(batch["x1"], self.cfg)

                cond = None
                uncond_cond = None
                if "label" in batch:
                    cond_batch, _ = conditioner({"label": batch["label"]}, {})
                    cond = cond_batch.get("cond")
                    if hasattr(conditioner, "null_embed") and cond is not None:
                        uncond_cond = conditioner.null_embed.to(cond.device).expand_as(cond)

                x0 = torch.randn_like(x1)
                extra_solver_kwargs = solver_sample_kwargs(self.cfg)
                out = solver.sample(
                    model=model,
                    x0=x0,
                    steps=int(steps),
                    device=device,
                    cond=cond,
                    uncond_cond=uncond_cond,
                    guidance_scale=float(getattr(self.cfg, "guidance_scale", 1.0)),
                    pred_target=resolve_pred_target(self.cfg),
                    **extra_solver_kwargs,
                )["x1_hat"]
                out = unflatten_x1_for_images(out, self.cfg)
                chunks.append(out.detach().cpu())
                total += int(out.shape[0])
                if pbar is not None:
                    pbar.update(int(out.shape[0]))
        finally:
            if pbar is not None:
                pbar.close()

        return torch.cat(chunks, dim=0)[:num_samples]

