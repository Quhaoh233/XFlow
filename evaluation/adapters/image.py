from __future__ import annotations

import torch

from utils.registry import EVAL_ADAPTER_REGISTRY


@EVAL_ADAPTER_REGISTRY.register("image")
class ImageEvalAdapter:
    """
    Adapter for image dataloaders that yield ``{'x1': [B,C,H,W]}`` (and optional label).

    Provides CPU tensors for evaluators (FID/IS/etc).
    """

    def __init__(self, cfg):
        self.cfg = cfg

    @torch.no_grad()
    def collect_real(self, dataloader, *, device: str, num_samples: int, batch_size: int) -> torch.Tensor:
        chunks: list[torch.Tensor] = []
        total = 0
        pbar = None
        if bool(getattr(self.cfg, "progress_bar", True)):
            try:
                from tqdm.auto import tqdm

                pbar = tqdm(total=num_samples, desc="FID real", leave=False)
            except Exception:
                pbar = None

        try:
            while total < num_samples:
                bsz = min(batch_size, num_samples - total)
                batch = dataloader.sample_batch(bsz, device)
                x = batch["x1"].detach().cpu()
                chunks.append(x)
                total += int(x.shape[0])
                if pbar is not None:
                    pbar.update(int(x.shape[0]))
        finally:
            if pbar is not None:
                pbar.close()
        out = torch.cat(chunks, dim=0)
        return out[:num_samples]

