from __future__ import annotations
import torch
import torch.nn as nn
from utils.registry import CONDITIONER_REGISTRY

@CONDITIONER_REGISTRY.register("cfg")
class CFGConditioner(nn.Module):
    """
    Turns integer class labels into a continuous conditioning vector `cond`.

    Expected batch fields:
      - batch[cfg.cond_source] (default: "label"): int tensor of shape [B] or [B, 1]

    Writes:
      - batch["cond"]: float tensor of shape [B, cfg.cond_dim]
    """

    def __init__(self, cfg):
        super().__init__()
        self.cond_source = str(getattr(cfg, "cond_source", "label"))
        self.num_classes = int(getattr(cfg, "num_classes", 10))
        self.cond_dim = int(getattr(cfg, "cond_dim", 128))
        self.drop_ratio = float(getattr(cfg, "drop_ratio", 0.0))

        self.embed = nn.Embedding(self.num_classes, self.cond_dim)
        self.null_embed = nn.Parameter(torch.zeros(self.cond_dim))

    def forward(self, batch: dict, path_out: dict):
        if self.cond_source not in batch:
            raise KeyError(
                f"LabelEmbedConditioner expected batch[{self.cond_source!r}] but keys are: {list(batch.keys())}"
            )
        y = batch[self.cond_source]
        if not torch.is_tensor(y):
            y = torch.as_tensor(y)
        if y.dim() == 2 and y.shape[1] == 1:
            y = y[:, 0]
        y = y.long()
        # Ensure label indices are on same device as embedding weights.
        y = y.to(self.embed.weight.device)

        cond = self.embed(y)
        # Training-time condition dropping (classifier-free): with probability `drop_ratio`,
        # replace the conditioning vector with a learned null embedding.
        if self.training and self.drop_ratio > 0:
            drop = torch.rand(cond.shape[0], device=cond.device) < self.drop_ratio
            if drop.any():
                cond = cond.clone()
                cond[drop] = self.null_embed.to(cond.device)

        batch["cond"] = cond
        return batch, path_out

    __call__ = forward

