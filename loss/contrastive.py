"""
Contrastive Flow Matching loss (Eq. 45).

On top of the standard velocity matching term, subtract λ times an alignment term between
model velocity and conditional velocity at a negative endpoint, so trajectories from
different samples are easier to distinguish.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from utils.registry import LOSS_REGISTRY


def _mse_per_sample(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-sample MSE; returns shape ``[B]``."""
    diff = (a - b).reshape(a.shape[0], -1)
    return diff.pow(2).mean(dim=1)


def _negative_indices(
    batch_size: int,
    device: torch.device,
    *,
    labels: torch.Tensor | None = None,
    mode: str = "diff_class",
) -> torch.Tensor:
    """
    Pick a negative index for each sample with ``neg_idx[i] != i`` when ``B > 1``.

    ``diff_class``: prefer a different class; fall back to random permutation if none exist in the batch.
    ``shuffle``: random permutation of ``x1`` with fixed points corrected.
    """
    if batch_size <= 1:
        return torch.zeros(batch_size, dtype=torch.long, device=device)

    if mode == "diff_class" and labels is not None:
        y = labels.reshape(batch_size).to(device)
        neg_idx = torch.empty(batch_size, dtype=torch.long, device=device)
        for i in range(batch_size):
            mask = torch.arange(batch_size, device=device) != i
            diff_class = mask & (y != y[i])
            candidates = diff_class.nonzero(as_tuple=True)[0]
            if candidates.numel() == 0:
                candidates = mask.nonzero(as_tuple=True)[0]
            j = candidates[torch.randint(candidates.numel(), (1,), device=device)]
            neg_idx[i] = j
        return neg_idx

    perm = torch.randperm(batch_size, device=device)
    arange = torch.arange(batch_size, device=device)
    same = perm == arange
    if same.any():
        idx = same.nonzero(as_tuple=True)[0]
        for i in idx.tolist():
            j = (int(i) + 1) % batch_size
            perm[i], perm[j] = perm[j].clone(), perm[i].clone()
    return perm


@LOSS_REGISTRY.register("contrastive")
class ContrastiveLoss(nn.Module):
    """
    L = E[ ||v_θ(x) − u_t(x|x₁)||² − λ ||v_θ(x) − u_t(x|x̃)||² ].

    Sampling matches the training loop: ``x`` comes from ``path_out`` (i.e. ``x ~ p_t(x|x₁)``),
    ``x̃`` is an in-batch negative distinct from ``x₁``; negative-endpoint conditional velocity
    is computed by the same ``path`` at ``(x₀, x̃, t)``.
    """

    def __init__(
        self,
        path=None,
        cfg=None,
        *,
        contrastive_lambda: float | None = None,
        neg_mode: str | None = None,
    ):
        super().__init__()
        if path is None:
            raise ValueError(
                "ContrastiveLoss requires `path` (probability-path instance). "
                "Instantiate via build_components, which passes path for loss='contrastive'."
            )
        self.path = path
        lam = contrastive_lambda
        if lam is None and cfg is not None:
            lam = getattr(cfg, "contrastive_lambda", 0.2)
        self.lam = float(lam if lam is not None else 0.2)

        mode = neg_mode
        if mode is None and cfg is not None:
            mode = getattr(cfg, "contrastive_neg_mode", "diff_class")
        self.neg_mode = str(mode if mode is not None else "diff_class")
        self.cond_source = str(getattr(cfg, "cond_source", "label")) if cfg is not None else "label"

    def forward(self, model_out: dict, batch: dict, path_out: dict):
        pred = model_out["pred"]
        target_pos = path_out["target"]

        x1 = batch["x1"]
        x0 = batch["x0"]
        t = path_out["t"]
        b = x1.shape[0]

        labels = batch.get("label")
        if labels is None:
            labels = batch.get(self.cond_source)

        neg_idx = _negative_indices(
            b,
            x1.device,
            labels=labels,
            mode=self.neg_mode,
        )
        x_tilde = x1[neg_idx]
        target_neg = self.path.build(x0=x0, x1=x_tilde, t=t)["target"]

        loss_pos = _mse_per_sample(pred, target_pos)
        loss_neg = _mse_per_sample(pred, target_neg)
        loss_per = loss_pos - self.lam * loss_neg
        loss_total = loss_per.mean()

        return {
            "loss_total": loss_total,
            "loss_contrastive": (self.lam * loss_neg).mean(),
        }
