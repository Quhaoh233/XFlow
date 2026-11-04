"""
Standard loss: MSE between ``pred`` and the supervision target.

``pred_target: velocity`` → MSE(pred, path_out["target"])
``pred_target: x1``      → MSE(pred, batch["x1"])
"""
from __future__ import annotations

from typing import Any

import torch.nn as nn

from utils.pred_target import resolve_pred_target, supervision_target
from utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register("std")
class StdLoss(nn.Module):
    """MSE between model ``pred`` and the supervision target implied by ``pred_target``."""

    def __init__(self, cfg: Any = None):
        super().__init__()
        self.pred_target = resolve_pred_target(cfg) if cfg is not None else "velocity"
        self.criterion = nn.MSELoss()

    def forward(self, model_out: dict, batch: dict, path_out: dict):
        target = supervision_target(batch, path_out, self.pred_target)
        loss = self.criterion(model_out["pred"], target)
        return {
            "loss_total": loss,
        }
