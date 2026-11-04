"""Resolve ``pred_target`` and shared FM / endpoint helpers."""

from __future__ import annotations

from typing import Any

import torch

from paths.score import broadcast_time

_VALID = frozenset({"velocity", "x1"})


def resolve_pred_target(cfg: Any) -> str:
    """``velocity`` (default) or ``x1`` (endpoint prediction)."""
    mode = str(getattr(cfg, "pred_target", "velocity")).lower()
    if mode not in _VALID:
        raise ValueError(
            f"pred_target must be one of {sorted(_VALID)}, got {mode!r}."
        )
    return mode


def supervision_target(batch: dict, path_out: dict, pred_target: str) -> torch.Tensor:
    """MSE target for the FM term."""
    if pred_target == "x1":
        return batch["x1"]
    return path_out["target"]


def x1_hat_from_pred(
    pred: torch.Tensor,
    path_out: dict,
    *,
    pred_target: str,
) -> torch.Tensor:
    """Endpoint estimate for diagnostics."""
    if pred_target == "x1":
        return pred
    xt = path_out["xt"]
    t = path_out["t"]
    t_b = broadcast_time(t, xt)
    return xt + (1.0 - t_b) * pred
