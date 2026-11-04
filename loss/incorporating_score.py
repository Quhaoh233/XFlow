"""
Incorporating Score Matching (Eqs. 43–44).

Velocity term: MSE(v_θ, u_t(x|x_1)).
Score term: map model velocity v_θ through the current path's ``velocity_to_score`` to get s_θ,
then score matching. To avoid numerical instability at β_t≈0 on Gaussian probability paths,
the default uses the noise-prediction form from Example 23 (Holderrieth & Erives, 2026):
ε_θ(x_t) = −β_t s_θ(x_t), target ε = (x_t − α_t x_1)/β_t,
and ||ε_θ − ε||² (optionally scaled by λ(t)²).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from utils.registry import LOSS_REGISTRY


def _mse_per_sample(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-sample MSE; returns shape ``[B]``."""
    diff = (a - b).reshape(a.shape[0], -1)
    return diff.pow(2).mean(dim=1)


def _lambda_weight(t: torch.Tensor, mode: str) -> torch.Tensor:
    """λ(t); default ``sqrt_t1mt`` → √(t(1−t))."""
    if mode == "sqrt_t1mt":
        return torch.sqrt((t * (1.0 - t)).clamp_min(0.0))
    if mode == "one":
        return torch.ones_like(t)
    raise ValueError(f"Unknown score_lambda_mode: {mode!r}")


def _require_path_score_api(path) -> None:
    if not callable(getattr(path, "conditional_score", None)):
        raise TypeError(
            f"Path {type(path).__name__} must implement conditional_score(xt, x1, t)."
        )
    if not callable(getattr(path, "velocity_to_score", None)):
        raise TypeError(
            f"Path {type(path).__name__} must implement velocity_to_score(velocity, x1, t)."
        )


@LOSS_REGISTRY.register("incorporating_score")
class IncorporatingScoreLoss(nn.Module):
    """
    L = ||v_θ − u_t(x|x₁)||² + λ(t)² ||s_θ(v_θ) − ∇ log p_t(x|x₁)||².

    ``s_θ`` comes from ``path.velocity_to_score(model_out['pred'], x1, t)``;
    no separate score head. ``∇ log p_t(x|x₁)`` is from ``path.conditional_score``.
    """

    def __init__(
        self,
        path=None,
        cfg=None,
        *,
        score_lambda_mode: str | None = None,
        score_param: str | None = None,
    ):
        super().__init__()
        if path is None:
            raise ValueError(
                "IncorporatingScoreLoss requires `path`. "
                "Instantiate via build_components with loss='incorporating_score'."
            )
        _require_path_score_api(path)
        self.path = path
        mode = score_lambda_mode
        if mode is None and cfg is not None:
            mode = getattr(cfg, "score_lambda_mode", "sqrt_t1mt")
        self.score_lambda_mode = str(mode if mode is not None else "sqrt_t1mt")
        sp = score_param
        if sp is None and cfg is not None:
            sp = getattr(cfg, "score_param", "epsilon")
        # "epsilon": Example 23 noise-pred formulation; "score": raw score MSE.
        self.score_param = str(sp if sp is not None else "epsilon")

    def forward(self, model_out: dict, batch: dict, path_out: dict):
        pred_v = model_out["pred"]
        target_v = path_out["target"]
        xt = path_out["xt"]
        x1 = batch["x1"]
        t = path_out["t"]

        loss_fm = _mse_per_sample(pred_v, target_v)

        pred_s = self.path.velocity_to_score(
            pred_v, x1, t, xt=xt, path_out=path_out
        )
        if self.score_param == "epsilon":
            if not callable(getattr(self.path, "affine_coefficients", None)):
                raise TypeError(
                    f"score_param='epsilon' requires {type(self.path).__name__}.affine_coefficients(t, ref). "
                    "Set score_param='score' to fall back to raw score MSE."
                )
            # Example 23: for Gaussian path x_t = α_t x1 + β_t ε, with ε~N(0,I),
            # score is s = -(x - α x1) / β^2, and ε = (x - α x1) / β.
            alpha, beta, _, _ = self.path.affine_coefficients(t, xt)
            beta_safe = beta.clamp_min(1e-6)
            eps_target = (xt - alpha * x1) / beta_safe
            eps_pred = -beta * pred_s
            loss_sm = _mse_per_sample(eps_pred, eps_target)
        elif self.score_param == "score":
            score_target = self.path.conditional_score(xt, x1, t, path_out=path_out)
            loss_sm = _mse_per_sample(pred_s, score_target)
        else:
            raise ValueError(f"Unknown score_param: {self.score_param!r}. Use 'epsilon' or 'score'.")

        lam_sq = _lambda_weight(t, self.score_lambda_mode).reshape(-1).pow(2)
        loss_sm_weighted = lam_sq * loss_sm

        loss_total = (loss_fm + loss_sm_weighted).mean()

        return {
            "loss_total": loss_total,
            "loss_fm": loss_fm.mean(),
            "loss_score": loss_sm_weighted.mean(),
        }
