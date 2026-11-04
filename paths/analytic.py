"""
analytic paths x_t = α_t * x_0 + β_t * x_1
Constraints:
α1 =β0 =0, α0 =β1 =1.
αt and βt are differentiable for all t ∈ [0,1]
αt^2 + βt^2 > 0
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from paths.manifolds import get_manifold
from paths.score import (
    AffineScorePathMixin,
    LinearAffineCoefficientsMixin,
    broadcast_time,
    conditional_score_affine,
    project_sphere_tangent,
    slerp_geodesic_coefficients,
    velocity_to_score_affine,
)
from utils.registry import PATH_REGISTRY


# ---------------------------------------------------------------------------
# Euclidean affine / trigonometric interpolation
# ---------------------------------------------------------------------------


def build_linear_bridge(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Shared linear bridge used by multiple paths.

      x_t = (1-t) * x0 + t * x1
      target_v = x1 - x0
    """
    t_b = broadcast_time(t, x0)
    xt = t_b * x1 + (1.0 - t_b) * x0
    target = x1 - x0
    return {"t": t, "xt": xt, "target": target}


@PATH_REGISTRY.register("linear")
class LinearPath(AffineScorePathMixin, LinearAffineCoefficientsMixin):
    def sample_time(self, batch_size: int, device: str = "cpu"):
        return torch.rand(batch_size, 1, device=device)

    def build(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        return build_linear_bridge(x0=x0, x1=x1, t=t)


@PATH_REGISTRY.register("triangle")
class TrigPath(AffineScorePathMixin):
    def affine_coefficients(self, t: torch.Tensor, ref: torch.Tensor):
        t_b = broadcast_time(t, ref)
        theta = (0.5 * math.pi) * t_b
        # Scheme A boundary: α0=0,β0=1; α1=1,β1=0.
        # Use α=sin(theta) (x1 coeff), β=cos(theta) (x0 coeff).
        alpha = torch.sin(theta)
        beta = torch.cos(theta)
        alpha_dot = (0.5 * math.pi) * torch.cos(theta)
        beta_dot = -(0.5 * math.pi) * torch.sin(theta)
        return alpha, beta, alpha_dot, beta_dot

    def sample_time(self, batch_size: int, device: str = "cpu"):
        return torch.rand(batch_size, 1, device=device)

    def build(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        t_b = broadcast_time(t, x0)
        theta = (0.5 * math.pi) * t_b
        s = torch.sin(theta)
        c = torch.cos(theta)
        xt = s * x1 + c * x0
        target = 0.5 * math.pi * (c * x1 - s * x0)
        return {"t": t, "xt": xt, "target": target}


@PATH_REGISTRY.register("riemannian")
class RiemannianPath:
    """
    Geodesic interpolation ``x_t = exp_{x_0}(t log_{x_0}(x_1))``; target velocity ``log_{x_t}(x_1)/(1-t)``.

    Default manifold is Euclidean; with ``path_manifold: sphere`` uses unit-sphere geodesics.
    """

    def __init__(self, manifold=None, *, cfg=None):
        if manifold is None:
            name = str(getattr(cfg, "path_manifold", "euclidean") if cfg is not None else "euclidean")
            manifold = get_manifold(name, cfg=cfg)
        self.manifold = manifold

    def sample_time(self, batch_size: int, device: str = "cpu"):
        return torch.rand(batch_size, 1, device=device)

    def build(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        t_b = broadcast_time(t, x0)
        v01 = self.manifold.logmap(x0, x1)
        xt = self.manifold.expmap(x0, t_b * v01)
        eps = 1e-6
        t_safe = (1.0 - t_b).clamp_min(eps)
        target = self.manifold.logmap(xt, x1) / t_safe
        return {
            "t": t,
            "xt": xt,
            "target": target,
            "manifold": self.manifold.name,
        }

    def conditional_score(
        self,
        xt: torch.Tensor,
        x1: torch.Tensor,
        t: torch.Tensor,
        *,
        path_out: dict | None = None,
        eps: float = 1e-6,
        **kwargs,
    ) -> torch.Tensor:
        t_b = broadcast_time(t, xt)
        alpha = (1.0 - t_b).clamp_min(eps)
        score = self.manifold.logmap(xt, x1) / alpha.pow(2)
        return self.manifold.proju(xt, score)

    def velocity_to_score(
        self,
        velocity: torch.Tensor,
        x1: torch.Tensor,
        t: torch.Tensor,
        *,
        xt: torch.Tensor | None = None,
        path_out: dict | None = None,
        eps: float = 1e-6,
        **kwargs,
    ) -> torch.Tensor:
        ref = xt if xt is not None else velocity
        t_b = broadcast_time(t, ref)
        alpha = (1.0 - t_b).clamp_min(eps)
        alpha_dot = -torch.ones_like(t_b)
        beta_dot = torch.zeros_like(t_b)
        v_proj = self.manifold.proju(ref, velocity)
        return -(v_proj) / (alpha * alpha_dot).clamp_min(eps)


@PATH_REGISTRY.register("slerp")
class SlerpPath:
    """Unit-sphere SLERP; in the small-angle limit reduces to linear interpolation."""

    def sample_time(self, batch_size: int, device: str = "cpu"):
        return torch.rand(batch_size, 1, device=device)

    def build(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor, *, eps: float = 1e-6):
        t_b = broadcast_time(t, x0)
        x0_n = F.normalize(x0, dim=-1, eps=eps)
        x1_n = F.normalize(x1, dim=-1, eps=eps)
        alpha, beta, alpha_dot, beta_dot, omega = slerp_geodesic_coefficients(
            x0, x1, t, eps=eps
        )
        sin_omega = torch.sin(omega).clamp_min(eps)
        xt = alpha * x0_n + beta * x1_n
        target = (omega / sin_omega) * (
            -torch.cos((1.0 - t_b) * omega) * x0_n + torch.cos(t_b * omega) * x1_n
        )
        small = omega < 1e-3
        target_lin = x1_n - x0_n
        target = torch.where(small, target_lin, target)
        return {
            "t": t,
            "xt": xt,
            "target": target,
            "slerp_aux": {
                "alpha": alpha,
                "beta": beta,
                "alpha_dot": alpha_dot,
                "beta_dot": beta_dot,
            },
        }

    def conditional_score(
        self,
        xt: torch.Tensor,
        x1: torch.Tensor,
        t: torch.Tensor,
        *,
        path_out: dict | None = None,
        eps: float = 1e-6,
        **kwargs,
    ) -> torch.Tensor:
        aux = (path_out or {}).get("slerp_aux")
        if aux is not None:
            return project_sphere_tangent(
                xt,
                # slerp_aux stores (alpha,beta) for x0 and x1 respectively; scheme A expects (alpha for x1, beta for x0).
                conditional_score_affine(xt, x1, aux["beta"], aux["alpha"], eps=eps),
            )
        alpha, beta, _, _, _ = slerp_geodesic_coefficients(
            xt, x1, t, eps=eps
        )
        return project_sphere_tangent(
            xt, conditional_score_affine(xt, x1, beta, alpha, eps=eps)
        )

    def velocity_to_score(
        self,
        velocity: torch.Tensor,
        x1: torch.Tensor,
        t: torch.Tensor,
        *,
        xt: torch.Tensor | None = None,
        path_out: dict | None = None,
        eps: float = 1e-6,
        **kwargs,
    ) -> torch.Tensor:
        ref = xt if xt is not None else velocity
        aux = (path_out or {}).get("slerp_aux")
        if aux is not None:
            score = velocity_to_score_affine(
                velocity,
                ref,
                x1,
                # swap (x1 coeff, x0 coeff) and their time-derivatives to match scheme A
                aux["beta"],
                aux["alpha"],
                aux["beta_dot"],
                aux["alpha_dot"],
                eps=eps,
            )
        else:
            alpha, beta, alpha_dot, beta_dot, _ = slerp_geodesic_coefficients(
                ref, x1, t, eps=eps
            )
            score = velocity_to_score_affine(
                velocity,
                ref,
                x1,
                # scheme A expects (x1 coeff, x0 coeff) = (beta, alpha)
                beta,
                alpha,
                beta_dot,
                alpha_dot,
                eps=eps,
            )
        return project_sphere_tangent(ref, score)
