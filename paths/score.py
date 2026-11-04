"""
Conditional score and velocity→score maps on affine Gaussian-bridge paths.

Let x_t = α_t x_1 + β_t x_0 with x_0 ~ N(0, I) and
  α_0 = 0, β_0 = 1;  α_1 = 1, β_1 = 0.

Then p_t(·|x_1)=N(α_t x_1, β_t^2 I) and the score is
  ∇_x log p_t(x|x_1) = −(x − α_t x_1) / β_t^2.

Velocity–score relation (user-provided derivation):

  v_t(x) = (β_t^2 * α̇_t/α_t − β̇_t β_t) * s_t(x) + (α̇_t/α_t) * x
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def broadcast_time(t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    t_b = t
    while t_b.dim() < ref.dim():
        t_b = t_b.unsqueeze(-1)
    return t_b


def conditional_score_affine(
    xt: torch.Tensor,
    x1: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """∇_x log p_t(x|x_1) = −(x − α_t x_1) / β_t²。"""
    beta_sq = beta.pow(2).clamp_min(eps)
    return -(xt - alpha * x1) / beta_sq


def velocity_to_score_affine(
    velocity: torch.Tensor,
    x: torch.Tensor,
    x1: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    alpha_dot: torch.Tensor,
    beta_dot: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Recover score s_t(x) from velocity v_t(x).

    Using:
      v = (β² * α̇/α − β̇ β) * s + (α̇/α) * x
    ⇒ s = (v − (α̇/α) x) / (β² * α̇/α − β̇ β).
    """
    # a = α̇/α
    a_denom = alpha.clamp_min(eps)
    a = alpha_dot / a_denom

    # c = β² * a − β̇ β
    c = beta.pow(2) * a - beta_dot * beta
    small = c.abs() < eps
    c_safe = torch.where(
        small,
        torch.where(c >= 0, torch.full_like(c, eps), torch.full_like(c, -eps)),
        c,
    )
    return (velocity - a * x) / c_safe


def project_sphere_tangent(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Project an ambient vector onto the unit-sphere tangent space at ``x``."""
    return u - (u * x).sum(dim=-1, keepdim=True) * x


def slerp_geodesic_coefficients(
    x0: torch.Tensor,
    x1: torch.Tensor,
    t: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Unit-sphere geodesic interpolation coefficients and their time derivatives.

    Returns ``(alpha, beta, alpha_dot, beta_dot, omega)`` with
    ``x_t = alpha * x0_n + beta * x1_n`` (``x0_n``, ``x1_n`` unit-normalized).
    For small ``omega``, falls back to Euclidean linear coefficients ``1-t, t``.
    """
    t_b = broadcast_time(t, x0)
    x0_n = F.normalize(x0, dim=-1, eps=eps)
    x1_n = F.normalize(x1, dim=-1, eps=eps)
    dot = (x0_n * x1_n).sum(dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega).clamp_min(eps)
    small = omega < 1e-3

    theta0 = (1.0 - t_b) * omega
    theta1 = t_b * omega
    alpha = torch.sin(theta0) / sin_omega
    beta = torch.sin(theta1) / sin_omega
    alpha_dot = -omega * torch.cos(theta0) / sin_omega
    beta_dot = omega * torch.cos(theta1) / sin_omega

    alpha_lin = 1.0 - t_b
    beta_lin = t_b
    alpha_dot_lin = -torch.ones_like(t_b)
    beta_dot_lin = torch.ones_like(t_b)

    alpha = torch.where(small, alpha_lin, alpha)
    beta = torch.where(small, beta_lin, beta)
    alpha_dot = torch.where(small, alpha_dot_lin, alpha_dot)
    beta_dot = torch.where(small, beta_dot_lin, beta_dot)
    return alpha, beta, alpha_dot, beta_dot, omega


class AffineScorePathMixin:
    """
    Score API for the deterministic part ``x_t = α_t x_1 + β_t x_0``.

    Host class must implement ``affine_coefficients(t, ref)``.
    """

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
        alpha, beta, _, _ = self.affine_coefficients(t, xt)
        return conditional_score_affine(xt, x1, alpha, beta, eps=eps)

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
        alpha, beta, alpha_dot, beta_dot = self.affine_coefficients(t, ref)
        return velocity_to_score_affine(
            velocity, ref, x1, alpha, beta, alpha_dot, beta_dot, eps=eps
        )


class LinearAffineCoefficientsMixin:
    """Affine coefficients ``α_t=t, β_t=1−t`` (t=0 noise, t=1 data)."""

    def affine_coefficients(self, t: torch.Tensor, ref: torch.Tensor):
        t_b = broadcast_time(t, ref)
        alpha = t_b
        beta = 1.0 - t_b
        alpha_dot = torch.ones_like(t_b)
        beta_dot = -torch.ones_like(t_b)
        return alpha, beta, alpha_dot, beta_dot
