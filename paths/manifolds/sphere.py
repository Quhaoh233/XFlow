"""Unit-sphere manifold: geodesic ``log`` / ``exp``."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from paths.manifolds.base import RiemannianManifold


class Sphere(RiemannianManifold):
    """Unit sphere ``S^{d-1}`` embedded in ``R^d``."""

    def __init__(self, eps: float = 1e-6):
        self.eps = eps

    @property
    def name(self) -> str:
        return "sphere"

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1, eps=self.eps)

    def proju(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        x_n = self.project(x)
        return u - (u * x_n).sum(dim=-1, keepdim=True) * x_n

    def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """``log_x(y)``: tangent vector at ``x`` pointing along the geodesic toward ``y``."""
        x_n = self.project(x)
        y_n = self.project(y)
        dot = (x_n * y_n).sum(dim=-1, keepdim=True).clamp(-1.0 + self.eps, 1.0 - self.eps)
        omega = torch.acos(dot)
        sin_omega = torch.sin(omega).clamp_min(self.eps)
        small = omega < 1e-3
        diff = self.proju(x_n, y_n - x_n)
        geodesic = (omega / sin_omega) * (y_n - dot * x_n)
        return torch.where(small, diff, geodesic)

    def expmap(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """``exp_x(v)``。"""
        x_n = self.project(x)
        v_t = self.proju(x_n, v)
        norm_v = v_t.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        small = norm_v < 1e-4
        out = torch.cos(norm_v) * x_n + torch.sin(norm_v) * (v_t / norm_v)
        return torch.where(small, self.project(x_n + v_t), self.project(out))
