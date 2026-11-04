"""Euclidean space as a Riemannian manifold: ``log`` is difference, ``exp`` is addition."""
from __future__ import annotations

import torch

from paths.manifolds.base import RiemannianManifold


class Euclidean(RiemannianManifold):
    """``log_x(y) = y - x``, ``exp_x(v) = x + v`` (tangent space equals embedding space)."""

    @property
    def name(self) -> str:
        return "euclidean"

    def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        log_x(y) = y - x
        """
        return y - x

    def expmap(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        exp_x(v) = x + v
        """
        return x + v
