"""
Abstract Riemannian manifold API for :class:`paths.analytic.RiemannianPath` geodesic interpolation via ``logmap`` / ``expmap``.

``project`` / ``proju`` are optional hooks for projection or ambient gradients; default to identity in Euclidean embedding.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class RiemannianManifold(ABC):
    """
    Riemannian manifold base: ``RiemannianPath`` uses ``logmap`` and ``expmap`` for
    ``x_t = exp_{x_0}(t log_{x_0}(x_1))``.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier (logging, ``path_out`` metadata, etc.)."""

    @abstractmethod
    def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Tangent vector ``log_x(y)`` at ``x``; ``x`` and ``y`` broadcast batch-wise.
        """

    @abstractmethod
    def expmap(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Exponential map ``exp_x(v)``."""

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Retract a point onto the manifold; no-op if coordinates already lie on it."""
        return x

    def proju(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Project an ambient vector to the tangent space at ``x``; identity by default in Euclidean embedding."""
        return u

