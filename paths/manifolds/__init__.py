"""Manifold implementations used with ``paths.analytic.RiemannianPath``."""
from __future__ import annotations

from typing import Any

from paths.manifolds.base import RiemannianManifold
from paths.manifolds.euclidean import Euclidean
from paths.manifolds.sphere import Sphere

Manifold = RiemannianManifold

__all__ = ["Manifold", "RiemannianManifold", "Euclidean", "Sphere", "get_manifold"]


def get_manifold(name: str, *, cfg: Any = None) -> RiemannianManifold:
    """Construct a manifold by name (``euclidean`` / ``sphere``)."""
    key = name.strip().lower()
    if key in ("euclidean", "flat"):
        return Euclidean()
    if key in ("sphere", "spherical"):
        return Sphere()
    raise ValueError(f"Unknown path_manifold {name!r}. Supported: euclidean, sphere")
