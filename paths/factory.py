"""Build path instances from config (manifold, vocabulary size, etc.)."""
from __future__ import annotations

from typing import Any

from paths.manifolds import get_manifold


def build_path(path_cls, cfg: Any):
    """
    Instantiate a path class; inject manifold or discrete hyperparameters per ``cfg.path``.

    Discrete paths need ``cfg.vocab_size``; Riemannian paths need ``cfg.path_manifold`` (default euclidean).
    """
    name = str(getattr(cfg, "path", ""))
    if name == "riemannian":
        manifold = get_manifold(str(getattr(cfg, "path_manifold", "euclidean")), cfg=cfg)
        return path_cls(manifold=manifold)
    if name in ("discrete_linear", "discrete_noise"):
        return path_cls(cfg=cfg)
    try:
        return path_cls(cfg=cfg)
    except TypeError:
        return path_cls()
