"""
Path name → implementation module mapping and lazy loading.

To add a path: add one entry to ``PATH_MODULES`` in this file,
and register it in the module with ``@PATH_REGISTRY.register("...")``; keys must match.
"""

from __future__ import annotations

from typing import Final

from utils.registry import PATH_REGISTRY
from utils.catalog_utils import ensure_loaded

PATH_MODULES: Final[dict[str, str]] = {
    "linear": "paths.analytic",
    "triangle": "paths.analytic",
    "riemannian": "paths.analytic",
    "slerp": "paths.analytic",
    "brownian": "paths.stochastic",
    "schrodinger": "paths.stochastic",
    "discrete_linear": "paths.discrete",
    "discrete_noise": "paths.discrete",
}


def ensure_path_loaded(name: str) -> None:
    """
    ``import`` the implementation module for the config name so ``@PATH_REGISTRY.register`` runs.

    Does not call :meth:`Registry.get` here; callers get after ensure.
    """
    ensure_loaded(name=name, kind="path", modules=PATH_MODULES, registry=PATH_REGISTRY)
