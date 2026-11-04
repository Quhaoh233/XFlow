"""
Solver name → implementation module mapping and lazy loading.

To add a solver: add one entry to ``SOLVER_MODULES`` in this file,
and register it in the module with ``@SOLVER_REGISTRY.register("...")``; keys must match.
"""

from __future__ import annotations

from typing import Final

from utils.registry import SOLVER_REGISTRY
from utils.catalog_utils import ensure_loaded

SOLVER_MODULES: Final[dict[str, str]] = {
    "euler": "solvers.euler",
    "heun": "solvers.heun",
    "euler_maruyama": "solvers.euler maruyama",
    "physics_constrained": "solvers.physics constrained",
}


def ensure_solver_loaded(name: str) -> None:
    """
    ``import`` the implementation module for the config name so ``@SOLVER_REGISTRY.register`` runs.

    Does not call :meth:`Registry.get` here; callers get after ensure.
    """
    ensure_loaded(name=name, kind="solver", modules=SOLVER_MODULES, registry=SOLVER_REGISTRY)
