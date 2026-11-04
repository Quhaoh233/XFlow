"""
Coupling name → implementation module mapping and lazy loading.

To add a coupling: add one entry to ``COUPLING_MODULES`` in this file,
and register it in the module with ``@COUPLING_REGISTRY.register("...")``; keys must match.

The same catalog lazy-loading pattern covers dataloaders, paths, models, loss, solvers, conditioners, and metrics.
"""

from __future__ import annotations

from typing import Final

from utils.registry import COUPLING_REGISTRY
from utils.catalog_utils import ensure_loaded

COUPLING_MODULES: Final[dict[str, str]] = {
    "independent": "couplings.independent",
    "conditional_gaussian": "couplings.conditional",
    "conditional_downsample": "couplings.conditional",
    "conditional_grayscale": "couplings.conditional",
    "conditional_mask": "couplings.conditional",
    "batch_exact_ot": "couplings.batch_ot",
    "batch_soft_ot": "couplings.batch_ot",
    "batch_sinkhorn": "couplings.batch_ot",
    "stable": "couplings.stable and heuristic",
    "heuristic": "couplings.stable and heuristic",
}


def _dependency_hint(coupling_name: str, missing: str | None) -> str | None:
    if missing == "scipy" and coupling_name == "batch_exact_ot":
        return (
            f'Coupling {coupling_name!r} requires SciPy (missing import: {missing!r}). '
            "Install with: pip install scipy"
        )
    if missing in {"ot", "POT"} and coupling_name in {"batch_sinkhorn", "batch_soft_ot"}:
        return (
            f'Coupling {coupling_name!r} requires POT (missing import: {missing!r}). '
            "Install with: pip install pot"
        )
    return None


def ensure_coupling_loaded(name: str) -> None:
    """
    ``import`` the implementation module for the config name so ``@COUPLING_REGISTRY.register`` runs.

    Does not call :meth:`Registry.get` here; callers get after ensure.
    """
    ensure_loaded(
        name=name,
        kind="coupling",
        modules=COUPLING_MODULES,
        registry=COUPLING_REGISTRY,
        dependency_hint=_dependency_hint,
    )
