"""
Loss name → implementation module mapping and lazy loading.

To add a loss: add one entry to ``LOSS_MODULES`` in this file,
and register it in the module with ``@LOSS_REGISTRY.register("...")``; keys must match.
"""

from __future__ import annotations

from typing import Final

from utils.registry import LOSS_REGISTRY
from utils.catalog_utils import ensure_loaded

LOSS_MODULES: Final[dict[str, str]] = {
    "std": "loss.std",
    "contrastive": "loss.contrastive",
    "incorporating_score": "loss.incorporating_score",
}


def ensure_loss_loaded(name: str) -> None:
    """
    ``import`` the implementation module for the config name so ``@LOSS_REGISTRY.register`` runs.

    Does not call :meth:`Registry.get` here; callers get after ensure.
    """
    ensure_loaded(
        name=name,
        kind="loss",
        modules=LOSS_MODULES,
        registry=LOSS_REGISTRY,
    )
