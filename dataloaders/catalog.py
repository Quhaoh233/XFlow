"""
DataLoader name → implementation module mapping and lazy loading.

To add a dataloader: add one entry to ``DATALOADER_MODULES`` in this file,
and register it in the module with ``@DATALOADER_REGISTRY.register("...")``; keys must match.
"""

from __future__ import annotations

from typing import Final

from utils.registry import DATALOADER_REGISTRY
from utils.catalog_utils import ensure_loaded

DATALOADER_MODULES: Final[dict[str, str]] = {
    "image": "dataloaders.image_loader",
}


def ensure_dataloader_loaded(name: str) -> None:
    """
    ``import`` the implementation module for the config name so ``@DATALOADER_REGISTRY.register`` runs.

    Does not call :meth:`Registry.get` here; callers get after ensure.
    """
    ensure_loaded(
        name=name,
        kind="dataloader",
        modules=DATALOADER_MODULES,
        registry=DATALOADER_REGISTRY,
    )
