"""
Model name → implementation module mapping and lazy loading.

To add a model: add one entry to ``MODEL_MODULES`` in this file,
and register it in the module with ``@MODEL_REGISTRY.register("...")``; keys must match.
"""

from __future__ import annotations

from typing import Final

from utils.registry import MODEL_REGISTRY
from utils.catalog_utils import ensure_loaded

MODEL_MODULES: Final[dict[str, str]] = {
    "unet": "models.unet",
    "dit": "models.dit",
}


def ensure_model_loaded(name: str) -> None:
    """
    ``import`` the implementation module for the config name so ``@MODEL_REGISTRY.register`` runs.

    Does not call :meth:`Registry.get` here; callers get after ensure.
    """
    ensure_loaded(name=name, kind="model", modules=MODEL_MODULES, registry=MODEL_REGISTRY)
