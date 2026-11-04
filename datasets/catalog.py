"""
Dataset name → implementation module mapping and lazy loading.
"""

from __future__ import annotations

from typing import Final

from utils.catalog_utils import ensure_loaded
from utils.registry import DATASET_REGISTRY

DATASET_MODULES: Final[dict[str, str]] = {
    "cifar10": "datasets.cifar10",
    "mnist": "datasets.mnist",
}


def ensure_dataset_loaded(name: str) -> None:
    ensure_loaded(
        name=name,
        kind="dataset",
        modules=DATASET_MODULES,
        registry=DATASET_REGISTRY,
    )
