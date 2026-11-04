"""
Conditioner name → implementation module mapping and lazy loading.
"""

from __future__ import annotations

from typing import Final

from utils.catalog_utils import ensure_loaded
from utils.registry import CONDITIONER_REGISTRY

CONDITIONER_MODULES: Final[dict[str, str]] = {
    "none": "conditioners.none",
    "cfg": "conditioners.cfg",
}


def ensure_conditioner_loaded(name: str) -> None:
    ensure_loaded(
        name=name,
        kind="conditioner",
        modules=CONDITIONER_MODULES,
        registry=CONDITIONER_REGISTRY,
    )
