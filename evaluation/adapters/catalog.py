"""
Eval-adapter name → module mapping (lazy import + registration).
"""

from __future__ import annotations

from typing import Final

from utils.catalog_utils import ensure_loaded
from utils.registry import EVAL_ADAPTER_REGISTRY

EVAL_ADAPTER_MODULES: Final[dict[str, str]] = {
    "image": "evaluation.adapters.image",
}


def ensure_eval_adapter_loaded(name: str) -> None:
    ensure_loaded(
        name=name,
        kind="eval_adapter",
        modules=EVAL_ADAPTER_MODULES,
        registry=EVAL_ADAPTER_REGISTRY,
    )

