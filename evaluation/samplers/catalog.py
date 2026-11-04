"""
Sampler name → module mapping (lazy import + registration).
"""

from __future__ import annotations

from typing import Final

from utils.catalog_utils import ensure_loaded
from utils.registry import SAMPLER_REGISTRY

SAMPLER_MODULES: Final[dict[str, str]] = {
    "fm_image": "evaluation.samplers.fm_image",
}


def ensure_sampler_loaded(name: str) -> None:
    ensure_loaded(name=name, kind="sampler", modules=SAMPLER_MODULES, registry=SAMPLER_REGISTRY)

