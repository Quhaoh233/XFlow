"""
Metric name → module mapping (lazy import + registration).
"""

from __future__ import annotations

from typing import Final

from utils.catalog_utils import ensure_loaded
from utils.registry import METRIC_REGISTRY

METRIC_MODULES: Final[dict[str, str]] = {
    "fid": "evaluation.metrics.fid",
}


def ensure_metric_loaded(name: str) -> None:
    ensure_loaded(name=name, kind="metric", modules=METRIC_MODULES, registry=METRIC_REGISTRY)
