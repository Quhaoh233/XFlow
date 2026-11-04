"""
Convenience re-exports for training / sampling scripts.

Keep this module lightweight to avoid circular imports:
some subpackages (e.g. catalogs) import `utils.registry`, which triggers
`utils.__init__` first.
"""

from .io import ensure_dir, save_checkpoint
from .logging import (
    build_log_path_from_cfg,
    log_config_header,
    get_logger,
    log_train_step,
    log_eval_epoch,
    log_metrics_block,
    log_training_summary,
)
from .seed import set_seed
from .cli import add_common_args, args_to_overrides






__all__ = [
    "ensure_dir",
    "save_checkpoint",
    "plot_flow_comparison",
    "log_train_step",
    "log_eval_epoch",
    "log_metrics_block",
    "log_training_summary",
    "set_seed",
    "add_common_args",
    "args_to_overrides",
    "get_logger",
    "build_log_path_from_cfg",
    "log_config_header",
]


def __getattr__(name: str):
    # Lazy import to prevent circular imports at module import time.
    if name == "build_components":
        from .build import build_components as _build_components

        return _build_components
    if name == "load_checkpoint":
        from .io import load_checkpoint as _load_checkpoint

        return _load_checkpoint
    if name == "plot_flow_comparison":
        from .plot import plot_flow_comparison as _plot_flow_comparison

        return _plot_flow_comparison
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")