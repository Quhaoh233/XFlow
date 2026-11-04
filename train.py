"""
Command-line entry: train a Flow Matching model from YAML plus optional CLI overrides.

Entry scripts live at the project root. The project root is prepended to ``sys.path`` below
so ``import config`` / ``import trainer`` resolve when running ``python train.py`` directly.
"""
import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import load_config
from trainer import FMTrainer
from utils import (
    set_seed,
    build_components,
    add_common_args,
    args_to_overrides,
    get_logger,
    build_log_path_from_cfg,
    log_config_header,
)


def parse_args():
    """Build the parser and attach shared arguments from ``utils.cli``."""
    parser = argparse.ArgumentParser(
        description="train Flow Matching model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser = add_common_args(parser)
    return parser.parse_args()


def main():
    """Load config, build components, set seed, and call :meth:`trainer.FMTrainer.fit`."""

    # 1. Parse CLI arguments
    args = parse_args()
    cfg = load_config(args.config, overrides=args_to_overrides(args))
    log_dir, log_file = build_log_path_from_cfg(cfg)
    # Use a unique logger name to avoid handler reuse across runs.
    logger = get_logger(f"train.{log_file}", log_dir=log_dir, log_file=log_file)
    log_config_header(logger, cfg)

    set_seed(cfg.seed)

    # 2. Build components
    built = build_components(cfg)
    # 3. Build trainer
    trainer = FMTrainer(
        cfg=cfg,
        dataset=built["dataset"],
        dataloader=built["dataloader"],
        coupling=built["coupling"],
        path=built["path"],
        model=built["model"],
        loss=built["loss"],
        optimizer=built["optimizer"],
        solver=built["solver"],
        conditioner=built["conditioner"],
    )
    # 4. Train
    trainer.fit(logger=logger)


if __name__ == "__main__":
    main()
