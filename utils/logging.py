from __future__ import annotations

import datetime as _dt
import logging
import os
import sys
from typing import Any

from utils.io import ensure_dir


_DATEFMT = "%a %d %b %Y %H:%M:%S"


def _tqdm_write(msg: str) -> None:
    try:
        from tqdm.auto import tqdm
        tqdm.write(msg)
    except Exception:
        print(msg, file=sys.stdout)

class _TqdmCompatibleHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            _tqdm_write(msg)
        except Exception:
            pass



def get_logger(
    name: str = "fm",
    *,
    log_dir: str = "log",
    log_file: str | None = None,
) -> logging.Logger:
    """
    Project-wide logger with the requested format:

        Mon 06 Apr 2026 13:24:35 INFO  message...
    """
    logger = logging.getLogger(name)
    if getattr(logger, "_fm_configured", False):
        return logger

    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s  %(message)s",
        datefmt=_DATEFMT,
    )

    console = _TqdmCompatibleHandler()
    # console.setLevel(logging.INFO)
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_file is None:
        # Default: <log_dir>/<name>.log
        log_file = f"{name}.log"
    ensure_dir(log_dir)
    file_path = os.path.join(log_dir, log_file)
    fh = logging.FileHandler(file_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    logger._fm_configured = True  # type: ignore[attr-defined]
    return logger


def _safe_name(x: Any) -> str:
    s = str(x)
    # Make it safe for file paths across OSes.
    for ch in ("\\", "/", ":", "*", "?", "\"", "<", ">", "|"):
        s = s.replace(ch, "_")
    s = s.strip().replace(" ", "_")
    return s or "unknown"


def build_log_path_from_cfg(cfg: Any, *, ts: str | None = None) -> tuple[str, str]:
    """
    Returns (log_dir, log_file) in the requested format:

        log/<modelname>/<modelname>-<dataname>-<time>.log

    - modelname: cfg.model
    - dataname: cfg.data_name if present, else cfg.dataset
    - time: local timestamp, default format YYYYmmdd-HHMMSS
    """
    model_name = _safe_name(getattr(cfg, "model", "model"))
    data_name = _safe_name(getattr(cfg, "data_name", None) or getattr(cfg, "dataset", "data"))
    if ts is None:
        ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    ts = _safe_name(ts)

    log_dir = os.path.join("log", model_name)
    log_file = f"{model_name}-{data_name}-{ts}.log"
    return log_dir, log_file


def log_config_header(logger: logging.Logger, cfg: Any) -> None:
    """
    Print the config at the beginning in the requested style.
    """
    # Keep this compact and stable; users can expand cfg via printing cfg.__dict__ if needed.
    logger.info("[Training]: %s", cfg)


def _format_seconds(sec: float) -> str:
    return f"{sec:.1f}s"


def log_train_step(
    logger: logging.Logger,
    *,
    epoch: int,
    batch_in_epoch: int,
    steps_per_epoch: int,
    elapsed_sec: float,
    train_loss: float,
) -> None:
    """One optimization update (one batch)."""
    logger.info(
        "epoch %d batch %d/%d train [time: %s, loss: %.4f]",
        epoch,
        batch_in_epoch,
        steps_per_epoch - 1,
        _format_seconds(elapsed_sec),
        train_loss,
    )


def log_eval_epoch(
    logger: logging.Logger,
    epoch: int,
    *,
    elapsed_sec: float,
    valid_score: float,
    batch_in_epoch: int | None = None,
    steps_per_epoch: int | None = None,
) -> None:
    if batch_in_epoch is not None and steps_per_epoch is not None:
        logger.info(
            "epoch %d batch %d/%d eval [time: %s, valid_score: %.6f]",
            epoch,
            batch_in_epoch,
            steps_per_epoch - 1,
            _format_seconds(elapsed_sec),
            valid_score,
        )
    else:
        logger.info(
            "epoch %d eval [time: %s, valid_score: %.6f]",
            epoch,
            _format_seconds(elapsed_sec),
            valid_score,
        )


def log_metrics_block(logger: logging.Logger, title: str, metrics: dict[str, Any]) -> None:
    """
    Print a detailed metrics block like:

        INFO  valid result:
        hr@5 : 0.xxxx    hr@10 : 0.xxxx    hr@20 : 0.xxxx
        ndcg@5 : 0.xxxx  ndcg@10 : 0.xxxx  ndcg@20 : 0.xxxx
    """
    logger.info("%s:", title)

    def _get(k: str) -> float | None:
        if k not in metrics:
            return None
        v = metrics[k]
        try:
            return float(v)
        except TypeError:
            return float(v.item())

    # Try to follow the HR/NDCG layout if keys exist; otherwise print sorted keys.
    hr_keys = [k for k in ("hr@5", "hr@10", "hr@20") if k in metrics]
    ndcg_keys = [k for k in ("ndcg@5", "ndcg@10", "ndcg@20") if k in metrics]

    if hr_keys or ndcg_keys:
        if hr_keys:
            parts = [f"{k} : {_get(k):.4f}" for k in hr_keys]
            logger.info("    ".join(parts))
        if ndcg_keys:
            parts = [f"{k} : {_get(k):.4f}" for k in ndcg_keys]
            logger.info("    ".join(parts))

        # Print remaining keys (excluding common aliases) if any.
        skip = set(hr_keys + ndcg_keys + ["val_loss", "eval_loss", "loss_mean"])
        rest = {k: v for k, v in metrics.items() if k not in skip}
        for k in sorted(rest):
            v = _get(k)
            if v is None:
                continue
            logger.info("%s : %.6f", k, v)
        return

    for k in sorted(metrics):
        v = _get(k)
        if v is None:
            continue
        logger.info("%s : %.6f", k, v)


def _kv_lines(items: list[tuple[str, str]], *, key_width: int = 22) -> list[str]:
    w = max(key_width, max((len(k) for k, _ in items), default=key_width))
    return [f"{k:<{w}} : {v}" for k, v in items]


def log_section(logger: logging.Logger, title: str, lines: list[str]) -> None:
    """
    Pretty section with separators (still uses the same timestamped formatter).
    """
    bar = "=" * 24
    logger.info("%s %s %s", bar, title, bar)
    for ln in lines:
        logger.info("%s", ln)
    logger.info("%s", "=" * (len(bar) * 2 + len(title) + 2))


def emit_raw_block(logger: logging.Logger, lines: list[str]) -> None:
    """
    Write lines directly to handler streams (no formatter / no timestamp prefix).

    This is useful when you want a clean table-like block in both console and log file.
    """
    for h in logger.handlers:
        stream = getattr(h, "stream", None)
        if stream is not None:
            for ln in lines:
                stream.write(str(ln) + "\n")
            try:
                stream.flush()
            except Exception:
                pass
            continue

        # Support handlers that don't expose a writable stream (e.g. tqdm-compatible console handler).
        if isinstance(h, _TqdmCompatibleHandler):
            for ln in lines:
                _tqdm_write(str(ln))


def log_section_raw(logger: logging.Logger, title: str, lines: list[str]) -> None:
    bar = "=" * 24
    footer = "=" * (len(bar) * 2 + len(title) + 2)
    emit_raw_block(
        logger,
        [f"{bar} {title} {bar}", *lines, footer],
    )


def log_training_summary(
    logger: logging.Logger,
    *,
    total_time_sec: float,
    device: str,
    best_epoch: int | None,
    best_metric_key: str,
    best_score: float | None,
    best_metrics: dict[str, Any] | None = None,
    cuda_peak_allocated_mb: float | None = None,
    cuda_peak_reserved_mb: float | None = None,
    best_checkpoint_path: str | None = None,
) -> None:
    items: list[tuple[str, str]] = [
        ("total_time", f"{total_time_sec:.2f}s"),
        ("device", str(device)),
    ]
    if best_epoch is None:
        items.append(("best_epoch", "N/A (no validation ran; check val_every)"))
    else:
        score_str = "nan" if best_score is None or best_score != best_score else f"{best_score:.6f}"
        items.append(("best_epoch", str(best_epoch)))
        items.append(("best_by", f"{best_metric_key} = {score_str}"))

    if best_checkpoint_path:
        items.append(("best_checkpoint", best_checkpoint_path))

    if cuda_peak_allocated_mb is not None:
        items.append(("cuda_peak_allocated", f"{cuda_peak_allocated_mb:.1f} MB"))
    if cuda_peak_reserved_mb is not None:
        items.append(("cuda_peak_reserved", f"{cuda_peak_reserved_mb:.1f} MB"))

    lines = _kv_lines(items)

    # Put result (best_metrics) inside SUMMARY.
    if best_metrics:
        lines.append("")  # blank line inside section
        lines.append("best_result:")

        def _as_float(v: Any) -> float | None:
            try:
                return float(v)
            except TypeError:
                try:
                    return float(v.item())
                except Exception:
                    return None

        # Prefer common ranking metrics if present; otherwise fall back to sorted numeric keys.
        preferred = [
            "hr10",
            "ndcg10",
            "hr5",
            "ndcg5",
            "hr20",
            "ndcg20",
            "hr@5",
            "hr@10",
            "hr@20",
            "ndcg@5",
            "ndcg@10",
            "ndcg@20",
            "val_loss",
            "loss_mean",
            "eval_loss",
        ]

        shown: list[str] = []
        for k in preferred:
            if k in best_metrics:
                fv = _as_float(best_metrics[k])
                if fv is not None:
                    shown.append(f"{k}={fv:.6f}")

        if shown:
            # Split into multiple lines if too long
            buf = []
            cur = ""
            for s in shown:
                if not cur:
                    cur = s
                elif len(cur) + 2 + len(s) <= 88:
                    cur = f"{cur}, {s}"
                else:
                    buf.append(cur)
                    cur = s
            if cur:
                buf.append(cur)
            for ln in buf:
                lines.append(f"  {ln}")
        else:
            # Generic numeric keys
            for k in sorted(best_metrics):
                fv = _as_float(best_metrics[k])
                if fv is None:
                    continue
                lines.append(f"  {k}={fv:.6f}")

    # For training summary, user prefers a clean block without the timestamp/INFO prefix.
    log_section_raw(logger, "TRAINING SUMMARY", lines)

