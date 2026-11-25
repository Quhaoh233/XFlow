"""
Directory helpers and PyTorch checkpoint I/O.

Checkpoints store weights, optimizer state (for resume), and a ``config.__dict__`` snapshot for reproducibility.
"""
import os
import torch


def ensure_dir(path: str) -> None:
    """Create the directory if missing (no error if it already exists)."""
    os.makedirs(path, exist_ok=True)


def save_checkpoint(path: str, batch: int, model, optimizer, config, dataset=None, conditioner=None) -> None:
    """
    Save training state to ``path`` (typically ``*.pth``).

    Args:
        path: Output file path.
        batch: Global batch index (one optimizer update = one batch).
        model: ``nn.Module`` whose ``state_dict`` is saved.
        optimizer: Optimizer whose ``state_dict`` is saved (for resume).
        config: Usually :class:`config.Config`; stored as ``config.__dict__``.
        dataset: If ``nn.Module`` (e.g. dataset with ``item_emb``), also save its ``state_dict``.
        conditioner: If ``nn.Module`` (e.g. ``CFGConditioner``), also save its ``state_dict``.
    """
    checkpoint = {
        "batch": int(batch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config.__dict__,
    }
    if dataset is not None and isinstance(dataset, torch.nn.Module):
        checkpoint["dataset_state_dict"] = dataset.state_dict()
    if conditioner is not None and isinstance(conditioner, torch.nn.Module):
        checkpoint["conditioner_state_dict"] = conditioner.state_dict()
    torch.save(checkpoint, path)


def load_checkpoint(path: str, model, optimizer=None, dataset=None, conditioner=None, map_location='cpu', strict=True):
    """
    Restore ``model`` from disk (optionally ``optimizer``).

    Args:
        path: File path from :func:`save_checkpoint`.
        model: Module to load weights into in place.
        optimizer: If provided and checkpoint has optimizer state, restore it too.
        dataset: If provided and checkpoint has ``dataset_state_dict``, load into this module.
        conditioner: If provided and checkpoint has ``conditioner_state_dict``, load into this module.
        map_location: Passed to ``torch.load`` (e.g. ``\"cpu\"`` or ``cfg.device``).
        strict: Passed to ``model.load_state_dict``; ``False`` ignores extra or mismatched keys.

    Returns:
        Loaded checkpoint dict (contains ``batch`` / legacy ``step``, ``config``, etc.).
    """
    checkpoint = torch.load(path, map_location=map_location)
    # Backward compat: older checkpoints used "step" instead of "batch".
    if "batch" not in checkpoint and "step" in checkpoint:
        checkpoint["batch"] = checkpoint["step"]

    model.load_state_dict(checkpoint['model_state_dict'], strict=strict)

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if dataset is not None and isinstance(dataset, torch.nn.Module) and "dataset_state_dict" in checkpoint:
        dataset.load_state_dict(checkpoint["dataset_state_dict"])

    if conditioner is not None and isinstance(conditioner, torch.nn.Module) and "conditioner_state_dict" in checkpoint:
        conditioner.load_state_dict(checkpoint["conditioner_state_dict"])

    return checkpoint
