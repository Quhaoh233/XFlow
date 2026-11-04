"""
Adapt **x1 tensor layout** in the train/eval pipeline (images + MLP).

1. **Conv / UNet / DiT**: keep ``x1`` as ``[B, C, H, W]`` (e.g. MNIST ``[B,1,28,28]``).
2. **MLP vector field**: model expects ``[B, data_dim]``; if the dataloader yields images,
   flatten before coupling / path / model; unflatten for eval / plotting.
"""

from __future__ import annotations

import torch


def uses_vector_mlp_on_images(cfg) -> bool:
    """True when using MLP as vector field on an image dataset: ``model == mlp`` and ``data_dim > 4``."""
    return str(getattr(cfg, "model", "")).lower() == "mlp" and int(getattr(cfg, "data_dim", 0)) > 4


def flatten_x1_for_model(x1: torch.Tensor, cfg) -> torch.Tensor:
    """
    Flatten ``x1`` to a 2D vector for MLP before entering the FM graph when needed.

    - MNIST + MLP: ``[B, 1, 28, 28]`` → ``[B, 784]``
    - Otherwise (already ``[B, D]`` or UNet images): **unchanged**

    Return shape:
        - When flattening applies: ``[B, data_dim]`` with ``data_dim == C*H*W``
        - Otherwise: same as input ``x1``
    """
    if uses_vector_mlp_on_images(cfg) and x1.dim() == 4:
        return x1.flatten(start_dim=1)
    return x1


def unflatten_x1_for_images(x: torch.Tensor, cfg) -> torch.Tensor:
    """
    Restore flat MLP output to image layout for **visualization / FID**.

    - MNIST (``data_dim=784``): ``[B, 784]`` → ``[B, 1, 28, 28]``
    - Other perfect-square ``data_dim``: ``[B, d]`` → ``[B, 1, side, side]``
    - Not ``uses_vector_mlp_on_images`` or ``x`` not 2D: **return unchanged**

    ``trainer.sample_and_plot`` supports 2D or 4D comparison plots.
    """
    if not uses_vector_mlp_on_images(cfg):
        return x
    if x.dim() != 2:
        return x
    d = int(getattr(cfg, "data_dim", x.shape[1]))
    if d == 784:
        return x.view(x.shape[0], 1, 28, 28)
    if d == 3072:
        return x.view(x.shape[0], 3, 32, 32)
    side = int(round(d ** 0.5))
    if side * side == d:
        return x.view(x.shape[0], 1, side, side)
    return x
