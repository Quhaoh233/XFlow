"""
Layout conversion between **vector data** (e.g. LastFM) and **pseudo-image** UNet/DiT inputs.

Background
----------
- Image tasks like MNIST: ``x1`` is naturally ``[B, C, H, W]`` for conv / UNet / DiT.
- Recommendation tasks like LastFM: each item is a ``data_dim``-dim embedding (e.g. 64); FM path
  ``xt`` / ``pred`` are usually flat ``[B, data_dim]`` **vectors**.
- To use a **spatial backbone** (``model: unet`` / ``dit``), reshape 64 dims into a
  pseudo image ``[B, 1, 8, 8]``, run the backbone, then flatten back to a vector.

This module only defines **shape conventions** and **view/flatten**; no learnable parameters.

Typical call chain (see ``models/unet.py`` / ``models/dit.py``)::

    xt [B, 64]  --vector_to_spatial-->  [B, 1, 8, 8]  --UNet/DiT-->  [B, 1, 8, 8]
                                              --spatial_to_vector-->  pred [B, 64]

Notes
-----
- ``data_dim`` must be a **perfect square** (e.g. 64→8×8); otherwise it cannot form H×W.
"""

from __future__ import annotations

import torch


def spatial_shape_from_data_dim(data_dim: int) -> tuple[int, int, int]:
    """
    Map ``data_dim`` to ``(C, H, W)`` with ``C * H * W == data_dim``.

    Convention: ``C=1``, ``H=W=sqrt(data_dim)``.

    Examples:
        64  -> (1, 8, 8)   # LastFM default embedding
        784 -> (1, 28, 28)  # MNIST under the same spatial convention

    Used in ``build.py`` to infer UNet/DiT ``in_channels`` and whether patch size divides side.
    """
    d = int(data_dim)
    side = int(round(d**0.5))
    if side * side != d:
        raise ValueError(
            f"data_dim={d} must be a perfect square for spatial UNet/DiT (e.g. 64 -> 1x8x8)."
        )
    return 1, side, side


def vector_to_spatial(x: torch.Tensor, data_dim: int) -> torch.Tensor:
    """
    Vector → pseudo-spatial tensor (FM forward entry).

    - Input ``x``: ``[B, data_dim]`` (2D)
    - Output: ``[B, 1, H, W]`` with ``H=W=sqrt(data_dim)``

    If ``x`` is already 4D (real image batch), return unchanged to avoid reshaping MNIST by mistake.
    """
    if x.dim() != 2:
        return x
    c, h, w = spatial_shape_from_data_dim(data_dim)
    return x.view(x.shape[0], c, h, w)


def spatial_to_vector(x: torch.Tensor) -> torch.Tensor:
    """
    Pseudo-spatial tensor → vector (FM forward exit).

    - Input ``x``: ``[B, C, H, W]`` (4D)
    - Output: ``[B, C*H*W]``

    If ``x`` is not 4D, return unchanged (already a vector or other layout).
    """
    if x.dim() == 4:
        return x.flatten(start_dim=1)
    return x


def uses_spatial_backbone(cfg) -> bool:
    """Whether config selects a UNet/DiT backbone that expects ``[B,C,H,W]`` input."""
    return str(getattr(cfg, "model", "")).lower() in ("unet", "dit")
