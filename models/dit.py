"""
DiT (Diffusion Transformer) style image vector field ``v_theta(xt, t)``.

Pipeline:
- Split the image into patches and embed as a token sequence
- Encode time step t (and optional condition ``cond``) as a vector
- Process tokens with stacked Transformer blocks
- Map tokens back to an image prediction (velocity / vector field) matching input shape

Same interface as other models in this repo: ``forward`` returns ``{"pred": ...}``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.registry import MODEL_REGISTRY

from .unet import sinusoidal_time_embedding
from utils.spatial_layout import spatial_shape_from_data_dim, spatial_to_vector, vector_to_spatial


def _sincos_2d_pos_embed(embed_dim: int, grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
    """
    Build 2D sin-cos positional encoding; returns shape [1, N, D] with N = grid_h * grid_w.
    """
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim must be divisible by 4 for 2D sincos, got {embed_dim}")
    half = embed_dim // 2
    quarter = embed_dim // 4

    y = torch.arange(grid_h, device=device, dtype=torch.float32)
    x = torch.arange(grid_w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")  # [H, W]
    yy = yy.reshape(-1)  # [N]
    xx = xx.reshape(-1)  # [N]

    omega = torch.arange(quarter, device=device, dtype=torch.float32) / float(quarter)
    omega = 1.0 / (10000.0**omega)  # [quarter]

    out_y = yy[:, None] * omega[None, :]  # [N, quarter]
    out_x = xx[:, None] * omega[None, :]  # [N, quarter]

    pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)  # [N, D]
    return pos[None, :, :]  # [1, N, D]


class DiTBlock(nn.Module):
    """
    AdaLN-Zero style Transformer block.
    The conditioning vector (t/cond) produces (shift, scale, gate) to modulate attention and MLP branches.
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, cond_dim: int):
        super().__init__()
        self.dim = int(dim)
        self.norm1 = nn.LayerNorm(self.dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(self.dim, int(num_heads), batch_first=True)
        self.norm2 = nn.LayerNorm(self.dim, elementwise_affine=False)

        hidden = int(round(self.dim * float(mlp_ratio)))
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden, self.dim),
        )

        # Produces: shift1, scale1, gate1, shift2, scale2, gate2
        self.ada = nn.Linear(int(cond_dim), 6 * self.dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if cond.dim() != 2 or cond.shape[0] != x.shape[0]:
            raise ValueError(f"cond must be [B, D], got {tuple(cond.shape)} vs batch {x.shape[0]}")

        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(cond).chunk(6, dim=1)

        h = self.norm1(x)
        h = h * (1.0 + scale1[:, None, :]) + shift1[:, None, :]
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate1[:, None, :] * attn_out

        h = self.norm2(x)
        h = h * (1.0 + scale2[:, None, :]) + shift2[:, None, :]
        x = x + gate2[:, None, :] * self.mlp(h)
        return x


@dataclass(frozen=True)
class _PadInfo:
    pad_h: int
    pad_w: int


def _pad_to_multiple(x: torch.Tensor, multiple: int) -> tuple[torch.Tensor, _PadInfo]:
    h, w = x.shape[-2], x.shape[-1]
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, _PadInfo(0, 0)
    x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x, _PadInfo(pad_h, pad_w)


def _unpad(x: torch.Tensor, pad: _PadInfo) -> torch.Tensor:
    if pad.pad_h == 0 and pad.pad_w == 0:
        return x
    h, w = x.shape[-2], x.shape[-1]
    return x[..., : h - pad.pad_h, : w - pad.pad_w]


@MODEL_REGISTRY.register("dit")
class DiTVectorField(nn.Module):
    """
    DiT vector field; input and output are `[B, C, H, W]`.

    Args:
    - `patch_size`: patch side length; H/W are padded internally so they divide evenly
    - `embed_dim`: token dimension
    - `depth`: number of Transformer blocks
    - `num_heads`: multi-head attention heads
    - `time_dim`: time embedding dimension (also the main conditioning dimension)
    - `cond_dim`: optional condition vector dimension; if set, projected and added to the time embedding
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_size: int = 4,
        embed_dim: int = 256,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        time_dim: int = 256,
        cond_dim: int | None = None,
        data_dim: int | None = None,
    ):
        super().__init__()
        self.data_dim = int(data_dim) if data_dim is not None else None
        self.cond_dim = int(cond_dim) if cond_dim is not None else None

        if self.data_dim is not None:
            sc, _, _ = spatial_shape_from_data_dim(self.data_dim)
            in_channels = sc

        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.time_dim = int(time_dim)

        if self.patch_size < 1:
            raise ValueError("patch_size must be >= 1")
        if self.embed_dim < 8:
            raise ValueError("embed_dim seems too small")
        if self.depth < 1:
            raise ValueError("depth must be >= 1")

        self.time_mlp = nn.Sequential(
            nn.Linear(self.time_dim, self.time_dim * 4),
            nn.SiLU(),
            nn.Linear(self.time_dim * 4, self.time_dim),
        )

        self.cond_proj: nn.Module
        if cond_dim is None:
            self.cond_proj = nn.Identity()
        else:
            self.cond_proj = nn.Linear(int(cond_dim), self.time_dim)

        # Patchify: [B, C, H, W] -> [B, D, H/p, W/p]
        self.patch_embed = nn.Conv2d(
            self.in_channels, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size
        )

        self.blocks = nn.ModuleList(
            [DiTBlock(self.embed_dim, self.num_heads, mlp_ratio, self.time_dim) for _ in range(self.depth)]
        )
        self.final_norm = nn.LayerNorm(self.embed_dim)

        # Unpatchify: token -> patch pixels
        out_dim = self.patch_size * self.patch_size * self.in_channels
        self.to_pixels = nn.Linear(self.embed_dim, out_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        """AdaLN-Zero style: start near identity / zero prediction for stable FM training."""
        nn.init.xavier_uniform_(self.patch_embed.weight)
        if self.patch_embed.bias is not None:
            nn.init.zeros_(self.patch_embed.bias)
        nn.init.zeros_(self.to_pixels.weight)
        nn.init.zeros_(self.to_pixels.bias)

    def forward(
        self,
        xt: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        if xt is None:
            raise ValueError("DiT requires `xt`.")
        if t is None:
            t = torch.zeros(xt.shape[0], 1, device=xt.device, dtype=xt.dtype)
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        if t.dim() != 2 or t.shape[1] != 1:
            raise ValueError(f"t must be [B, 1], got {tuple(t.shape)}")

        if self.data_dim is not None and xt.dim() == 2:
            xt = vector_to_spatial(xt, self.data_dim)

        x, pad = _pad_to_multiple(xt, self.patch_size)
        b, c, h, w = x.shape

        t_emb = sinusoidal_time_embedding(t, self.time_dim)
        t_emb = self.time_mlp(t_emb)
        if cond is not None and not isinstance(self.cond_proj, nn.Identity):
            t_emb = t_emb + self.cond_proj(cond)

        tok = self.patch_embed(x)  # [B, D, H', W']
        gh, gw = tok.shape[-2], tok.shape[-1]
        tok = tok.flatten(2).transpose(1, 2)  # [B, N, D]

        pos = _sincos_2d_pos_embed(self.embed_dim, gh, gw, device=tok.device).to(dtype=tok.dtype)
        tok = tok + pos

        for blk in self.blocks:
            tok = blk(tok, t_emb)

        tok = self.final_norm(tok)
        patch = self.to_pixels(tok)  # [B, N, p*p*C]

        patch = patch.view(b, gh, gw, self.patch_size, self.patch_size, self.in_channels)
        patch = patch.permute(0, 5, 1, 3, 2, 4).contiguous()  # [B, C, gh, p, gw, p]
        pred = patch.view(b, self.in_channels, gh * self.patch_size, gw * self.patch_size)

        pred = _unpad(pred, pad)
        if self.data_dim is not None:
            pred = spatial_to_vector(pred)
        return {"pred": pred}

