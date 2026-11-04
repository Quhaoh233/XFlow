"""
UNet-style vector field ``v_theta(xt, t)`` for Flow Matching on ``[B, C, H, W]``.

Features: sinusoidal time embedding, FiLM-style time modulation inside residual blocks,
encoder–decoder with skip connections.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.registry import MODEL_REGISTRY

from utils.spatial_layout import spatial_shape_from_data_dim, spatial_to_vector, vector_to_spatial


def sinusoidal_time_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    if dim % 2:
        raise ValueError(f"time embedding dim must be even, got {dim}")
    tt = t.reshape(-1).float() * 999.0 + 1.0
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, device=t.device, dtype=torch.float32) / half
    )
    args = tt[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return emb


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.time_proj = nn.Linear(time_dim, out_ch * 2)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        ss = self.time_proj(t_emb)
        scale, shift = ss.chunk(2, dim=1)
        h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.act2(self.norm2(h)))
        return h + self.skip(x)


class Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.op(x)


@MODEL_REGISTRY.register("unet")
class UNetVectorField(nn.Module):
    """
    ``depth``: number of spatial downsampling stages (e.g. ``28×28`` with ``depth=2`` → bottleneck ~ ``7×7``).

    Channel width: ``hidden_dim * ch_mult[i]``; bottleneck width is ``hidden_dim * ch_mult[depth]``.
    """

    def __init__(
        self,
        in_channels: int = 1,
        hidden_dim: int = 64,
        depth: int = 2,
        num_res_blocks: int = 2,
        time_dim: int = 256,
        cond_dim: int | None = None,
        ch_mult: Sequence[int] | None = None,
        data_dim: int | None = None,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")

        self.data_dim = int(data_dim) if data_dim is not None else None
        self.cond_dim = int(cond_dim) if cond_dim is not None else None

        if self.data_dim is not None:
            sc, sh, sw = spatial_shape_from_data_dim(self.data_dim)
            in_channels = sc

        if ch_mult is None:
            ch_mult = tuple(min(8, 2**i) for i in range(depth + 1))
        else:
            ch_mult = tuple(ch_mult)
        if len(ch_mult) != depth + 1:
            raise ValueError(f"len(ch_mult) must be depth+1={depth + 1}")

        self.depth = depth
        self.num_res_blocks = num_res_blocks
        self.time_dim = time_dim

        dims = [hidden_dim * m for m in ch_mult]

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

        self.cond_proj: nn.Module
        if cond_dim is None:
            self.cond_proj = nn.Identity()
        else:
            self.cond_proj = nn.Linear(int(cond_dim), time_dim)

        self.conv_in = nn.Conv2d(in_channels, dims[0], kernel_size=3, padding=1)

        self.enc_blocks = nn.ModuleList()
        self.enc_downs = nn.ModuleList()

        ch_x = dims[0]
        for lev in range(depth):
            out_ch = dims[lev]
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(ResidualBlock(ch_x, out_ch, time_dim))
                ch_x = out_ch
            self.enc_blocks.append(blocks)
            self.enc_downs.append(Downsample(ch_x))

        bot = dims[depth]
        self.mid = nn.ModuleList(
            [
                ResidualBlock(ch_x, bot, time_dim),
                ResidualBlock(bot, bot, time_dim),
            ]
        )
        ch_x = bot

        self.dec_ups = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()

        for _lev in range(depth):
            skip_ch = dims[depth - 1 - _lev]
            self.dec_ups.append(Upsample(ch_x))

            in_concat = ch_x + skip_ch
            blocks = nn.ModuleList()
            out_ch = dims[depth - 1 - _lev]
            first_in = in_concat
            for bi in range(num_res_blocks):
                blocks.append(ResidualBlock(first_in, out_ch, time_dim))
                first_in = out_ch
            self.dec_blocks.append(blocks)
            ch_x = out_ch

        self.conv_out = nn.Sequential(
            nn.GroupNorm(min(8, dims[0]), dims[0]),
            nn.SiLU(),
            nn.Conv2d(dims[0], in_channels, kernel_size=3, padding=1),
        )

    def forward(
        self,
        xt: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        if xt is None:
            raise ValueError("UNet requires `xt`.")
        if t is None:
            t = torch.zeros(xt.shape[0], 1, device=xt.device, dtype=xt.dtype)
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        if t.dim() != 2 or t.shape[1] != 1:
            raise ValueError(f"t must be [B, 1], got {tuple(t.shape)}")

        if self.data_dim is not None and xt.dim() == 2:
            xt = vector_to_spatial(xt, self.data_dim)

        t_emb = sinusoidal_time_embedding(t, self.time_dim)
        t_emb = self.time_mlp(t_emb)
        if cond is not None and not isinstance(self.cond_proj, nn.Identity):
            t_emb = t_emb + self.cond_proj(cond)

        x = self.conv_in(xt)
        skips: list[torch.Tensor] = []

        for lev in range(self.depth):
            for block in self.enc_blocks[lev]:
                x = block(x, t_emb)
            skips.append(x)
            x = self.enc_downs[lev](x)

        for layer in self.mid:
            x = layer(x, t_emb)

        for lev in range(self.depth):
            skip = skips.pop()
            x = self.dec_ups[lev](x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = torch.cat([x, skip], dim=1)
            for block in self.dec_blocks[lev]:
                x = block(x, t_emb)

        pred = self.conv_out(x)
        if self.data_dim is not None:
            pred = spatial_to_vector(pred)
        return {"pred": pred}
