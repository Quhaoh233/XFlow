"""
Discrete paths using a Bernoulli interpolation:

        xt[i] = x1[i] with prob kt
               = x0[i] otherwise

Velocity-field target:

        u_t^i(y_i, x | x0, x1)
        = dot_kt / (1 - kt) * (delta_{x_i^1}(y_i) - delta_{x_i}(y_i))
"""
from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn.functional as F

from utils.registry import PATH_REGISTRY

_DISCRETE_T_EPS = 1e-6


def _default_kt(t: torch.Tensor) -> torch.Tensor:
    return t


class _DiscretePathBase:
    """Shared discrete-path setup: reads vocabulary size from ``cfg.vocab_size``."""

    def __init__(
        self,
        cfg: Any = None,
        *,
        kt: Callable[[torch.Tensor], torch.Tensor] | None = None,
        vocab_size: int | None = None,
    ):
        self.kt = kt or _default_kt
        if vocab_size is not None:
            self.vocab_size = int(vocab_size)
        elif cfg is not None and getattr(cfg, "vocab_size", None) is not None:
            self.vocab_size = int(cfg.vocab_size)
        else:
            self.vocab_size = 256

    def sample_time(self, batch_size: int, device: str = "cpu"):
        return torch.rand(batch_size, 1, device=device)

    def _kt_and_dot(self, t: torch.Tensor, ref: torch.Tensor):
        t_b = broadcast_time_discrete(t, ref)
        t_req = t_b.detach().clone().requires_grad_(True)
        kt = self.kt(t_req)
        dot_kt = torch.autograd.grad(
            kt,
            t_req,
            grad_outputs=torch.ones_like(kt),
            create_graph=True,
            retain_graph=True,
        )[0]
        return _expand_schedule(kt, ref), _expand_schedule(dot_kt, ref)


def _expand_schedule(schedule: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Broadcast a ``[B,1]`` schedule to the same shape as ``ref`` (``[B]`` or ``[B,L]``)."""
    if ref.dim() == 1 and schedule.dim() == 2 and schedule.shape[-1] == 1:
        return schedule.squeeze(-1)
    s = schedule
    while s.dim() < ref.dim():
        s = s.unsqueeze(-1)
    return s.expand_as(ref)


def broadcast_time_discrete(t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    t_b = t
    while t_b.dim() < ref.dim():
        t_b = t_b.unsqueeze(-1)
    return t_b


@PATH_REGISTRY.register("discrete_linear")
class DiscreteLinearPath(_DiscretePathBase):
    def build(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        kt, dot_kt = self._kt_and_dot(t, x0)
        m = torch.distributions.Bernoulli(probs=kt).sample().bool()
        xt = torch.where(m, x1, x0)

        denom = (1.0 - kt).clamp_min(_DISCRETE_T_EPS)
        factor = (dot_kt / denom).unsqueeze(-1)
        target = factor * (
            F.one_hot(x1.long(), self.vocab_size)
            - F.one_hot(xt.long(), self.vocab_size)
        ).float()

        return {"t": t, "xt": xt, "target": target}


@PATH_REGISTRY.register("discrete_noise")
class DiscreteNoisePath(_DiscretePathBase):
    """
    Bernoulli interpolation plus uniform noise corruption:

    1. With probability ``k_t`` take ``x1``, otherwise ``x0``;
    2. With probability ``η_t = noise_ratio * (1 - k_t)`` replace coordinates with ``Uniform(0, V-1)``.

    Target combines linear and uniform-noise terms in one-hot space (mean field ``1/V``).
    """

    def __init__(
        self,
        cfg: Any = None,
        *,
        kt: Callable[[torch.Tensor], torch.Tensor] | None = None,
        vocab_size: int | None = None,
        noise_ratio: float | None = None,
    ):
        super().__init__(cfg=cfg, kt=kt, vocab_size=vocab_size)
        if noise_ratio is not None:
            self.noise_ratio = float(noise_ratio)
        elif cfg is not None:
            self.noise_ratio = float(getattr(cfg, "discrete_noise_ratio", 0.5))
        else:
            self.noise_ratio = 0.5

    def build(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        kt, dot_kt = self._kt_and_dot(t, x0)
        eta = self.noise_ratio * (1.0 - kt)
        dot_eta = -self.noise_ratio * dot_kt

        m = torch.distributions.Bernoulli(probs=kt).sample().bool()
        xt = torch.where(m, x1, x0)

        noise_mask = torch.distributions.Bernoulli(probs=_expand_schedule(eta, x0)).sample().bool()
        random_tok = torch.randint(
            0, self.vocab_size, xt.shape, device=xt.device, dtype=xt.dtype
        )
        xt = torch.where(noise_mask, random_tok, xt)

        denom_lin = (1.0 - kt).clamp_min(_DISCRETE_T_EPS)
        factor_lin = (dot_kt / denom_lin).unsqueeze(-1)

        oh_xt = F.one_hot(xt.long(), self.vocab_size).float()
        oh_x1 = F.one_hot(x1.long(), self.vocab_size).float()
        target = factor_lin * (oh_x1 - oh_xt)

        denom_noise = (1.0 - eta).clamp_min(_DISCRETE_T_EPS)
        factor_noise = (dot_eta / denom_noise).unsqueeze(-1)
        uniform = torch.full(
            (self.vocab_size,),
            1.0 / self.vocab_size,
            device=xt.device,
            dtype=target.dtype,
        )
        target = target + factor_noise * (uniform - oh_xt)

        return {"t": t, "xt": xt, "target": target}
