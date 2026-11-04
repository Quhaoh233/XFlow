"""
Stochastic path (scheme A notation):

    x_t = α_t x_1 + β_t x_0 + δ_t r

where x_0 ~ N(0, I) (or given by a coupling) and r ~ N(0, I).

Constraints:
    α_0=0, β_0=1; α_1=1, β_1=0,
    δ0=δ1=0,
    δt>0, ∀t∈(0,1),
    δt∈C2([0,1]),

"""

from __future__ import annotations

import torch

from paths.score import AffineScorePathMixin, LinearAffineCoefficientsMixin, broadcast_time
from utils.registry import PATH_REGISTRY

_BROWNIAN_T_EPS = 1e-6


def _bridge_scale(t_b: torch.Tensor, *, coeff: float) -> torch.Tensor:
    """``sqrt(coeff * t(1-t))`` with clamp at boundaries."""
    t_prod = torch.clamp(t_b * (1.0 - t_b), min=_BROWNIAN_T_EPS)
    return torch.sqrt(coeff * t_prod)


@PATH_REGISTRY.register("brownian")
class BrownianPath(AffineScorePathMixin, LinearAffineCoefficientsMixin):
    r"""
    Brownian bridge path (diffusion coefficient 2):

        x_t = (1-t)x_0 + t x_1 + \sqrt{2t(1-t)}\,\epsilon
    """

    def sample_time(self, batch_size: int, device: str = "cpu"):
        return torch.rand(batch_size, 1, device=device)

    def build(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        t_b = broadcast_time(t, x0)
        r = torch.randn_like(x0)
        scale = _bridge_scale(t_b, coeff=2.0)
        xt = (1.0 - t_b) * x0 + t_b * x1 + scale * r
        target = x1 - x0 + (1.0 - 2.0 * t_b) / scale * r
        return {"t": t, "xt": xt, "target": target, "noise": r}


@PATH_REGISTRY.register("schrodinger")
class SchrodingerPath(AffineScorePathMixin, LinearAffineCoefficientsMixin):
    r"""
    Schrödinger bridge (entropy-regularized OT, reference Brownian motion, diffusion coefficient 1):

        x_t = (1-t)x_0 + t x_1 + \sqrt{t(1-t)}\,\epsilon

    Compared to :class:`BrownianPath`, the noise term is ``\sqrt{t(1-t)}`` rather than ``\sqrt{2t(1-t)}``.
    """

    def sample_time(self, batch_size: int, device: str = "cpu"):
        return torch.rand(batch_size, 1, device=device)

    def build(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        t_b = broadcast_time(t, x0)
        r = torch.randn_like(x0)
        scale = _bridge_scale(t_b, coeff=1.0)
        xt = (1.0 - t_b) * x0 + t_b * x1 + scale * r
        # d/dt sqrt(t(1-t)) = (1-2t) / (2*scale)
        target = x1 - x0 + (1.0 - 2.0 * t_b) / (2.0 * scale) * r
        return {"t": t, "xt": xt, "target": target, "noise": r}
