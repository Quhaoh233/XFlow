"""
Euler–Maruyama SDE integration: Gaussian diffusion on top of the Euler drift, optional Stratonovich–Milstein correction.

Discrete update (step size ``h = 1/steps``)::

    x_{t+h} = x_t + h v_θ(x_t, t) + √h σ_t ε_t
            + [optional] ½ σ_t σ_t' ( (√h ε_t)² − h )

Here ``ε_t ∼ N(0, I)`` matches the shape of ``x``. ``σ_t`` may be constant (``sigma``) or from ``sigma_fn(t)``
(e.g. aligned with ``δ_t`` on the probability path). For constant diffusion, ``σ' = 0`` and the Milstein term vanishes.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import torch

from utils.registry import SOLVER_REGISTRY

# Matches δ_t = sqrt(2t(1-t)) in paths.stochastic.BrownianPath; clamp at boundaries for stability
_BROWNIAN_T_EPS = 1e-6


def sigma_fn(t: torch.Tensor) -> torch.Tensor:
    """σ(t) = √(2t(1−t)); ``t`` has shape ``(B, 1)``."""
    t_prod = torch.clamp(t * (1.0 - t), min=_BROWNIAN_T_EPS)
    return torch.sqrt(2.0 * t_prod)


def sigma_prime_fn(t: torch.Tensor) -> torch.Tensor:
    """σ'(t) = (1 − 2t) / σ(t)。"""
    s = sigma_fn(t)
    return (1.0 - 2.0 * t) / s


def _broadcast_time_coeff(coeff: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Broadcast coefficients of shape ``(B, 1, ...)`` to match ``x``'s rank."""
    out = coeff
    while out.dim() < x.dim():
        out = out.unsqueeze(-1)
    return out


@SOLVER_REGISTRY.register("euler_maruyama")
class EulerMaruyamaSolver:
    """Euler–Maruyama: ``x += h v + √h σ ε``, optional Milstein correction for diagonal noise."""

    @torch.no_grad()
    def sample(self, model, x0: torch.Tensor, steps: int, device: str = "cpu", **model_kwargs):
        """
        Same ``model`` / ``guidance`` conventions as :class:`solvers.euler.EulerSolver`.

        Extra keyword arguments
        -----------------------
        sigma : float
            Constant diffusion ``σ ≥ 0``. Used when ``sigma_fn`` is omitted and ``sigma>0``; if ``sigma=0``,
            defaults to ``σ(t)=√(2t(1−t))`` (still adds diffusion noise).
        sigma_fn :
            If given, ``σ_t = sigma_fn(t)`` with ``t`` of shape ``(B, 1)``; return value must broadcast over ``x``.
            Takes precedence over ``sigma``. When omitted and ``sigma=0``, default is
            ``σ(t)=√(2t(1−t))`` (see module-level :func:`sigma_fn`).
        use_milstein : bool
            Whether to add ``½ σ σ' ((√h ε)² − h)`` (elementwise, diagonal noise). Default ``False``.
        sigma_prime_fn :
            ``σ'(t)`` with the same signature as ``sigma_fn``; required when ``use_milstein`` and ``σ`` depends on ``t``.
            With the default ``sigma_fn``, defaults to ``σ'(t)=(1−2t)/σ(t)``. For constant ``σ``, derivative is 0 and may be omitted.
        """
        model.eval()
        x = x0.to(device)
        h = 1.0 / steps
        sqrt_h = math.sqrt(h)
        trajectory = [x.clone()]
        B = x.shape[0]

        sigma = float(model_kwargs.pop("sigma", 0.0))
        sigma_fn_kw: Callable[[torch.Tensor], torch.Tensor] | None = model_kwargs.pop(
            "sigma_fn", None
        )
        use_milstein = bool(model_kwargs.pop("use_milstein", False))
        sigma_prime_fn_kw: Callable[[torch.Tensor], torch.Tensor] | None = model_kwargs.pop(
            "sigma_prime_fn", None
        )

        if sigma_fn_kw is not None:
            sigma_at_t = sigma_fn_kw
            sigma_prime_at_t = sigma_prime_fn_kw
        elif sigma != 0.0:
            sigma_at_t = None
            sigma_prime_at_t = sigma_prime_fn_kw
        else:
            sigma_at_t = sigma_fn
            sigma_prime_at_t = sigma_prime_fn_kw if sigma_prime_fn_kw is not None else sigma_prime_fn

        pred_target = str(model_kwargs.pop("pred_target", "velocity")).lower()
        guidance_scale = model_kwargs.pop("guidance_scale", None)
        cond = model_kwargs.get("cond", None)
        uncond_cond = model_kwargs.pop("uncond_cond", None)
        model_kwargs.pop("extra", None)

        def _v(xt: torch.Tensor, tt: torch.Tensor) -> torch.Tensor:
            if guidance_scale is not None and cond is not None:
                uncond_kwargs = dict(model_kwargs)
                if uncond_cond is not None:
                    uncond_kwargs["cond"] = uncond_cond
                else:
                    uncond_kwargs.pop("cond", None)
                v_uncond = model(xt=xt, t=tt, **uncond_kwargs)["pred"]
                v_cond = model(xt=xt, t=tt, **model_kwargs)["pred"]
                w = float(guidance_scale)
                return (1.0 - w) * v_uncond + w * v_cond
            return model(xt=xt, t=tt, **model_kwargs)["pred"]

        def _sigma_at(t: torch.Tensor) -> torch.Tensor:
            if sigma_at_t is not None:
                s = sigma_at_t(t)
                if not isinstance(s, torch.Tensor):
                    s = torch.as_tensor(s, device=x.device, dtype=x.dtype)
                else:
                    s = s.to(device=x.device, dtype=x.dtype)
            else:
                s = torch.full((B, 1), sigma, device=x.device, dtype=x.dtype)
            return _broadcast_time_coeff(s, x)

        def _sigma_prime_at(t: torch.Tensor) -> torch.Tensor:
            if sigma_prime_at_t is None:
                return torch.zeros_like(x)
            sp = sigma_prime_at_t(t)
            if not isinstance(sp, torch.Tensor):
                sp = torch.as_tensor(sp, device=x.device, dtype=x.dtype)
            else:
                sp = sp.to(device=x.device, dtype=x.dtype)
            return _broadcast_time_coeff(sp, x)

        for i in range(steps):
            t = torch.full((B, 1), i / steps, device=device, dtype=x.dtype)
            v = _v(x, t)
            sig = _sigma_at(t)

            if sigma_at_t is None and sigma == 0.0:
                x = x + h * v
            else:
                eps = torch.randn_like(x)
                x = x + h * v + sqrt_h * sig * eps
                if use_milstein:
                    sp = _sigma_prime_at(t)
                    # (sqrt(h) * eps)^2 - h = h * (eps^2 - 1) elementwise
                    x = x + 0.5 * sig * sp * (h * (eps * eps - 1.0))

            trajectory.append(x.clone())

        return {
            "x1_hat": x,
            # "trajectory": trajectory,  # not used yet
        }
