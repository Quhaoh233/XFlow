"""
Explicit Euler ODE integration on a uniform grid ``t in [0,1]``, ``dt = 1/steps``.

``pred_target: velocity`` → ``x_{k+1} = x_k + dt * v(x_k, t_k)``
``pred_target: x1``       → ``x_{k+1} = x_k + dt * (f(x_k,t_k) - x0_fixed)``
"""
import torch
from utils.registry import SOLVER_REGISTRY


@SOLVER_REGISTRY.register("euler")
class EulerSolver:
    """Forward Euler ODE integration."""

    @torch.no_grad()
    def sample(self, model, x0: torch.Tensor, steps: int, device: str = "cpu", **model_kwargs):
        """Return ``x1_hat`` and the state list ``trajectory``."""
        model.eval()
        x = x0.to(device)
        x0_fixed = x.clone()
        dt = 1.0 / steps
        trajectory = [x.clone()]
        B = x.shape[0]

        pred_target = str(model_kwargs.pop("pred_target", "velocity")).lower()
        guidance_scale = model_kwargs.pop("guidance_scale", None)
        cond = model_kwargs.get("cond", None)
        uncond_cond = model_kwargs.pop("uncond_cond", None)
        model_kwargs.pop("extra", None)

        def _pred(xt: torch.Tensor, tt: torch.Tensor) -> torch.Tensor:
            if guidance_scale is not None and cond is not None:
                uncond_kwargs = dict(model_kwargs)
                if uncond_cond is not None:
                    uncond_kwargs["cond"] = uncond_cond
                else:
                    uncond_kwargs.pop("cond", None)
                p_uncond = model(xt=xt, t=tt, **uncond_kwargs)["pred"]
                p_cond = model(xt=xt, t=tt, **model_kwargs)["pred"]
                w = float(guidance_scale)
                return (1.0 - w) * p_uncond + w * p_cond
            return model(xt=xt, t=tt, **model_kwargs)["pred"]

        for i in range(steps):
            t = torch.full((B, 1), i / steps, device=device, dtype=x.dtype)
            pred = _pred(x, t)
            if pred_target == "x1":
                # When predicting x1, ODE update from the linear interpolation path
                x = x + dt * (pred - x0_fixed)
            else:
                x = x + dt * pred
            trajectory.append(x.clone())

        return {
            "x1_hat": x,
            # "trajectory": trajectory  # not used yet
        }
