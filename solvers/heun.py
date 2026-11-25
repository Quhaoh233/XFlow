"""
Second-order Heun (improved Euler) sampler for smoother integration than plain Euler.

Uses a predictor step and a corrector averaging slopes at ``t`` and ``t+dt``.
On the last step, skips correction to land exactly at ``t=1`` with one fewer model evaluation.
"""
import torch
from utils.registry import SOLVER_REGISTRY


@SOLVER_REGISTRY.register("heun")
class HeunSolver:
    """Heun method for integrating a learned velocity field."""

    @torch.no_grad()
    def sample(self, model, x0: torch.Tensor, steps: int, device: str = "cpu", **model_kwargs):
        """
        Same interface contract as ``EulerSolver.sample``.

        On non-final steps uses ``x += 0.5 * dt * (v_t + v_{t+1})`` where ``v_{t+1}``
        is evaluated at the Euler predictor point.
        """
        model.eval()

        x = x0.to(device)
        dt = 1.0 / steps
        trajectory = [x.clone()]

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

        for i in range(steps):
            t_value = i / steps
            t = torch.full((x.shape[0], 1), t_value, device=device)

            v_t = _v(x, t)

            x_pred = x + dt * v_t

            if i == steps - 1:
                x = x_pred
            else:
                t_next_value = (i + 1) / steps
                t_next = torch.full((x.shape[0], 1), t_next_value, device=device)

                v_next = _v(x_pred, t_next)

                x = x + 0.5 * dt * (v_t + v_next)

            trajectory.append(x.clone())

        return {
            "x1_hat": x,
            # "trajectory": trajectory,  # not used yet
        }