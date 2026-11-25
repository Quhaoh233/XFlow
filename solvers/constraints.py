"""Constraint kwargs helper for physics-constrained solvers."""
from __future__ import annotations

from typing import Any


def physics_sample_kwargs(cfg: Any) -> dict[str, Any]:
    """Return extra kwargs for ``physics_constrained`` solver; empty dict otherwise."""
    if str(getattr(cfg, "solver", "")).lower() != "physics_constrained":
        return {}
    kwargs: dict[str, Any] = {}
    for key in (
        "constraint",
        "sphere_r2",
        "constraint_lam",
        "constraint_tol",
        "constraint_penalty_lr",
    ):
        val = getattr(cfg, key, None)
        if val is not None:
            kwargs[key] = val
    return kwargs
