from __future__ import annotations
import torch
from utils.registry import COUPLING_REGISTRY


@COUPLING_REGISTRY.register("independent")
class IndependentCoupling():
    
    def sample(self, x1: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Sample x₀ (noise) and x₁ (data) independently with no coupling between them.
        
        π0,1(x0,x1) = p0(x0)p1(x1)

        Args:
            x1: Target samples, typically shape ``[B, ...]``.

        Returns:
            dict with:
                - ``x0``: Gaussian noise with the same shape as ``x1``
                - ``x1``: Original target samples
        """
        return {
            "x0": torch.randn_like(x1),
            "x1": x1,
        }