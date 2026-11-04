from __future__ import annotations
import math
from typing import Any
import torch
from utils.registry import COUPLING_REGISTRY
import torch.nn.functional as F


'''

π0,1(x0,x1) = p0|1(x0|x1)p1(x1)

Four variants:
1. Add Gaussian noise
2. Downsample (super-resolution tasks)
3. Grayscale (video colorization)
4. Mask (text, protein sequences, or categorical image tokens)
'''
# ===================== Gaussian noise =====================
@COUPLING_REGISTRY.register("conditional_gaussian")
class ConditionalGaussianCoupling():
    """
    Gaussian linear interpolation
    x0 = alpha * x1 + (1-alpha) * eps
    eps ~ N(0, I)

    Args:
        alpha: Fraction of target signal to retain.
        x1: Target samples, typically shape ``[B, ...]``.

    Returns:
        dict with:
            - ``x0``: Gaussian linear interpolation with the same shape as ``x1``
            - ``x1``: Original target samples
    """
    def __init__(self, alpha: float = 0.0):
        self.alpha = alpha

    def sample(self, x1: torch.Tensor) -> dict[str, Any]:
        eps = torch.randn_like(x1)
        x0 = self.alpha * x1 + (1-self.alpha) * eps
        return {"x0": x0, "x1": x1}

# ===================== Downsample (provisional) =====================
@COUPLING_REGISTRY.register("conditional_downsample")
class ConditionalDownsampleCoupling():
    """
    x0 is a downsampled version of x1 (for super-resolution).
    Shrink then upsample back to the original size so shapes match.
    """
    def __init__(self, scale: int = 4):
        self.scale = scale

    def sample(self, x1: torch.Tensor) -> dict[str, Any]:
        # x1 shape: (B, C, H, W)
        B, C, H, W = x1.shape

        # Downsample
        x_low = F.interpolate(x1, scale_factor=1.0/self.scale, mode="bilinear", align_corners=False)

        # Upsample to original size so x0 matches x1 shape
        x0 = F.interpolate( x_low, size=(H, W), mode="bilinear", align_corners=False)
        return {"x0": x0, "x1": x1}


# ===================== Grayscale (provisional) =====================
@COUPLING_REGISTRY.register("conditional_grayscale")
class ConditionalGrayscaleCoupling():
    """
    BT.601 weights
    gray = 0.299 * x1[:, 0:1] + 0.587 * x1[:, 1:2] + 0.114 * x1[:, 2:3]
    
    x0 is the grayscale image of x1 (for image colorization).
    Input must be RGB with 3 channels.
    """
    def __init__(self):
        self.gray_weights = torch.tensor([0.299, 0.587, 0.114], device='cuda' if torch.cuda.is_available() else 'cpu').view(1, 3, 1, 1)

    def sample(self, x1: torch.Tensor) -> dict[str, Any]:
        assert x1.shape[1] == 3, "Input must be RGB (3 channels)"
        
        # Weighted sum is more efficient than a full matmul here
        gray = torch.sum(x1 * self.gray_weights, dim=1, keepdim=True)
        x0 = gray.repeat(1, 3, 1, 1)
        return {"x0": x0, "x1": x1}


# ===================== Random mask (provisional) =====================
@COUPLING_REGISTRY.register("conditional_mask")
class ConditionalMaskCoupling():
    """
    Randomly mask a fraction of positions; masked entries become 0 or ``mask_token``.
    Suitable for inpainting, text, and discrete sequences.
    """
    def __init__(self, mask_ratio: float, mask_id: int):
        self.mask_ratio = mask_ratio
        self.mask_id = mask_id

    def sample(self, x1: torch.Tensor) -> dict[str, Any]:
        *prefix, L = x1.shape
        mask = torch.rand(*prefix, L, device=x1.device) < self.mask_ratio

        x0 = x1.clone()
        x0[mask] = self.mask_id
        return {"x0": x0, "x1": x1, "mask": mask}
