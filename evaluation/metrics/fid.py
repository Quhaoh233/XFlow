"""
Fréchet Inception Distance (FID) using torchvision Inception v3 pool features.

Requires ``scipy`` for the matrix square root in the Fréchet term (``pip install scipy``).
"""

from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.registry import METRIC_REGISTRY


def _maybe_import_scipy_sqrtm():
    try:
        from scipy import linalg

        return linalg.sqrtm
    except ImportError as exc:
        raise ImportError("FID evaluation requires SciPy. Install with: pip install scipy") from exc


def _image_space_to_01(x: torch.Tensor, metric_image_space: str) -> torch.Tensor:
    """Map batch ``x`` to roughly ``[0, 1]`` for preprocessing."""
    s = str(metric_image_space).lower().replace("-", "_")
    if s in ("0_1", "01"):
        return x.clamp(0.0, 1.0)
    if s in ("neg1_1", "n1_1", "minus1_1"):
        return ((x + 1.0) * 0.5).clamp(0.0, 1.0)
    raise ValueError(f"Unknown metric_image_space={metric_image_space!r}; use 0_1 or -1_1")


def _to_inception_input(x: torch.Tensor, metric_image_space: str) -> torch.Tensor:
    """
    ``x``: ``[B, C, H, W]`` in project pixel convention → ``[B, 3, 299, 299]`` ImageNet-normalized.
    """
    x = _image_space_to_01(x, metric_image_space)
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    elif x.shape[1] != 3:
        raise ValueError(f"FID expects 1 or 3 input channels, got C={x.shape[1]}")

    x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)

    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


def _build_inception_backbone(device: str, dtype: torch.dtype) -> nn.Module:
    """
    Newer torchvision insists on ``aux_logits=True`` when loading ImageNet Inception v3 weights.
    In ``eval()`` mode the forward pass still returns a single main logits tensor (no aux tuple).
    """
    try:
        from torchvision.models import Inception_V3_Weights, inception_v3

        net = inception_v3(
            weights=Inception_V3_Weights.IMAGENET1K_V1,
            aux_logits=True,
            transform_input=False,
        )
    except Exception:
        from torchvision.models import inception_v3

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            net = inception_v3(pretrained=True, aux_logits=True, transform_input=False)

    net.fc = nn.Identity()
    net.eval()
    return net.to(device=device, dtype=dtype)


@METRIC_REGISTRY.register("fid")
class FIDMetric:
    """
    Computes FID between two sets of images using Inception features (2048-dim).
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self._metric_space: str = str(getattr(cfg, "metric_image_space", "0_1"))
        self._feature_dtype = torch.float32

    @torch.no_grad()
    def extract_features(
        self,
        images: torch.Tensor,
        device: str,
        *,
        batch_size: int,
        inception: nn.Module | None = None,
    ) -> np.ndarray:
        """
        Parameters
        ----------
        images : Tensor [N, C, H, W]
        """
        if images.dim() != 4:
            raise ValueError(f"images must be [N,C,H,W], got {tuple(images.shape)}")

        inc = inception if inception is not None else _build_inception_backbone(device, self._feature_dtype)
        n = int(images.shape[0])
        feats: list[torch.Tensor] = []
        it = range(0, n, batch_size)
        pbar = None
        if bool(getattr(self.cfg, "progress_bar", True)):
            try:
                from tqdm.auto import tqdm

                pbar = tqdm(
                    it,
                    total=(n + batch_size - 1) // batch_size,
                    desc="FID inception",
                    leave=False,
                )
                it = pbar
            except Exception:
                pbar = None
        try:
            for start in it:
                batch = images[start : start + batch_size].to(device=device, dtype=self._feature_dtype)
                inp = _to_inception_input(batch, self._metric_space)
                out = inc(inp)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                feats.append(out.detach().float().cpu())
        finally:
            if pbar is not None:
                pbar.close()
        return torch.cat(feats, dim=0).numpy()

    @staticmethod
    def _sanitize_features(features: np.ndarray) -> np.ndarray:
        """Replace non-finite values so covariance / sqrtm stay well-defined."""
        feats = np.asarray(features, dtype=np.float64)
        if not np.isfinite(feats).all():
            n_bad = int(np.size(feats) - np.isfinite(feats).sum())
            warnings.warn(
                f"FID: replacing {n_bad} non-finite feature values with 0.",
                UserWarning,
                stacklevel=3,
            )
            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        return feats

    @staticmethod
    def frechet_distance(features_real: np.ndarray, features_fake: np.ndarray) -> float:
        """
        numpy ``[N, D]`` feature matrices → scalar FID.
        """
        sqrtm = _maybe_import_scipy_sqrtm()

        features_real = FIDMetric._sanitize_features(features_real)
        features_fake = FIDMetric._sanitize_features(features_fake)

        mu_r = np.mean(features_real, axis=0)
        mu_f = np.mean(features_fake, axis=0)
        sigma_r = np.cov(features_real, rowvar=False)
        sigma_f = np.cov(features_fake, rowvar=False)
        d = sigma_r.shape[0]
        ridge = 1e-4 * np.eye(d)
        sigma_r = sigma_r + ridge
        sigma_f = sigma_f + ridge

        diff = mu_r - mu_f
        mean_term = float(np.sum(diff * diff))

        try:
            covmean = sqrtm(sigma_r.dot(sigma_f))
        except ValueError:
            warnings.warn(
                "FID: matrix sqrt failed (singular covariance); returning inf.",
                UserWarning,
                stacklevel=2,
            )
            return float("inf")
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        if not np.isfinite(covmean).all():
            warnings.warn(
                "FID: non-finite covmean from matrix sqrt; returning inf.",
                UserWarning,
                stacklevel=2,
            )
            return float("inf")
        trace_term = float(np.trace(sigma_r) + np.trace(sigma_f) - 2.0 * np.trace(covmean))
        fid = mean_term + trace_term
        if not np.isfinite(fid):
            return float("inf")
        return fid

    def compute(
        self,
        real_images: torch.Tensor,
        fake_images: torch.Tensor,
        device: str,
        *,
        batch_size: int | None = None,
    ) -> dict[str, float]:
        """
        Full pipeline: tensors on CPU or GPU → FID score.

        Trims to ``min(N_real, N_fake)`` if counts differ (warns once).
        """
        bs = int(batch_size if batch_size is not None else getattr(self.cfg, "fid_batch_size", 50))
        n_r = int(real_images.shape[0])
        n_f = int(fake_images.shape[0])
        if n_r != n_f:
            m = min(n_r, n_f)
            warnings.warn(
                f"FID: real N={n_r} != fake N={n_f}; using first {m} samples of each.",
                UserWarning,
                stacklevel=2,
            )
            real_images = real_images[:m]
            fake_images = fake_images[:m]

        if not torch.isfinite(fake_images).all():
            n_bad = int((~torch.isfinite(fake_images)).sum().item())
            warnings.warn(
                f"FID: {n_bad} non-finite fake pixels; replacing with 0 before Inception.",
                UserWarning,
                stacklevel=2,
            )
            fake_images = torch.nan_to_num(fake_images, nan=0.0, posinf=1.0, neginf=0.0)

        inc = _build_inception_backbone(device, self._feature_dtype)
        fr = self.extract_features(real_images, device, batch_size=bs, inception=inc)
        ff = self.extract_features(fake_images, device, batch_size=bs, inception=inc)
        fid = self.frechet_distance(fr, ff)
        return {"fid": float(fid), "num_samples": float(real_images.shape[0])}


def fid_between_numpy(
    features_real: np.ndarray,
    features_fake: np.ndarray,
) -> float:
    """Convenience wrapper for precomputed features."""
    return FIDMetric.frechet_distance(features_real, features_fake)

