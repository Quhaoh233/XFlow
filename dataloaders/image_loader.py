from __future__ import annotations
from typing import Iterator, Optional
import torch
from utils.registry import DATALOADER_REGISTRY

def _is_torch_backend_dataset(dataset: object) -> bool:
    """Same contract as ``MNISTImageDataset`` and similar wrappers."""
    return all(
        hasattr(dataset, name)
        for name in ("torch_dataset", "batch_size", "num_workers", "pin_memory", "drop_last")
    )


@DATALOADER_REGISTRY.register("image")
class ImageDataLoader:
    """
    Infinite iteration over shuffled batches; yields ``{'x1': tensor [B,C,H,W]}`` in ``[0,1]``.
    """

    def __init__(self, dataset):
        if not _is_torch_backend_dataset(dataset):
            raise TypeError(
                "ImageDataLoader expects a torchvision-backed dataset wrapper "
                "(e.g. image_folder or mnist) with attributes: "
                "torch_dataset, batch_size, num_workers, pin_memory, drop_last; "
                f"got {type(dataset).__name__}"
            )
        self.dataset = dataset
        self._loader: Optional[torch.utils.data.DataLoader] = None
        self._current_bs: Optional[int] = None
        self._it: Optional[Iterator] = None

    def _ensure_loader(self, batch_size: int) -> None:
        if self._loader is not None and self._current_bs == batch_size:
            return
        self._current_bs = batch_size
        self._loader = torch.utils.data.DataLoader(
            self.dataset.torch_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=self.dataset.num_workers,
            pin_memory=self.dataset.pin_memory,
            drop_last=self.dataset.drop_last,
            persistent_workers=self.dataset.num_workers > 0,
        )
        self._it = iter(self._loader)

    def batches_per_epoch(self, batch_size: int) -> int:
        """Number of batches per epoch at the given batch_size (aligned with ``steps_per_epoch``)."""
        self._ensure_loader(batch_size)
        assert self._loader is not None
        return len(self._loader)

    def sample_batch(self, batch_size: int, device: str) -> dict:
        self._ensure_loader(batch_size)
        assert self._it is not None
        try:
            x, y = next(self._it)
        except StopIteration:
            self._it = iter(self._loader)
            x, y = next(self._it)

        x = x.to(device, non_blocking=self.dataset.pin_memory and device.startswith("cuda"))
        # Keep raw labels for conditional training; conditioner decides how to embed / drop them.
        if y is None:
            return {"x1": x}
        y = torch.as_tensor(y)
        y = y.to(device, non_blocking=self.dataset.pin_memory and device.startswith("cuda"))
        return {"x1": x, "label": y}
