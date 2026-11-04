"""
CIFAR-10 as Flow Matching image targets ``x1`` (``[B,3,32,32]``, values in ``[0,1]``).

Use with :class:`dataloaders.image_loader.ImageDataLoader` (``dataloader: image``).
Data is downloaded to ``cifar10_root`` in config (default ``data/cifar10``).
"""

from __future__ import annotations

import os

from torchvision import datasets, transforms

from utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register("cifar10")
class CIFAR10ImageDataset:
    """Wrapper around ``torchvision.datasets.CIFAR10``; same interface as ``MNISTImageDataset``."""

    def __init__(
        self,
        root: str,
        train: bool = True,
        download: bool = True,
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = True,
        drop_last: bool = True,
    ):
        self.root = os.path.expanduser(root)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory)
        self.drop_last = bool(drop_last)
        self.train = bool(train)
        self.download = bool(download)

        self._torch_ds = datasets.CIFAR10(
            self.root,
            train=self.train,
            download=self.download,
            transform=transforms.ToTensor(),
        )

    @property
    def torch_dataset(self) -> datasets.CIFAR10:
        return self._torch_ds

    @property
    def num_channels(self) -> int:
        return 3
