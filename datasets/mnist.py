"""
MNIST as Flow Matching image targets ``x1`` (``[B,1,28,28]``, values in ``[0,1]``).

Use with :class:`dataloaders.image_loader.ImageDataLoader` (``dataloader: image``).
Data is downloaded to ``mnist_root`` in config (default ``data/mnist``).

Supports two local directory layouts:
- Legacy torchvision: ``{root}/raw/*.ubyte`` + ``{root}/processed/*.pt``
- Newer torchvision: ``{root}/MNIST/raw/*.ubyte``
If only raw exists without processed, builds ``processed`` locally to avoid broken LeCun download URLs.
"""

from __future__ import annotations

import os
import shutil

import torch
from torchvision import datasets, transforms
from torchvision.datasets.mnist import read_image_file, read_label_file

from utils.registry import DATASET_REGISTRY

_RAW_FILES = (
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte",
)

# LeCun mirror often 404; fallback mirrors (used only when local raw is missing)
_MNIST_MIRROR_URLS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz",
    "https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz",
    "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
    "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz",
]


def _raw_dir_complete(raw_dir: str) -> bool:
    return all(os.path.isfile(os.path.join(raw_dir, name)) for name in _RAW_FILES)


def _find_raw_dir(root: str) -> str | None:
    for candidate in (os.path.join(root, "raw"), os.path.join(root, "MNIST", "raw")):
        if _raw_dir_complete(candidate):
            return candidate
    return None


def _processed_exists(root: str) -> bool:
    proc = os.path.join(root, "processed")
    return os.path.isfile(os.path.join(proc, "training.pt")) and os.path.isfile(
        os.path.join(proc, "test.pt")
    )


def _sync_raw_dirs(root: str, source_raw: str) -> None:
    """Sync raw files into both ``{root}/raw`` (legacy) and ``{root}/MNIST/raw`` (modern torchvision)."""
    for dest_raw in (os.path.join(root, "raw"), os.path.join(root, "MNIST", "raw")):
        os.makedirs(dest_raw, exist_ok=True)
        if os.path.normcase(os.path.abspath(source_raw)) == os.path.normcase(
            os.path.abspath(dest_raw)
        ):
            continue
        for name in _RAW_FILES:
            src = os.path.join(source_raw, name)
            dst = os.path.join(dest_raw, name)
            if not os.path.isfile(dst):
                shutil.copy2(src, dst)


def _build_processed_from_raw(root: str) -> None:
    raw = os.path.join(root, "raw")
    processed = os.path.join(root, "processed")
    os.makedirs(processed, exist_ok=True)
    training_set = (
        read_image_file(os.path.join(raw, "train-images-idx3-ubyte")),
        read_label_file(os.path.join(raw, "train-labels-idx1-ubyte")),
    )
    test_set = (
        read_image_file(os.path.join(raw, "t10k-images-idx3-ubyte")),
        read_label_file(os.path.join(raw, "t10k-labels-idx1-ubyte")),
    )
    torch.save(training_set, os.path.join(processed, "training.pt"))
    torch.save(test_set, os.path.join(processed, "test.pt"))


def _download_raw_mirror(root: str) -> None:
    import gzip
    import urllib.request

    raw = os.path.join(root, "raw")
    os.makedirs(raw, exist_ok=True)
    for url in _MNIST_MIRROR_URLS:
        filename = url.rpartition("/")[2]
        gz_path = os.path.join(raw, filename)
        out_path = os.path.join(raw, filename.replace(".gz", ""))
        if os.path.isfile(out_path):
            continue
        print(f"Downloading {url}")
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = resp.read()
        with open(gz_path, "wb") as f:
            f.write(data)
        with gzip.open(gz_path, "rb") as zf, open(out_path, "wb") as out_f:
            out_f.write(zf.read())
        os.remove(gz_path)


def prepare_mnist_root(root: str, download: bool) -> tuple[str, bool]:
    """
    Normalize the MNIST directory layout and return ``(root, effective_download)``.

    If local raw already exists (including ``MNIST/raw`` layout), skip network download.
    """
    root = os.path.expanduser(root)
    os.makedirs(root, exist_ok=True)

    raw_dir = _find_raw_dir(root)
    if raw_dir is not None:
        _sync_raw_dirs(root, raw_dir)
        if not _processed_exists(root):
            print(f"Building MNIST processed tensors under {root}/processed ...")
            _build_processed_from_raw(root)
        return root, False

    if download:
        try:
            _download_raw_mirror(root)
            if _raw_dir_complete(os.path.join(root, "raw")):
                _sync_raw_dirs(root, os.path.join(root, "raw"))
                _build_processed_from_raw(root)
                return root, False
        except Exception as exc:
            raise RuntimeError(
                f"No MNIST raw files under {root!r} or {root}/MNIST/raw, "
                f"and mirror download failed: {exc}"
            ) from exc

    return root, download


@DATASET_REGISTRY.register("mnist")
class MNISTImageDataset:
    """Wrapper around ``torchvision.datasets.MNIST``; same interface as ``ImageFolderDataset``."""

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

        self.root, do_download = prepare_mnist_root(self.root, self.download)

        self._torch_ds = datasets.MNIST(
            self.root,
            train=self.train,
            download=do_download,
            transform=transforms.ToTensor(),
        )

    @property
    def torch_dataset(self) -> datasets.MNIST:
        return self._torch_ds

    @property
    def num_channels(self) -> int:
        return 1
