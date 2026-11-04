"""
Random seed setup for reproducible experiments.

Sets Python, NumPy, and PyTorch CPU/CUDA seeds. Does not force cuDNN determinism;
configure separately for bit-identical GPU runs.
"""
import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fix global seeds for ``random``, ``numpy``, and ``torch``."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
