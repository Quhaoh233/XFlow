"""
Matplotlib helpers for 2D scatter plots and image grids.
"""
import numpy as np
import torch
from torchvision.utils import make_grid


def plot_samples(real_samples, fake_samples, save_path: str, title: str = "Flow Matching samples"):
    import matplotlib.pyplot as plt
    """
    Side-by-side scatter: real data vs model-generated samples.

    Args:
        real_samples: Tensor ``[N, 2]`` of real samples from the dataset.
        fake_samples: Tensor ``[N, 2]`` of model outputs (e.g. solver endpoint).
        save_path: PNG output path (parent directory must exist).
        title: Figure suptitle.
    """
    real_samples = real_samples.detach().cpu().numpy()
    fake_samples = fake_samples.detach().cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].scatter(real_samples[:, 0], real_samples[:, 1], s=5, alpha=0.6)
    axes[0].set_title("real samples")
    axes[0].set_xlim(-4, 4)
    axes[0].set_ylim(-4, 4)

    axes[1].scatter(fake_samples[:, 0], fake_samples[:, 1], s=5, alpha=0.6, color="orange")
    axes[1].set_title("generated samples")
    axes[1].set_xlim(-4, 4)
    axes[1].set_ylim(-4, 4)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_image_grids(
    real_samples: torch.Tensor,
    fake_samples: torch.Tensor,
    save_path: str,
    title: str = "Flow Matching samples",
    max_images: int = 64,
    nrow: int = 8,
) -> None:
    import matplotlib.pyplot as plt
    """
    Side-by-side real vs generated images (``[N,C,H,W]``, grayscale or RGB, values roughly in ``[0,1]``).
    """
    n = int(min(max_images, real_samples.shape[0], fake_samples.shape[0]))
    real_cpu = real_samples[:n].detach().cpu()
    fake_cpu = fake_samples[:n].detach().cpu()
    grid_r = make_grid(real_cpu, nrow=nrow, normalize=False)
    grid_f = make_grid(fake_cpu, nrow=nrow, normalize=False)

    def to_plot(g: torch.Tensor):
        arr = g.permute(1, 2, 0).numpy()
        arr = np.clip(arr, 0.0, 1.0)
        if arr.shape[2] == 1:
            return arr[:, :, 0], "gray"
        return arr, None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    imr, cr = to_plot(grid_r)
    imf, cf = to_plot(grid_f)
    if cr:
        axes[0].imshow(imr, cmap=cr, vmin=0.0, vmax=1.0)
        axes[1].imshow(imf, cmap=cf, vmin=0.0, vmax=1.0)
    else:
        axes[0].imshow(imr)
        axes[1].imshow(imf)
    axes[0].set_title("real")
    axes[0].axis("off")
    axes[1].set_title("generated")
    axes[1].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_flow_comparison(
    real_samples: torch.Tensor,
    fake_samples: torch.Tensor,
    save_path: str,
    title: str = "Flow Matching samples",
) -> None:
    """
    Choose 2D scatter or image grid from tensor rank (``[B,2]`` vs ``[B,C,H,W]``).
    """
    r = real_samples.detach()
    if r.dim() == 2 and r.shape[1] == 2:
        plot_samples(real_samples, fake_samples, save_path, title=title)
    elif r.dim() == 4:
        plot_image_grids(real_samples, fake_samples, save_path, title=title)
    else:
        raise ValueError(
            f"Unsupported sample shape for plotting: {tuple(r.shape)} "
            "(expected [B,2] for scatter or [B,C,H,W] for images)"
        )
