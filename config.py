"""
Global configuration for Flow Matching experiments.

Keys in YAML map to the :class:`Config` dataclass; unknown keys raise :class:`ValueError`
so typos are caught early. CLI overrides (see ``utils.cli``) are merged after YAML;
override entries with value ``None`` are ignored.
"""
from dataclasses import dataclass, fields
from typing import Any, Optional
import torch
import yaml
import warnings


def _migrate_legacy_schedule_keys(raw: dict[str, Any]) -> dict[str, Any]:
    """
    ``train_steps`` → ``epochs=1`` + ``steps_per_epoch=train_steps`` (legacy config compat).
    """
    out = dict(raw)
    if out.get("train_steps") is not None and out.get("epochs") is None:
        warnings.warn(
            "Config key 'train_steps' is deprecated: use 'epochs' and 'steps_per_epoch'. "
            "Interpreting as epochs=1, steps_per_epoch=train_steps.",
            DeprecationWarning,
            stacklevel=3,
        )
        out["epochs"] = 1
        out["steps_per_epoch"] = out.pop("train_steps")
    elif "train_steps" in out:
        out.pop("train_steps", None)

    return out


@dataclass
class Config:
    """
    Settings for a single experiment run.

    **Component names**: each string names one implementation registered in ``registry``
    and must match a ``@*_REGISTRY.register(...)`` key:
    """

    dataset: str = "mnist"
    dataloader: str = "image"
    coupling: str = "independent"
    # ``coupling: conditional_gaussian`` → x0 = alpha*x1 + (1-alpha)*eps (alpha=0 ≡ independent)
    coupling_alpha: float = 0.0
    path: str = "linear"
    model: str = "conv_image"
    loss: str = "std"
    # Model output semantics: ``velocity`` (v_theta) or ``x1`` (endpoint f_theta).
    pred_target: str = "velocity"
    # Contrastive FM (``loss: contrastive``): L = ||v-u_pos||^2 - λ||v-u_neg||^2
    contrastive_lambda: float = 0.2
    # Negative pairing: ``diff_class`` (prefer different label) or ``shuffle``.
    contrastive_neg_mode: str = "diff_class"
    # Incorporating score matching (``loss: incorporating_score``):
    # Score loss parametrization: "epsilon" (Example 23 noise-pred) or "score" (raw score MSE).
    score_param: str = "epsilon"
    solver: str = "euler"
    # Euler–Maruyama SDE solver (``solver: euler_maruyama``) options:
    # - sde_sigma: constant σ when sde_sigma_mode='const' (default 0.01; 0.0 = deterministic Euler),
    #   or scale factor c in σ(t)=c*sqrt(2t(1-t)) when sde_sigma_mode='bridge'.
    sde_sigma: Optional[float] = 0.01
    # Diffusion schedule for euler_maruyama: "const" or "bridge".
    sde_sigma_mode: str = "const"
    # Add Fokker–Planck score drift correction +½ σ_t² s_θ(x_t, t) (strict Flow Matching SDE).
    sde_score_drift: bool = False
    # Skip adding diffusion noise on the final step (i == steps - 1) to avoid residual pixel noise.
    sde_denoise_last_step: bool = True
    # path: riemannian -> path_manifold in {euclidean, sphere}
    path_manifold: str = "euclidean"
    # path: discrete_* -> token vocabulary size
    vocab_size: int = 256
    discrete_noise_ratio: float = 0.5
    # physics_constrained solver: constraint name (e.g. sphere) and optional hyperparams
    constraint: Optional[str] = None
    sphere_r2: Optional[float] = None
    constraint_lam: float = 0.1
    constraint_tol: float = 1e-2
    constraint_penalty_lr: float = 0.01
    optimizer: str = "adam"
    metrics: Optional[list[str]] = None  # None => use metric subsystem defaults
    metric_image_space: str = "0_1"  # 0_1 or -1_1 (for Inception-based image metrics)
    conditioner: str = "none"
    # Evaluation plumbing (adapters/samplers). For new data types, add new keys in
    # `evaluation/adapters/*` and `evaluation/samplers/*`.
    eval_adapter: str = "image"
    sampler: str = "fm_image"

    # --- Runtime -----------------------------------------------------------
    seed: int = 42
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'

    # --- Optimization -------------------------------------------------------
    batch_size: int = 128
    # Epoch = one full pass over the training set; Step = one batch processed and one parameter update.
    epochs: int = 1
    # Gradient steps per epoch. If None: use full epoch when dataloader can infer batch count (e.g. image); else fallback 100 (toy/infinite sampling).
    steps_per_epoch: Optional[int] = None
    lr: float = 1e-3
    # Optional global grad-norm clip (None disables). Useful for DiT / large CE weights.
    grad_clip_norm: Optional[float] = None
    weight_decay: float = 0.0

    # --- Data (passed to dataset constructors as needed) ----------------------
    data_std: float = 0.2

    hidden_dim: int = 64

    # --- Model input dim (flat models like mlp; conv image models use dataset.num_channels) ---
    data_dim: int = 2

    # --- Image DataLoader ----------------------------------------------------
    image_num_workers: int = 0
    image_pin_memory: bool = True
    image_drop_last: bool = True

    # --- Image UNet (``model: unet``) -----------------------------------------
    unet_depth: int = 2
    unet_num_res_blocks: int = 2

    # --- DiT（``model: dit``） ----
    dit_patch_size: int = 2
    dit_embed_dim: int = 256
    dit_depth: int = 4
    dit_num_heads: int = 4

    # --- MNIST（``dataset: mnist`` + ``dataloader: image``）---
    mnist_root: str = "data/mnist"
    mnist_train: bool = True
    mnist_download: bool = True

    # --- CIFAR-10（``dataset: cifar10`` + ``dataloader: image``） -------------------
    cifar10_root: str = "data/cifar10"
    cifar10_train: bool = True
    cifar10_download: bool = True

    # --- Conditional (via `conditioner`) -----------------------------------
    # Where raw conditioning signal comes from in `batch` (e.g. "label").
    cond_source: str = "label"
    # For label-based conditioning.
    num_classes: int = 10
    # Dimension of continuous conditioning vector `cond`.
    cond_dim: int = 128
    # Training-time classifier-free conditioning drop probability.
    # drop_ratio=0 → always conditional; drop_ratio=1 → always unconditional (use null embedding).
    drop_ratio: float = 0.0

    # --- Sampling / inference guidance -------------------------------------
    # Classifier-Free Guidance scale for sampling:
    # v = (1 - guidance_scale) * v_uncond + guidance_scale * v_cond
    # guidance_scale=1 → use conditional only; >1 strengthens condition.
    guidance_scale: float = 1.0

    # --- Logging / checkpoints ------------------------------------------------
    # log_every: log training metrics every this many **steps** (gradient updates).
    log_every: int = 10
    # val_every: run validation (plots, best ckpt) every this many **epochs**; 1 = end of every epoch.
    val_every: int = 1
    # val_batches: batches per validation pass; 0 = full validation set (inferred from dataloader).
    val_batches: int = 0
    # val_every_steps: if set, also validate every this many **steps** (fine-grained; can combine with val_every).
    val_every_steps: Optional[int] = None
    # save_every: save periodic checkpoint every this many **epochs**.
    save_every: int = 1
    # save_every_steps: if set, also save every this many **steps** (can combine with save_every).
    save_every_steps: Optional[int] = None
    # When validation metric hits a new best, also write ``checkpoints/checkpoint_best.pth`` (overwrite).
    save_best: bool = True

    # --- Visualization / sampling ---------------------------------------------
    sample_batch_size: int = 128
    sample_steps: int = 10
    # UI only: show a tqdm progress bar during training if available.
    progress_bar: bool = True

    output_dir: str = 'outputs/exp_mnist_demo'

    # --- FID evaluation (``evaluate.py``) ---------------------------------
    # Number of real / fake images used (same count each); Inception features need N ≫ dim when possible.
    fid_num_samples: int = 10000
    # Smaller default for in-training monitoring (FID is expensive).
    fid_num_samples_train: int = 2000
    fid_batch_size: int = 50
    # Which MNIST split supplies **real** images: ``"train"`` or ``"test"``.
    fid_real_split: str = "test"

    # Which metric to minimize for "best checkpoint" selection during training.
    best_metric_key: str = "val_loss"
    # How to compare `best_metric_key`: "min" (lower is better), "max" (higher is better),
    # or "auto" (heuristic based on metric name).
    best_metric_mode: str = "min"

    # Early stopping (epoch-level): stop if ``best_metric_key`` does not improve for this many epochs.
    # None disables early stopping.
    early_stop_patience: Optional[int] = None
    early_stop_min_delta: float = 0.0


def apply_dict_to_config(cfg: Config, raw_cfg: dict) -> None:
    """
    Update ``cfg`` in place from a plain dict (e.g. parsed YAML).

    Raises:
        ValueError: if ``raw_cfg`` contains keys that are not :class:`Config` fields.
    """
    valid_keys = {f.name for f in fields(Config)}
    for k, v in raw_cfg.items():
        if k not in valid_keys:
            raise ValueError(f"Invalid config key: {k}. Valid keys are: {valid_keys}")
        setattr(cfg, k, v)


def load_config(yaml_path: Optional[str] = 'configs/config.yaml', overrides: Optional[dict] = None) -> Config:
    """
    Build :class:`Config`: defaults, then YAML, then CLI overrides.

    Args:
        yaml_path: Path to YAML file; ``None`` skips reading a file.
        overrides: Final merge dict (usually from ``args_to_overrides``);
            entries with value ``None`` are not applied.

    Returns:
        Fully merged :class:`Config`. If ``device`` is ``\"auto\"`` in YAML/overrides,
        it is resolved to ``cuda`` or ``cpu``.
    """
    cfg = Config()
    if yaml_path is not None:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            raw_cfg = yaml.safe_load(f) or {}
        raw_cfg = _migrate_legacy_schedule_keys(raw_cfg)

        apply_dict_to_config(cfg, raw_cfg)

    if overrides is not None:
        clean_overrides = {k: v for k, v in overrides.items() if v is not None}
        clean_overrides = _migrate_legacy_schedule_keys(clean_overrides)
        apply_dict_to_config(cfg, clean_overrides)

    if cfg.device == 'auto':
        cfg.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # If config explicitly asks for CUDA but this torch build lacks CUDA, fall back to CPU.
    # This avoids a hard crash later at `model.to(device)`.
    if isinstance(cfg.device, str) and cfg.device.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn(
            f"Config requested device={cfg.device!r}, but torch.cuda.is_available() is False "
            "(PyTorch likely compiled without CUDA). Falling back to 'cpu'.",
            RuntimeWarning,
        )
        cfg.device = "cpu"

    return cfg
