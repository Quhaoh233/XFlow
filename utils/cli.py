"""
Shared argparse helpers for train / evaluate / sample.

Parses CLI arguments to override config file values.

CLI args are passed via :func:`args_to_overrides` to :func:`config.load_config`, overriding YAML.
"""
import argparse
import torch


def add_common_args(parser: argparse.ArgumentParser):
    """
    Attach common experiment arguments to ``parser``.

    Default ``None`` on most optional args means "do not override the config file".
    """
    # NOTE: defaults are None so that CLI does NOT override YAML unless explicitly provided.
    # The only exception is `--config`, which points to the default YAML path.
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config file")

    # --- component switches (string keys in registries) ---------------------
    parser.add_argument("--dataset", type=str, default=None, help="Dataset registry key (Config.dataset)")
    parser.add_argument("--dataloader", type=str, default=None, help="Dataloader registry key (Config.dataloader)")
    parser.add_argument("--coupling", type=str, default=None, help="Coupling registry key (Config.coupling)")
    parser.add_argument(
        "--coupling_alpha",
        type=float,
        default=None,
        help="Signal retention alpha for conditional_gaussian coupling (Config.coupling_alpha)",
    )
    parser.add_argument("--path", type=str, default=None, help="Path registry key (Config.path)")
    parser.add_argument("--model", type=str, default=None, help="Model registry key (Config.model)")
    parser.add_argument("--loss", type=str, default=None, help="Loss registry key (Config.loss)")
    parser.add_argument(
        "--contrastive_lambda",
        type=float,
        default=None,
        help="Contrastive FM weight in loss_pos - lambda*loss_neg (Config.contrastive_lambda; use < 1)",
    )
    parser.add_argument(
        "--contrastive_neg_mode",
        type=str,
        default=None,
        choices=("diff_class", "shuffle"),
        help="Negative sample pairing for loss=contrastive (Config.contrastive_neg_mode)",
    )
    parser.add_argument("--solver", type=str, default=None, help="Solver registry key (Config.solver)")
    parser.add_argument(
        "--sde_sigma",
        type=float,
        default=None,
        help="Diffusion sigma (const) or scale factor c (bridge) for solver=euler_maruyama (Config.sde_sigma)",
    )
    parser.add_argument(
        "--sde_sigma_mode",
        type=str,
        default=None,
        choices=("const", "bridge"),
        help="Diffusion schedule for solver=euler_maruyama: 'const' or 'bridge' (Config.sde_sigma_mode)",
    )
    parser.add_argument(
        "--sde_score_drift",
        type=int,
        default=None,
        choices=(0, 1),
        help="Enable Fokker-Planck score drift +0.5*sigma^2*s_theta for euler_maruyama: 1=yes, 0=no (Config.sde_score_drift)",
    )
    parser.add_argument(
        "--sde_denoise_last_step",
        type=int,
        default=None,
        choices=(0, 1),
        help="Skip adding noise on the final step of euler_maruyama: 1=yes, 0=no (Config.sde_denoise_last_step)",
    )
    parser.add_argument("--conditioner", type=str, default=None, help="Conditioner registry key (Config.conditioner)")
    # --- conditional --------------------------------------------------------
    parser.add_argument("--cond_source", type=str, default=None, help="Raw condition key in batch (Config.cond_source)")
    parser.add_argument("--num_classes", type=int, default=None, help="Number of classes for label conditioning (Config.num_classes)")
    parser.add_argument("--cond_dim", type=int, default=None, help="Condition embedding dimension (Config.cond_dim)")
    parser.add_argument(
        "--drop_ratio",
        type=float,
        default=None,
        dest="drop_ratio",
        help="Training-time condition drop probability: 0=always conditional, 1=always unconditional (Config.drop_ratio)",
    )

    # --- runtime / reproducibility -----------------------------------------
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device string (e.g. cpu, cuda, cuda:0, auto). If omitted, uses YAML.",
    )

    # --- optimization -------------------------------------------------------
    parser.add_argument("--batch_size", type=int, default=None, help="Training batch size")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument(
        "--steps_per_epoch",
        type=int,
        default=None,
        help="Gradient steps per epoch. If omitted, some dataloaders infer it.",
    )
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--optimizer", type=str, default=None, help="Optimizer type (e.g. adam, adamw, sgd)")

    # --- data / model hyperparams ------------------------------------------
    parser.add_argument("--data_std", type=float, default=None, help="Dataset noise std (toy datasets)")
    parser.add_argument("--hidden_dim", type=int, default=None, help="Model hidden dimension")

    # --- logging / checkpoints ---------------------------------------------
    parser.add_argument("--log_every", type=int, default=None, help="Log interval (in gradient steps)")
    parser.add_argument("--val_every", type=int, default=None, help="Validation interval (in epochs)")
    parser.add_argument(
        "--val_every_steps",
        type=int,
        default=None,
        help="Extra validation interval (in gradient steps). Can be used with val_every.",
    )
    parser.add_argument("--save_every", type=int, default=None, help="Checkpoint interval (in epochs)")
    parser.add_argument(
        "--save_every_steps",
        type=int,
        default=None,
        help="Extra checkpoint interval (in gradient steps)",
    )

    # --- sampling / outputs -------------------------------------------------
    parser.add_argument("--sample_batch_size", type=int, default=None, help="Sampling batch size")
    parser.add_argument("--sample_steps", type=int, default=None, help="ODE sampling steps")
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=None,
        help="CFG guidance scale for sampling: 1=conditional only, >1 strengthens condition (Config.guidance_scale)",
    )
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory")
    parser.add_argument("--metrics", type=str, default=None, help="Comma-separated metric names (e.g. loss_mean)")
    parser.add_argument(
        "--best_metric_key",
        type=str,
        default=None,
        help="Metric name to minimize for best checkpoint selection (e.g. val_loss, fid)",
    )
    parser.add_argument(
        "--best_metric_mode",
        type=str,
        default=None,
        choices=("min", "max", "auto"),
        help="Best-metric comparison mode: min/max/auto (Config.best_metric_mode)",
    )
    parser.add_argument(
        "--progress_bar",
        type=int,
        default=None,
        help="Whether to show a tqdm progress bar (1=yes, 0=no). If omitted, uses YAML.",
    )
    parser.add_argument(
        "--metric_image_space",
        type=str,
        default=None,
        help="Pixel range for image metrics: 0_1 or -1_1",
    )
    parser.add_argument(
        "--fid_num_samples_train",
        type=int,
        default=None,
        help="In-training FID sample count (real & fake); overrides Config.fid_num_samples_train",
    )
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=None,
        help="Stop after this many epochs without improving best_metric_key (Config.early_stop_patience)",
    )
    parser.add_argument(
        "--early_stop_min_delta",
        type=float,
        default=None,
        help="Minimum improvement in best_metric_key to reset patience (Config.early_stop_min_delta)",
    )

    return parser


def args_to_overrides(args):
    """
    Map argparse namespace to ``overrides`` for :func:`config.load_config`.

    Keys match :class:`config.Config` fields; missing attributes are treated as ``None``.
    """
    return {
        "dataset": getattr(args, "dataset", None),
        "dataloader": getattr(args, "dataloader", None),
        "coupling": getattr(args, "coupling", None),
        "coupling_alpha": getattr(args, "coupling_alpha", None),
        "path": getattr(args, "path", None),
        "model": getattr(args, "model", None),
        "loss": getattr(args, "loss", None),
        "contrastive_lambda": getattr(args, "contrastive_lambda", None),
        "contrastive_neg_mode": getattr(args, "contrastive_neg_mode", None),
        "solver": getattr(args, "solver", None),
        "sde_sigma": getattr(args, "sde_sigma", None),
        "sde_sigma_mode": getattr(args, "sde_sigma_mode", None),
        "sde_score_drift": (
            None if getattr(args, "sde_score_drift", None) is None else bool(int(getattr(args, "sde_score_drift")))
        ),
        "sde_denoise_last_step": (
            None
            if getattr(args, "sde_denoise_last_step", None) is None
            else bool(int(getattr(args, "sde_denoise_last_step")))
        ),
        "conditioner": getattr(args, "conditioner", None),
        "cond_source": getattr(args, "cond_source", None),
        "num_classes": getattr(args, "num_classes", None),
        "cond_dim": getattr(args, "cond_dim", None),
        "drop_ratio": getattr(args, "drop_ratio", None),
        "seed": getattr(args, "seed", None),
        "device": getattr(args, "device", None),
        "batch_size": getattr(args, "batch_size", None),
        "epochs": getattr(args, "epochs", None),
        "steps_per_epoch": getattr(args, "steps_per_epoch", None),
        "train_steps": getattr(args, "train_steps", None),
        "lr": getattr(args, "lr", None),
        "optimizer": getattr(args, "optimizer", None),
        "data_std": getattr(args, "data_std", None),
        "hidden_dim": getattr(args, "hidden_dim", None),
        "log_every": getattr(args, "log_every", None),
        "val_every": getattr(args, "val_every", None),
        "val_every_steps": getattr(args, "val_every_steps", None),
        "save_every": getattr(args, "save_every", None),
        "save_every_steps": getattr(args, "save_every_steps", None),
        "sample_batch_size": getattr(args, "sample_batch_size", None),
        "sample_steps": getattr(args, "sample_steps", None),
        "guidance_scale": getattr(args, "guidance_scale", None),
        "output_dir": getattr(args, "output_dir", None),
        "metrics": (
            None
            if getattr(args, "metrics", None) is None
            else [s.strip() for s in str(getattr(args, "metrics")).split(",") if s.strip()]
        ),
        "best_metric_key": getattr(args, "best_metric_key", None),
        "best_metric_mode": getattr(args, "best_metric_mode", None),
        "progress_bar": (
            None if getattr(args, "progress_bar", None) is None else bool(int(getattr(args, "progress_bar")))
        ),
        "metric_image_space": getattr(args, "metric_image_space", None),
        "fid_num_samples_train": getattr(args, "fid_num_samples_train", None),
        "early_stop_patience": getattr(args, "early_stop_patience", None),
        "early_stop_min_delta": getattr(args, "early_stop_min_delta", None),
    }
