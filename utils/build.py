"""
Build all trainable/evaluable objects from :class:`config.Config`.
"""
import torch
from conditioners.catalog import ensure_conditioner_loaded
from couplings.catalog import ensure_coupling_loaded
from dataloaders.catalog import ensure_dataloader_loaded
from datasets.catalog import ensure_dataset_loaded
from models.catalog import ensure_model_loaded
from loss.catalog import ensure_loss_loaded
from paths.catalog import ensure_path_loaded
from paths.factory import build_path
from solvers.catalog import ensure_solver_loaded

from utils.registry import (
    DATASET_REGISTRY,
    DATALOADER_REGISTRY,
    COUPLING_REGISTRY,
    PATH_REGISTRY,
    MODEL_REGISTRY,
    LOSS_REGISTRY,
    SOLVER_REGISTRY,
    CONDITIONER_REGISTRY,
)

_IMAGE_MODELS = ("conv_image", "unet", "dit", "mlp")
_IMAGE_DATASETS = ("mnist", "cifar10")


def build_coupling(coupling_cls, cfg):
    """Instantiate coupling; pass ``coupling_alpha`` for ``conditional_gaussian``."""
    if cfg.coupling == "conditional_gaussian":
        return coupling_cls(alpha=float(getattr(cfg, "coupling_alpha", 0.0)))
    return coupling_cls()


def _resolve_cond_dim(cfg, default: int) -> int | None:
    if str(getattr(cfg, "conditioner", "none")) == "none":
        return None
    return int(getattr(cfg, "cond_dim", default))


def _build_image_dataset(dataset_cls, cfg):
    name = cfg.dataset
    if getattr(cfg, "dataloader", None) != "image":
        raise ValueError(
            f"dataset {name!r} requires dataloader 'image' "
            f"(got dataloader={cfg.dataloader!r})."
        )
    if getattr(cfg, "model", None) not in _IMAGE_MODELS:
        raise ValueError(
            f"dataset {name!r} requires model in {_IMAGE_MODELS}; "
            f"got model={cfg.model!r}."
        )

    if name == "mnist":
        return dataset_cls(
            root=str(getattr(cfg, "mnist_root", "data/mnist")),
            train=bool(getattr(cfg, "mnist_train", True)),
            download=bool(getattr(cfg, "mnist_download", True)),
            batch_size=int(cfg.batch_size),
            num_workers=int(getattr(cfg, "image_num_workers", 0)),
            pin_memory=bool(getattr(cfg, "image_pin_memory", True)),
            drop_last=bool(getattr(cfg, "image_drop_last", True)),
        )
    if name == "cifar10":
        return dataset_cls(
            root=str(getattr(cfg, "cifar10_root", "data/cifar10")),
            train=bool(getattr(cfg, "cifar10_train", True)),
            download=bool(getattr(cfg, "cifar10_download", True)),
            batch_size=int(cfg.batch_size),
            num_workers=int(getattr(cfg, "image_num_workers", 0)),
            pin_memory=bool(getattr(cfg, "image_pin_memory", True)),
            drop_last=bool(getattr(cfg, "image_drop_last", True)),
        )
    raise ValueError(f"Unsupported image dataset: {name!r}.")


def _build_image_model(model_cls, cfg, dataset, data_dim: int):
    if not hasattr(dataset, "num_channels"):
        raise ValueError(
            f"model {cfg.model!r} needs a dataset with `num_channels` (mnist/cifar10)."
        )
    in_channels = int(dataset.num_channels)
    cond_dim = _resolve_cond_dim(cfg, 128)

    if cfg.model == "unet":
        return model_cls(
            in_channels=in_channels,
            hidden_dim=cfg.hidden_dim,
            depth=int(getattr(cfg, "unet_depth", 2)),
            num_res_blocks=int(getattr(cfg, "unet_num_res_blocks", 2)),
            cond_dim=cond_dim,
        ).to(cfg.device)

    if cfg.model == "conv_image":
        return model_cls(
            in_channels=in_channels,
            hidden_dim=cfg.hidden_dim,
            cond_dim=cond_dim,
        ).to(cfg.device)

    if cfg.model == "dit":
        return model_cls(
            in_channels=in_channels,
            cond_dim=cond_dim,
        ).to(cfg.device)

    # mlp and other flat models
    model_kwargs: dict = {"data_dim": data_dim, "hidden_dim": cfg.hidden_dim}
    if cond_dim is not None:
        model_kwargs["cond_dim"] = cond_dim
    try:
        return model_cls(**model_kwargs).to(cfg.device)
    except TypeError:
        try:
            return model_cls(data_dim=data_dim, hidden_dim=cfg.hidden_dim, cond_dim=cond_dim).to(cfg.device)
        except TypeError:
            return model_cls(data_dim=data_dim, hidden_dim=cfg.hidden_dim).to(cfg.device)


def build_components(cfg):
    """
    Instantiate in order: dataset → coupling → path → model → loss → optimizer → solver.

    Args:
        cfg: Loaded :class:`config.Config` (fields must be valid registry keys from YAML).

    Returns:
        Dict with keys ``dataset``, ``coupling``, ``path``, ``model``, ``loss``,
        ``optimizer``, ``solver``, ``conditioner``.
    """
    dataset_name = getattr(cfg, "dataset", None)
    if not dataset_name:
        raise ValueError("Config must provide 'dataset'.")
    if dataset_name not in _IMAGE_DATASETS:
        raise ValueError(
            f"Supported datasets: {_IMAGE_DATASETS}. Got dataset={dataset_name!r}."
        )

    ensure_dataset_loaded(dataset_name)
    dataset_cls = DATASET_REGISTRY.get(dataset_name)
    ensure_dataloader_loaded(cfg.dataloader)
    dataloader_cls = DATALOADER_REGISTRY.get(cfg.dataloader)
    ensure_coupling_loaded(cfg.coupling)
    coupling_cls = COUPLING_REGISTRY.get(cfg.coupling)
    ensure_path_loaded(cfg.path)
    path_cls = PATH_REGISTRY.get(cfg.path)
    ensure_model_loaded(str(cfg.model))
    model_cls = MODEL_REGISTRY.get(str(cfg.model))
    ensure_loss_loaded(cfg.loss)
    loss_cls = LOSS_REGISTRY.get(cfg.loss)
    ensure_solver_loaded(cfg.solver)
    solver_cls = SOLVER_REGISTRY.get(cfg.solver)
    ensure_conditioner_loaded(cfg.conditioner)
    conditioner_cls = CONDITIONER_REGISTRY.get(cfg.conditioner)

    data_dim = int(getattr(cfg, "data_dim", 2))
    dataset = _build_image_dataset(dataset_cls, cfg)
    if isinstance(dataset, torch.nn.Module):
        dataset.to(cfg.device)

    dataloader = dataloader_cls(dataset=dataset)
    coupling = build_coupling(coupling_cls, cfg)
    path = build_path(path_cls, cfg)
    model = _build_image_model(model_cls, cfg, dataset, data_dim)

    if cfg.loss in ("contrastive", "incorporating_score"):
        loss = loss_cls(path=path, cfg=cfg)
    else:
        loss = loss_cls(cfg=cfg)

    try:
        conditioner = conditioner_cls(cfg)
    except TypeError:
        conditioner = conditioner_cls()
    if isinstance(conditioner, torch.nn.Module):
        conditioner = conditioner.to(cfg.device)

    opt_name = str(getattr(cfg, "optimizer", "adam")).lower()
    opt_params: list[torch.nn.Parameter] = list(model.parameters())
    if isinstance(dataset, torch.nn.Module):
        opt_params += list(dataset.parameters())
    if isinstance(conditioner, torch.nn.Module):
        opt_params += list(conditioner.parameters())
    wd = float(getattr(cfg, "weight_decay", 0.0))
    if opt_name in ("adam",):
        optimizer = torch.optim.Adam(opt_params, lr=cfg.lr, weight_decay=wd)
    elif opt_name in ("adamw",):
        optimizer = torch.optim.AdamW(opt_params, lr=cfg.lr, weight_decay=wd)
    elif opt_name in ("sgd",):
        optimizer = torch.optim.SGD(opt_params, lr=cfg.lr)
    else:
        raise ValueError(f"Unknown optimizer: {cfg.optimizer}. Supported: adam, adamw, sgd")
    solver = solver_cls()

    return {
        "dataset": dataset,
        "dataloader": dataloader,
        "coupling": coupling,
        "path": path,
        "model": model,
        "loss": loss,
        "optimizer": optimizer,
        "solver": solver,
        "conditioner": conditioner,
    }
