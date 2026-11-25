"""
Flow Matching training loop under a velocity-matching objective.

One step: sample target ``x1`` from the dataset, draw transport pair ``(x0, x1)`` via coupling,
sample time ``t``, interpolate to ``xt`` on the path, predict the vector field, backprop the loss.
"""
import logging
import os
import time
import torch

from utils.pred_target import resolve_pred_target
from utils import ensure_dir, save_checkpoint, plot_flow_comparison
from utils import log_train_step, log_eval_epoch, log_metrics_block, log_training_summary
from evaluation.pipeline import compute_metrics as compute_eval_metrics
from solvers.constraints import physics_sample_kwargs
from utils.tensor_shape import flatten_x1_for_model, unflatten_x1_for_images


class FMTrainer:
    """
    Orchestrates training, validation, checkpoints, and qualitative sample comparison plots.

    During training, ``solver`` is used only for visualization: generate fakes from noise vs real ``x1``.
    """

    def __init__(self, cfg, dataset, dataloader, coupling, path, model, loss, optimizer, solver, conditioner,):
        self.cfg = cfg
        self.dataset = dataset
        self.dataloader = dataloader
        self.coupling = coupling
        self.path = path
        self.model = model
        self.loss = loss
        self.optimizer = optimizer
        self.solver = solver
        self.conditioner = conditioner
        self.device = cfg.device

        self.output_dir = cfg.output_dir
        self.ckpt_dir = os.path.join(self.output_dir, "checkpoints")
        self.plot_dir = os.path.join(self.output_dir, "plots")
        self._grad_clip_norm = getattr(cfg, "grad_clip_norm", None)
        self._nan_skip_count = 0

        ensure_dir(self.output_dir)
        ensure_dir(self.ckpt_dir)
        ensure_dir(self.plot_dir)

    def _forward_model(self, batch: dict, path_out: dict) -> dict:
        return self.model(
            xt=path_out["xt"],
            t=path_out["t"],
            cond=batch.get("cond"),
        )

    def sample_train_batch(self):
        """
        One random minibatch, same forward graph as evaluation:

        ``x1 ~ dataset`` → ``(x0, x1) ~ coupling`` → ``t ~ path`` → ``xt`` on the path.
        """
        data_batch = self.dataloader.sample_batch(batch_size=self.cfg.batch_size, device=self.device)

        x1 = flatten_x1_for_model(data_batch["x1"], self.cfg)

        batch = self.coupling.sample(x1)
        # Carry through any extra fields from the dataset (e.g. `label` for conditional models).
        for k, v in data_batch.items():
            if k != "x1":
                batch[k] = v
        t = self.path.sample_time(batch_size=self.cfg.batch_size, device=self.device)
        path_out = self.path.build(x0=batch["x0"], x1=batch["x1"], t=t)
        batch, path_out = self.conditioner(batch, path_out)
        return batch, path_out

    def _optimizer_params(self) -> list[torch.nn.Parameter]:
        return [p for group in self.optimizer.param_groups for p in group["params"] if p.requires_grad]

    def train_step(self):
        """Run one optimizer step on the Flow Matching loss."""
        self.model.train()
        if hasattr(self.conditioner, "train"):
            self.conditioner.train()
        batch, path_out = self.sample_train_batch()
        model_out = self._forward_model(batch, path_out)
        loss_out = self.loss(model_out=model_out, batch=batch, path_out=path_out)
        loss = loss_out["loss_total"]

        if not torch.isfinite(loss):
            self._nan_skip_count += 1
            return {
                "loss": float("nan"),
                "skipped": True,
            }

        self.optimizer.zero_grad()
        loss.backward()
        clip = self._grad_clip_norm
        if clip is not None and float(clip) > 0:
            torch.nn.utils.clip_grad_norm_(self._optimizer_params(), float(clip))
        self.optimizer.step()

        return {
            "loss": loss.item(),
            "skipped": False,
        }

    @torch.no_grad()
    def validate(self, num_batches: int | None = None):
        """Average loss over multiple batches without updating parameters."""
        if num_batches is None:
            num_batches = int(getattr(self.cfg, "val_batches", 0))
            if num_batches <= 0:
                num_batches = self.dataloader.batches_per_epoch(int(self.cfg.batch_size))

        if hasattr(self.dataset, "set_eval"):
            self.dataset.set_eval(True)
        try:
            self.model.eval()
            if hasattr(self.conditioner, "eval"):
                self.conditioner.eval()
            loss_sum = 0.0
            loss_count = 0
            for _ in range(num_batches):
                batch, path_out = self.sample_train_batch()
                model_out = self._forward_model(batch, path_out)
                loss_out = self.loss(model_out=model_out, batch=batch, path_out=path_out)
                v = loss_out["loss_total"]
                try:
                    v = float(v)
                except TypeError:
                    v = float(v.item())
                if v == v:
                    loss_sum += v
                    loss_count += 1

            loss_mean = float("nan") if loss_count == 0 else (loss_sum / loss_count)
            metrics: dict[str, float] = {"loss_mean": loss_mean, "val_loss": loss_mean}

            requested = getattr(self.cfg, "metrics", None) or []
            if requested:
                eval_metrics = compute_eval_metrics(
                    cfg=self.cfg,
                    dataloader=self.dataloader,
                    model=self.model,
                    solver=self.solver,
                    conditioner=self.conditioner,
                    device=self.device,
                    metrics=list(requested),
                )
                metrics.update({k: float(v) for k, v in eval_metrics.items()})

            return metrics
        finally:
            if hasattr(self.dataset, "set_eval"):
                self.dataset.set_eval(False)

    @torch.no_grad()
    def sample_and_plot(self, epoch: int, global_batch: int, batch_in_epoch: int):
        """
        Compare real data vs model-generated samples during validation.

        Integrate from Gaussian noise ``x0`` for ``cfg.sample_steps`` steps with ``self.solver``.
        """
        self.model.eval()
        if hasattr(self.conditioner, "eval"):
            self.conditioner.eval()

        real_batch = self.dataloader.sample_batch(
            batch_size=self.cfg.sample_batch_size, device=self.device
        )
        real_x1 = real_batch["x1"]

        # Plotting only supports 2D scatter ([B,2]) or images ([B,C,H,W]).
        # For embedding-space tasks (e.g. recommendation, [B,D]), skip plotting.
        if not (
            (torch.is_tensor(real_x1) and real_x1.dim() == 2 and real_x1.shape[1] == 2)
            or (torch.is_tensor(real_x1) and real_x1.dim() == 4)
        ):
            return ""
        # Build conditional vector from the same labels as `real_x1`.
        cond = None
        if "label" in real_batch:
            cond_batch, _ = self.conditioner({"label": real_batch["label"]}, {})
            cond = cond_batch.get("cond")
        x0 = torch.randn_like(flatten_x1_for_model(real_x1, self.cfg))
        sample_out = self.solver.sample(
            model=self.model,
            x0=x0,
            steps=self.cfg.sample_steps,
            device=self.device,
            cond=cond,
            pred_target=resolve_pred_target(self.cfg),
            **physics_sample_kwargs(self.cfg),
        )
        fake_x1 = unflatten_x1_for_images(sample_out["x1_hat"], self.cfg)
        save_path = os.path.join(
            self.plot_dir,
            f"samples_e{epoch:04d}_b{batch_in_epoch:04d}.png",
        )
        plot_flow_comparison(
            real_x1,
            fake_x1,
            save_path,
            title=f"epoch {epoch} | batch {batch_in_epoch}",
        )

        return save_path

    def _resolve_steps_per_epoch(self) -> int:
        """How many parameter updates (batches / steps) per epoch."""
        if getattr(self.cfg, "steps_per_epoch", None) is not None:
            return max(1, int(self.cfg.steps_per_epoch))
        dl = self.dataloader
        if hasattr(dl, "batches_per_epoch"):
            n = dl.batches_per_epoch(self.cfg.batch_size)
            if n > 0:
                return n
        return 100

    def save_ckpt(self, batch: int):
        """Write a checkpoint file ``checkpoint_batch_{batch}.pth``."""
        save_path = os.path.join(self.ckpt_dir, f"checkpoint_batch_{batch}.pth")
        save_checkpoint(
            path=save_path,
            batch=batch,
            model=self.model,
            optimizer=self.optimizer,
            config=self.cfg,
            dataset=self.dataset,
            conditioner=self.conditioner,
        )
        return save_path

    def fit(self, *, logger: logging.Logger):
        """Main training loop: periodic logging, validation, plotting, and checkpoints."""
        logger.info("[Training]: start training...")

        total_t0 = time.perf_counter()

        def _resolve_best_mode(key: str) -> str:
            mode = str(getattr(self.cfg, "best_metric_mode", "min")).lower()
            if mode in ("min", "max"):
                return mode
            if mode != "auto":
                return "min"
            k = key.lower()
            # Common "higher is better" metrics
            if any(s in k for s in ("hr", "ndcg", "recall", "precision", "acc", "auc", "map", "mrr")):
                return "max"
            return "min"

        # Track best epoch by validation score.
        best_epoch: int | None = None
        best_metric_key = str(getattr(self.cfg, "best_metric_key", "val_loss"))
        best_mode = _resolve_best_mode(best_metric_key)
        best_score = float("inf") if best_mode == "min" else float("-inf")
        best_metrics: dict | None = None
        best_path: str | None = None

        # Device usage / memory stats (CUDA only).
        is_cuda = (
            isinstance(self.cfg.device, str)
            and self.cfg.device.startswith("cuda")
            and torch.cuda.is_available()
        )
        if is_cuda:
            try:
                torch.cuda.reset_peak_memory_stats(self.cfg.device)
            except Exception:
                pass

        steps_per_epoch = self._resolve_steps_per_epoch()
        global_batch = 0
        last_validation_batch = -1
        last_eval_metrics: dict[str, float] = {}
        early_patience = getattr(self.cfg, "early_stop_patience", None)
        early_min_delta = float(getattr(self.cfg, "early_stop_min_delta", 0.0))
        epochs_without_improvement = 0
        self._early_stopped = False
        self._last_epoch = 0

        use_pbar = bool(getattr(self.cfg, "progress_bar", True))
        tqdm = None
        if use_pbar:
            try:
                from tqdm.auto import tqdm as _tqdm

                tqdm = _tqdm
            except Exception:
                tqdm = None

        def run_validation(epoch_idx: int, gb: int, local_batch: int) -> None:
            nonlocal last_validation_batch, best_score, best_epoch, best_metrics, best_path, last_eval_metrics
            if gb == last_validation_batch:
                return
            last_validation_batch = gb

            t1 = time.perf_counter()
            val_metrics = self.validate()
            val_sec = time.perf_counter() - t1
            last_eval_metrics = dict(val_metrics)

            valid_score = float(val_metrics.get(best_metric_key, val_metrics.get("loss_mean", float("nan"))))
            log_eval_epoch(
                logger,
                epoch_idx,
                elapsed_sec=val_sec,
                valid_score=valid_score,
                batch_in_epoch=local_batch,
                steps_per_epoch=steps_per_epoch,
            )
            log_metrics_block(
                logger,
                "valid result",
                {**val_metrics, "eval_sec": float(val_sec)},
            )

            if valid_score == valid_score and (
                (best_mode == "min" and valid_score < best_score)
                or (best_mode == "max" and valid_score > best_score)
            ):
                best_score = valid_score
                best_epoch = epoch_idx
                best_metrics = dict(val_metrics)
                if getattr(self.cfg, "save_best", True):
                    # Keep only the best checkpoint and encode epoch in filename.
                    if best_path is not None and os.path.exists(best_path):
                        try:
                            os.remove(best_path)
                        except OSError:
                            pass
                    best_path = os.path.join(self.ckpt_dir, f"checkpoint-best-epoch={epoch_idx}.pth")
                    save_checkpoint(
                        path=best_path,
                        batch=gb,
                        model=self.model,
                        optimizer=self.optimizer,
                        config=self.cfg,
                        dataset=self.dataset,
                        conditioner=self.conditioner,
                    )
                    logger.info("[Training]: best checkpoint saved: %s", best_path)

            plot_path = self.sample_and_plot(epoch_idx, gb, local_batch)
            logger.info("[Training]: plot saved: %s", plot_path)

        for epoch in range(1, self.cfg.epochs + 1):
            self._last_epoch = epoch
            prev_best_score = best_score
            it = range(steps_per_epoch)
            pbar = None
            if tqdm is not None:
                pbar = tqdm(it, total=steps_per_epoch, desc=f"epoch {epoch}/{self.cfg.epochs}", leave=False)
                it = pbar

            for batch_in_epoch in it:
                global_batch += 1
                t0 = time.perf_counter()
                train_metrics = self.train_step()
                train_sec = time.perf_counter() - t0

                if global_batch % self.cfg.log_every == 0:
                    log_train_step(
                        logger,
                        epoch=epoch,
                        batch_in_epoch=batch_in_epoch,
                        steps_per_epoch=steps_per_epoch,
                        elapsed_sec=train_sec,
                        train_loss=float(train_metrics["loss"]),
                    )

                if pbar is not None:
                    postfix: dict[str, float | int] = {
                        "loss": float(train_metrics["loss"]),
                    }
                    if "fid" in last_eval_metrics:
                        postfix["fid"] = float(last_eval_metrics["fid"])
                    if "val_loss" in last_eval_metrics:
                        postfix["vloss"] = float(last_eval_metrics["val_loss"])
                    pbar.set_postfix(postfix)

                ves = getattr(self.cfg, "val_every_steps", None)
                if ves is not None and global_batch % ves == 0:
                    run_validation(epoch, global_batch, batch_in_epoch)

            if epoch % self.cfg.val_every == 0:
                run_validation(epoch, global_batch, steps_per_epoch - 1)
            if pbar is not None:
                pbar.close()

            if early_patience is not None:
                improved = False
                if best_mode == "min":
                    improved = best_score < prev_best_score - early_min_delta
                else:
                    improved = best_score > prev_best_score + early_min_delta
                if improved:
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                if epochs_without_improvement >= int(early_patience):
                    logger.info(
                        "[Training]: early stopping at epoch %d (no improvement in %s for %d epochs)",
                        epoch,
                        best_metric_key,
                        int(early_patience),
                    )
                    self._early_stopped = True
                    break

        total_sec = time.perf_counter() - total_t0

        cuda_alloc_mb = None
        cuda_reserv_mb = None
        if is_cuda:
            try:
                cuda_alloc_mb = torch.cuda.max_memory_allocated(self.cfg.device) / (1024 ** 2)
                cuda_reserv_mb = torch.cuda.max_memory_reserved(self.cfg.device) / (1024 ** 2)
            except Exception:
                cuda_alloc_mb = None
                cuda_reserv_mb = None

        best_ckpt_path: str | None = None
        if getattr(self.cfg, "save_best", True) and best_epoch is not None:
            best_ckpt_path = best_path

        early_stopped = bool(getattr(self, "_early_stopped", False))

        if self._nan_skip_count > 0:
            logger.warning(
                "[Training]: skipped %d non-finite train steps (grad update not applied).",
                self._nan_skip_count,
            )

        log_training_summary(
            logger,
            total_time_sec=total_sec,
            device=str(self.cfg.device),
            best_epoch=best_epoch,
            best_metric_key=best_metric_key,
            best_score=float(best_score) if best_epoch is not None else None,
            best_metrics=best_metrics,
            cuda_peak_allocated_mb=cuda_alloc_mb,
            cuda_peak_reserved_mb=cuda_reserv_mb,
            best_checkpoint_path=best_ckpt_path,
        )

        return {
            "best_epoch": best_epoch,
            "best_metric_key": best_metric_key,
            "best_score": float(best_score) if best_epoch is not None else None,
            "best_metrics": best_metrics,
            "epochs_run": int(getattr(self, "_last_epoch", 0)),
            "early_stopped": early_stopped,
            "best_checkpoint_path": best_ckpt_path,
        }
