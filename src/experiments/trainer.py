"""Shared training orchestration for PyTorch detection backends."""

from __future__ import annotations

import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.optim import AdamW, SGD, Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .checkpointing import (
    atomic_torch_save,
    checkpoint_payload,
    load_resume_checkpoint,
)
from .config import write_resolved_config
from .datasets import DetectionDataset, TransformerCollator, collate_cnn
from .metrics import detection_metrics, selection_score
from .models.cnn import CNN
from .models.transformer import Transformer


def resolve_device(value: str | int | None) -> torch.device:
    if value in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.allow_tf32 = not deterministic
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = not deterministic
        torch.set_float32_matmul_precision("high")


def _seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)


def _move(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move(item, device) for item in value)
    return value


def _scheduler(optimizer: Optimizer, training: dict[str, Any]) -> LambdaLR | None:
    name = str(training["scheduler"]).lower()
    if name == "none":
        return None
    if name != "cosine":
        raise ValueError("training.scheduler must be cosine or none")
    epochs = int(training["epochs"])
    warmup = int(training["warmup_epochs"])

    def scale(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / warmup
        progress = (epoch - warmup) / max(epochs - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return LambdaLR(optimizer, scale)


def _autocast(device: torch.device, enabled: bool) -> Any:
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.float16)


def _build_scaler(enabled: bool) -> Any:
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


class TorchDetectionTrainer:
    """Train CNN or transformer detectors under one experiment contract."""

    def __init__(
        self,
        model: CNN | Transformer,
        config: dict[str, Any],
        run_dir: Path,
    ) -> None:
        if config["model_key"] not in {"cnn", "transformer"}:
            raise ValueError("TorchDetectionTrainer supports cnn and transformer")
        self.model = model
        self.config = config
        self.run_dir = run_dir
        self.training = config["training"]
        self.class_names = tuple(config["data"]["class_names"])
        self.device = resolve_device(config["runtime"]["device"])
        self.model.to(self.device)
        image_size = int(self.training["image_size"])
        if config["model_key"] == "cnn":
            self.model.detector.roi_heads.score_thresh = float(
                config["evaluation"]["confidence_threshold"]
            )
        else:
            self.model.processor.size = {"height": image_size, "width": image_size}
        parameters = (
            parameter for parameter in model.parameters() if parameter.requires_grad
        )
        optimizer_name = str(self.training["optimizer"]).lower()
        learning_rate = float(self.training["learning_rate"])
        weight_decay = float(self.training["weight_decay"])
        momentum = float(self.training["momentum"])
        if optimizer_name == "adamw":
            self.optimizer = AdamW(
                parameters,
                lr=learning_rate,
                betas=(momentum, 0.999),
                weight_decay=weight_decay,
            )
        elif optimizer_name == "sgd":
            self.optimizer = SGD(
                parameters,
                lr=learning_rate,
                momentum=momentum,
                weight_decay=weight_decay,
            )
        else:
            raise ValueError("training.optimizer must be adamw or sgd")
        self.scheduler = _scheduler(self.optimizer, self.training)
        amp_enabled = bool(self.training["amp"]) and self.device.type == "cuda"
        self.amp_enabled = amp_enabled
        self.scaler = _build_scaler(amp_enabled)

    def _loaders(
        self,
    ) -> tuple[DataLoader[Any], DataLoader[Any], torch.Generator]:
        data_root = Path(self.config["data"]["data"])
        train_dataset = DetectionDataset(
            data_root / "train",
            len(self.class_names),
            float(self.training["horizontal_flip_probability"]),
        )
        val_dataset = DetectionDataset(data_root / "val", len(self.class_names))
        if self.config["model_key"] == "cnn":
            collate = collate_cnn
        else:
            collate = TransformerCollator(self.model.processor)

        generator = torch.Generator().manual_seed(int(self.config["runtime"]["seed"]))
        common = {
            "batch_size": int(self.training["batch_size"]),
            "num_workers": int(self.training["num_workers"]),
            "collate_fn": collate,
            "pin_memory": self.device.type == "cuda",
            "worker_init_fn": _seed_worker,
        }
        if int(self.training["num_workers"]) > 0:
            common["persistent_workers"] = True
            common["prefetch_factor"] = 2
        train_loader = DataLoader(
            train_dataset,
            shuffle=True,
            generator=generator,
            **common,
        )
        val_loader = DataLoader(val_dataset, shuffle=False, **common)
        return train_loader, val_loader, generator

    def _loss(self, batch: Any) -> Tensor:
        if self.config["model_key"] == "cnn":
            images, targets = batch
            images = _move(images, self.device)
            targets = _move(targets, self.device)
            losses = self.model(images, targets)
            return sum(losses.values())
        model_inputs = _move(batch["model_inputs"], self.device)
        output = self.model(model_inputs)
        if output.loss is None:
            raise RuntimeError("RT-DETR training output did not contain loss")
        return output.loss

    def train_epoch(self, loader: DataLoader[Any]) -> float:
        self.model.train()
        total_loss = 0.0
        batches = 0
        max_norm = self.training.get("max_grad_norm")
        for batch in loader:
            self.optimizer.zero_grad(set_to_none=True)
            with _autocast(self.device, self.amp_enabled):
                loss = self._loss(batch)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite training loss: {loss.item()}")
            self.scaler.scale(loss).backward()
            if max_norm is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), float(max_norm)
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += float(loss.detach().item())
            batches += 1
        if batches == 0:
            raise ValueError("Training loader produced no batches")
        return total_loss / batches

    def _cnn_predictions(
        self, batch: Any
    ) -> tuple[list[dict[str, Tensor]], list[dict[str, Tensor]]]:
        images, targets = batch
        outputs = self.model(_move(images, self.device))
        predictions = [
            {
                "boxes": output["boxes"].detach().cpu(),
                "labels": output["labels"].detach().cpu() - 1,
                "scores": output["scores"].detach().cpu(),
            }
            for output in outputs
        ]
        neutral = [
            {
                "boxes": target["boxes"].cpu(),
                "labels": target["labels"].cpu() - 1,
            }
            for target in targets
        ]
        return predictions, neutral

    def _transformer_predictions(
        self, batch: Any
    ) -> tuple[list[dict[str, Tensor]], list[dict[str, Any]]]:
        model_inputs = {
            key: value
            for key, value in batch["model_inputs"].items()
            if key != "labels"
        }
        output = self.model(_move(model_inputs, self.device))
        target_sizes = torch.stack(
            [target["original_size"] for target in batch["targets"]]
        ).to(self.device)
        decoded = self.model.processor.post_process_object_detection(
            output,
            threshold=float(self.config["evaluation"]["confidence_threshold"]),
            target_sizes=target_sizes,
        )
        predictions = [
            {
                "boxes": item["boxes"].detach().cpu(),
                "labels": item["labels"].detach().cpu(),
                "scores": item["scores"].detach().cpu(),
            }
            for item in decoded
        ]
        return predictions, batch["targets"]

    def validate(self, loader: DataLoader[Any]) -> dict[str, float]:
        self.model.eval()
        predictions: list[dict[str, Tensor]] = []
        targets: list[dict[str, Any]] = []
        with torch.inference_mode():
            for batch in loader:
                if self.config["model_key"] == "cnn":
                    batch_predictions, batch_targets = self._cnn_predictions(batch)
                else:
                    batch_predictions, batch_targets = (
                        self._transformer_predictions(batch)
                    )
                predictions.extend(batch_predictions)
                targets.extend(batch_targets)
        metrics = detection_metrics(
            predictions,
            targets,
            self.class_names,
            self.config["evaluation"]["iou_thresholds"],
        )
        metrics["selection_score"] = selection_score(
            metrics, self.config["task"], self.class_names
        )
        return metrics

    def fit(self, *, resume: bool = False) -> dict[str, Any]:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        write_resolved_config(
            self.config, self.run_dir / "config.resolved.yaml"
        )
        train_loader, val_loader, train_generator = self._loaders()
        last_path = self.run_dir / "last.pt"
        best_path = self.run_dir / "best.pt"
        start_epoch = 0
        best_epoch = -1
        best_score = float("-inf")
        epochs_without_improvement = 0
        if resume:
            if not last_path.is_file():
                raise FileNotFoundError(f"Cannot resume; missing {last_path}")
            (
                start_epoch,
                best_epoch,
                best_score,
                epochs_without_improvement,
            ) = load_resume_checkpoint(
                last_path,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                dataloader_generator=train_generator,
                config=self.config,
                device=self.device,
            )

        patience = int(self.training["early_stopping_patience"])
        started = time.perf_counter()
        history_path = self.run_dir / "history.jsonl"
        for epoch in range(start_epoch, int(self.training["epochs"])):
            train_loss = self.train_epoch(train_loader)
            metrics = self.validate(val_loader)
            if self.scheduler is not None:
                self.scheduler.step()
            score = metrics["selection_score"]
            improved = score > best_score
            if improved:
                best_score = score
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            payload = checkpoint_payload(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                dataloader_generator=train_generator,
                epoch=epoch,
                best_epoch=best_epoch,
                best_score=best_score,
                epochs_without_improvement=epochs_without_improvement,
                metrics=metrics,
                config=self.config,
            )
            atomic_torch_save(payload, last_path)
            if improved:
                atomic_torch_save(payload, best_path)
            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "learning_rate": self.optimizer.param_groups[0]["lr"],
                **metrics,
            }
            with history_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, sort_keys=True) + "\n")
            print(json.dumps(record, sort_keys=True), flush=True)
            if patience > 0 and epochs_without_improvement >= patience:
                break

        summary = {
            "model": self.config["model_key"],
            "task": self.config["task"],
            "class_names": list(self.class_names),
            "best_epoch": best_epoch,
            "best_score": best_score,
            "checkpoint": str(best_path.resolve()),
            "elapsed_seconds": time.perf_counter() - started,
            "device": str(self.device),
        }
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary
