"""Atomic resume checkpoint helpers for PyTorch-backed experiments."""

from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path
from typing import Any

import torch


CHECKPOINT_VERSION = 1


def random_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_random_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.random.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_payload(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    dataloader_generator: torch.Generator,
    epoch: int,
    best_epoch: int,
    best_score: float,
    epochs_without_improvement: int,
    metrics: dict[str, float],
    config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_key": config["model_key"],
        "task": config["task"],
        "class_names": config["data"]["class_names"],
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "epochs_without_improvement": epochs_without_improvement,
        "metrics": metrics,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "scaler_state": scaler.state_dict() if scaler else None,
        "random_state": random_state(),
        "dataloader_rng_state": dataloader_generator.get_state(),
        "config": config,
    }


def load_resume_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    dataloader_generator: torch.Generator,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[int, int, float, int]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    expected = (
        config["model_key"],
        config["task"],
        config["data"]["class_names"],
    )
    actual = (
        checkpoint.get("model_key"),
        checkpoint.get("task"),
        checkpoint.get("class_names"),
    )
    if actual != expected:
        raise ValueError(
            f"Checkpoint does not match this run: expected={expected}, actual={actual}"
        )
    if checkpoint.get("config") != config:
        raise ValueError(
            "Checkpoint training configuration differs from the current run; "
            "start a new run directory instead of resuming"
        )
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler is not None and checkpoint.get("scheduler_state") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    if scaler is not None and checkpoint.get("scaler_state") is not None:
        scaler.load_state_dict(checkpoint["scaler_state"])
    restore_random_state(checkpoint["random_state"])
    if checkpoint.get("dataloader_rng_state") is not None:
        dataloader_generator.set_state(checkpoint["dataloader_rng_state"].cpu())
    return (
        int(checkpoint["epoch"]) + 1,
        int(checkpoint.get("best_epoch", checkpoint["epoch"])),
        float(checkpoint["best_score"]),
        int(checkpoint.get("epochs_without_improvement", 0)),
    )
