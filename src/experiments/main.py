"""Command-line runner for configured baseline training experiments."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from types import MethodType
from pathlib import Path
from typing import Any

from .config import MODEL_KEYS, TASK_KEYS, load_config, write_resolved_config
from .datasets import prepare_task_dataset
from .models.cnn import CNN
from .models.transformer import Transformer
from .models.yolo import YOLO
from .trainer import TorchDetectionTrainer, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the available object-detection baseline matrix."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train", help="Train one or all baselines")
    train.add_argument("--model", choices=(*MODEL_KEYS, "all"), default="all")
    train.add_argument("--task", choices=(*TASK_KEYS, "all"), default="all")
    train.add_argument("--config-dir", type=Path, default=Path("config"))
    train.add_argument("--resume", action="store_true")
    train.add_argument("--overwrite", action="store_true")
    train.add_argument("--fail-fast", action="store_true")
    train.add_argument(
        "--epochs",
        type=int,
        help="Temporary epoch override, useful for smoke tests.",
    )
    train.add_argument(
        "--device",
        help="Temporary device override, for example cpu, cuda, or cuda:0.",
    )
    train.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configs and print the run matrix without loading models.",
    )
    return parser.parse_args()


def _configured_names(dataset_yaml: Path) -> list[str]:
    try:
        import yaml
    except ImportError as error:
        raise ImportError("Dataset validation requires PyYAML") from error
    document = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or "names" not in document:
        raise ValueError(f"Invalid dataset YAML: {dataset_yaml}")
    names = document["names"]
    if isinstance(names, dict):
        return [str(names[index]) for index in sorted(names, key=int)]
    if isinstance(names, list):
        return [str(name) for name in names]
    raise TypeError(f"Dataset names must be a mapping or list: {dataset_yaml}")


def verify_dataset(config: dict[str, Any]) -> Path:
    data_root = Path(config["data"]["data"])
    dataset_yaml = data_root / "dataset.yaml"
    required = [
        data_root / split / kind
        for split in ("train", "val")
        for kind in ("images", "labels")
    ]
    missing = [str(path) for path in required if not path.is_dir()]
    if not dataset_yaml.is_file():
        missing.append(str(dataset_yaml))
    if missing:
        raise FileNotFoundError(f"Prepared dataset is incomplete: {missing}")
    actual_names = _configured_names(dataset_yaml)
    expected_names = config["data"]["class_names"]
    if actual_names != expected_names:
        raise ValueError(
            "Dataset classes do not match the model config: "
            f"dataset={actual_names}, config={expected_names}"
        )
    return dataset_yaml


def _run_dir(config: dict[str, Any]) -> Path:
    return (
        Path(config["runtime"]["output_dir"])
        / "checkpoints"
        / config["model_key"]
        / config["task"]
    )


def _construct_torch_model(config: dict[str, Any]) -> CNN | Transformer:
    common = {
        "task": config["task"],
        "class_names": config["data"]["class_names"],
        "pretrained": bool(config["model"]["pretrained"]),
        "learning_rate": float(config["training"]["learning_rate"]),
    }
    if config["model_key"] == "cnn":
        return CNN(
            min_size=int(config["training"].get("min_size", 800)),
            max_size=int(config["training"].get("max_size", 1333)),
            **common,
        )
    return Transformer(model_name=config["model"]["model_name"], **common)


def train_torch(config: dict[str, Any], resume: bool) -> dict[str, Any]:
    model = _construct_torch_model(config)
    trainer = TorchDetectionTrainer(model, config, _run_dir(config))
    return trainer.fit(resume=resume)


def train_yolo(
    config: dict[str, Any],
    dataset_yaml: Path,
    *,
    resume: bool,
    overwrite: bool,
) -> dict[str, Any]:
    run_dir = _run_dir(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    resolved_config_path = run_dir / "config.resolved.yaml"
    if resume:
        if not resolved_config_path.is_file():
            raise FileNotFoundError(
                f"Cannot validate resume contract; missing {resolved_config_path}"
            )
        import yaml

        previous_config = yaml.safe_load(
            resolved_config_path.read_text(encoding="utf-8")
        )
        if previous_config != config:
            raise ValueError(
                "YOLO resume configuration or data contract differs from the "
                "current run; start a new run directory"
            )
    write_resolved_config(config, resolved_config_path)
    native_dir = run_dir / "native"
    native_last = native_dir / "weights" / "last.pt"
    model_config = config["model"]
    device_value = config["runtime"]["device"]
    device = None if device_value == "auto" else device_value
    model = YOLO(
        task=config["task"],
        class_names=config["data"]["class_names"],
        pretrained=bool(model_config["pretrained"]),
        model_path=model_config["model_path"],
        model_config=model_config["model_config"],
        device=device,
    )
    if resume:
        if not native_last.is_file():
            raise FileNotFoundError(f"Cannot resume; missing {native_last}")
        model.load(native_last, map_location=device)

    training = config["training"]
    max_grad_norm = float(training["max_grad_norm"])

    def configure_gradient_clipping(trainer: Any) -> None:
        import torch

        def optimizer_step(instance: Any) -> None:
            instance.scaler.unscale_(instance.optimizer)
            torch.nn.utils.clip_grad_norm_(
                instance.model.parameters(), max_norm=max_grad_norm
            )
            instance.scaler.step(instance.optimizer)
            instance.scaler.update()
            instance.optimizer.zero_grad()
            if instance.ema:
                instance.ema.update(instance.model)

        trainer.optimizer_step = MethodType(optimizer_step, trainer)

    model.detector.add_callback("on_train_start", configure_gradient_clipping)
    options: dict[str, Any] = {
        "epochs": int(training["epochs"]),
        "batch": int(training["batch_size"]),
        "imgsz": int(training["image_size"]),
        "rect": bool(training.get("rect", False)),
        "workers": int(training["num_workers"]),
        "lr0": float(training["learning_rate"]),
        "weight_decay": float(training["weight_decay"]),
        "momentum": float(training["momentum"]),
        "optimizer": (
            "AdamW"
            if str(training["optimizer"]).lower() == "adamw"
            else "SGD"
        ),
        "cos_lr": str(training["scheduler"]).lower() == "cosine",
        "warmup_epochs": int(training["warmup_epochs"]),
        "amp": bool(training["amp"]),
        "patience": int(training["early_stopping_patience"]),
        "fliplr": float(training["horizontal_flip_probability"]),
        "cache": training.get("cache", False),
        "seed": int(config["runtime"]["seed"]),
        "deterministic": bool(config["runtime"]["deterministic"]),
        "project": str(run_dir),
        "name": "native",
        "exist_ok": overwrite or resume,
        "resume": resume,
    }
    started = time.perf_counter()
    result = model.fit(dataset_yaml, **options)
    native_best = native_dir / "weights" / "best.pt"
    if not native_best.is_file():
        raise FileNotFoundError(
            f"Ultralytics completed without producing {native_best}"
        )
    canonical_best = run_dir / "best.pt"
    temporary_best = run_dir / ".best.pt.tmp"
    shutil.copy2(native_best, temporary_best)
    temporary_best.replace(canonical_best)
    if native_last.is_file():
        canonical_last = run_dir / "last.pt"
        temporary_last = run_dir / ".last.pt.tmp"
        shutil.copy2(native_last, temporary_last)
        temporary_last.replace(canonical_last)

    result_values = getattr(result, "results_dict", {})
    metrics = {
        str(key): float(value)
        for key, value in result_values.items()
        if isinstance(value, (int, float))
    }
    summary = {
        "model": "yolo",
        "task": config["task"],
        "class_names": config["data"]["class_names"],
        "checkpoint": str(canonical_best.resolve()),
        "native_checkpoint": str(native_best.resolve()),
        "metrics": metrics,
        "elapsed_seconds": time.perf_counter() - started,
        "device": str(device_value),
        "checkpoint_selection": "ultralytics_validation_map",
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def selected(value: str, choices: tuple[str, ...]) -> list[str]:
    return list(choices) if value == "all" else [value]


def run_train(args: argparse.Namespace) -> int:
    models = selected(args.model, MODEL_KEYS)
    tasks = selected(args.task, TASK_KEYS)
    failures: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    for model_key in models:
        for task in tasks:
            try:
                config = load_config(args.config_dir, model_key, task)
                if args.epochs is not None:
                    if args.epochs < 1:
                        raise ValueError("--epochs must be at least one")
                    config["training"]["epochs"] = args.epochs
                if args.device is not None:
                    config["runtime"]["device"] = args.device
                run_dir = _run_dir(config)
                print(
                    f"[{model_key}/{task}] output={run_dir}",
                    flush=True,
                )
                if not config["data"].get("available", True):
                    skip = {
                        "model": model_key,
                        "task": task,
                        "reason": config["data"]["unavailable_reason"],
                    }
                    skipped.append(skip)
                    print(json.dumps({"skipped": skip}), flush=True)
                    continue
                if args.dry_run:
                    continue
                source_data = config["data"]["data"]
                prepared_root = prepare_task_dataset(config)
                config["data"]["source_data"] = source_data
                config["data"]["data"] = str(prepared_root)
                dataset_yaml = verify_dataset(config)
                best_path = run_dir / "best.pt"
                if best_path.exists() and not (args.resume or args.overwrite):
                    raise FileExistsError(
                        f"Best checkpoint already exists: {best_path}. "
                        "Use --resume or --overwrite."
                    )
                if args.overwrite and not args.resume:
                    for filename in (
                        "best.pt",
                        "last.pt",
                        "history.jsonl",
                        "summary.json",
                    ):
                        (run_dir / filename).unlink(missing_ok=True)
                    if model_key == "yolo":
                        for filename in ("best.pt", "last.pt"):
                            (run_dir / "native" / "weights" / filename).unlink(
                                missing_ok=True
                            )
                seed_everything(
                    int(config["runtime"]["seed"]),
                    bool(config["runtime"]["deterministic"]),
                )
                if model_key == "yolo":
                    summary = train_yolo(
                        config,
                        dataset_yaml,
                        resume=args.resume,
                        overwrite=args.overwrite,
                    )
                else:
                    summary = train_torch(config, args.resume)
                print(json.dumps(summary, indent=2), flush=True)
            except Exception as error:
                failure = {
                    "model": model_key,
                    "task": task,
                    "error": f"{type(error).__name__}: {error}",
                }
                failures.append(failure)
                print(json.dumps(failure), flush=True)
                if args.fail_fast:
                    raise
    if failures:
        print(json.dumps({"failed_runs": failures}, indent=2), flush=True)
        return 1
    if skipped:
        print(json.dumps({"skipped_runs": skipped}, indent=2), flush=True)
    return 0


def main() -> None:
    args = parse_args()
    if args.command == "train":
        raise SystemExit(run_train(args))
    raise RuntimeError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    main()
