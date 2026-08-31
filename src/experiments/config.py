"""Validated YAML configuration for baseline training runs."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any


MODEL_KEYS = ("cnn", "transformer", "yolo")
TASK_KEYS = ("vehicle_and_plate", "plate_only")
DATA_CONTRACT_VERSION = 2
SOURCE_LABEL_FORMAT = "normalized class_id x_center y_center width height"
REQUIRED_SECTIONS = ("model", "training", "evaluation", "runtime", "tasks")

SECTION_KEYS = {
    "model": {
        "pretrained",
        "model_name",
        "model_path",
        "model_config",
    },
    "training": {
        "epochs",
        "batch_size",
        "image_size",
        "min_size",
        "max_size",
        "rect",
        "learning_rate",
        "momentum",
        "weight_decay",
        "num_workers",
        "optimizer",
        "scheduler",
        "warmup_epochs",
        "max_grad_norm",
        "amp",
        "early_stopping_patience",
        "horizontal_flip_probability",
        "cache",
    },
    "evaluation": {
        "iou_thresholds",
        "confidence_threshold",
    },
    "runtime": {
        "device",
        "seed",
        "deterministic",
        "output_dir",
    },
}

REQUIRED_KEYS = {
    "model": {"pretrained"},
    "training": {
        "epochs",
        "batch_size",
        "image_size",
        "learning_rate",
        "momentum",
        "weight_decay",
        "num_workers",
        "optimizer",
        "scheduler",
        "warmup_epochs",
        "max_grad_norm",
        "amp",
        "early_stopping_patience",
        "horizontal_flip_probability",
    },
    "evaluation": {"iou_thresholds", "confidence_threshold"},
    "runtime": {"device", "seed", "deterministic", "output_dir"},
}


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a YAML mapping")
    return value


def _reject_unknown(section: str, values: dict[str, Any]) -> None:
    unknown = sorted(set(values) - SECTION_KEYS[section])
    if unknown:
        raise ValueError(f"Unknown {section} configuration keys: {unknown}")
    missing = sorted(REQUIRED_KEYS[section] - set(values))
    if missing:
        raise ValueError(f"Missing {section} configuration keys: {missing}")


def load_config(
    config_dir: str | Path,
    model_key: str,
    task: str,
) -> dict[str, Any]:
    """Load and validate one model/task configuration."""
    if model_key not in MODEL_KEYS:
        raise ValueError(f"Unknown model {model_key!r}; choose from {MODEL_KEYS}")
    if task not in TASK_KEYS:
        raise ValueError(f"Unknown task {task!r}; choose from {TASK_KEYS}")

    try:
        import yaml
    except ImportError as error:
        raise ImportError("Configuration loading requires PyYAML") from error

    path = Path(config_dir) / f"{model_key}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = _require_mapping(loaded, str(path))
    missing = [name for name in REQUIRED_SECTIONS if name not in root]
    if missing:
        raise ValueError(f"{path} is missing sections: {missing}")
    unknown_sections = sorted(set(root) - set(REQUIRED_SECTIONS))
    if unknown_sections:
        raise ValueError(f"Unknown configuration sections: {unknown_sections}")

    resolved: dict[str, Any] = {"model_key": model_key, "task": task}
    for section in REQUIRED_SECTIONS[:-1]:
        values = deepcopy(_require_mapping(root[section], section))
        _reject_unknown(section, values)
        resolved[section] = values

    tasks = _require_mapping(root["tasks"], "tasks")
    unknown_tasks = sorted(set(tasks) - set(TASK_KEYS))
    if unknown_tasks:
        raise ValueError(f"Unknown configured tasks: {unknown_tasks}")
    if task not in tasks:
        raise ValueError(f"Configuration has no settings for task {task!r}")
    task_config = deepcopy(_require_mapping(tasks[task], f"tasks.{task}"))
    task_keys = {
        "data",
        "class_names",
        "available",
        "unavailable_reason",
        "class_remap",
    }
    unknown_task_keys = sorted(set(task_config) - task_keys)
    if unknown_task_keys:
        raise ValueError(f"Unknown task configuration keys: {unknown_task_keys}")
    class_names = task_config.get("class_names")
    if not isinstance(class_names, list) or not class_names:
        raise ValueError("tasks.<task>.class_names must be a non-empty list")
    if not all(isinstance(name, str) and name for name in class_names):
        raise ValueError("Every configured class name must be a non-empty string")
    if len(set(class_names)) != len(class_names):
        raise ValueError("Configured class_names must be unique")
    if "license_plate_2line" not in class_names:
        raise ValueError("Configured class_names must include license_plate_2line")
    if task == "plate_only" and class_names != ["license_plate_2line"]:
        raise ValueError("plate_only must contain only license_plate_2line")
    available = task_config.get("available", True)
    if not isinstance(available, bool):
        raise TypeError("tasks.<task>.available must be true or false")
    task_config["available"] = available
    if not available and not task_config.get("unavailable_reason"):
        raise ValueError("An unavailable task must provide unavailable_reason")
    class_remap = task_config.get("class_remap")
    if class_remap is not None:
        if not isinstance(class_remap, dict):
            raise TypeError("tasks.<task>.class_remap must be a mapping")
        normalized_remap = {
            int(source): int(target) for source, target in class_remap.items()
        }
        if any(
            source < 0 or not 0 <= target < len(class_names)
            for source, target in normalized_remap.items()
        ):
            raise ValueError("class_remap contains an invalid source or target class")
        task_config["class_remap"] = normalized_remap
    resolved["data"] = task_config
    resolved["data"]["data_contract_version"] = DATA_CONTRACT_VERSION
    resolved["data"]["source_label_format"] = SOURCE_LABEL_FORMAT

    model = resolved["model"]
    training = resolved["training"]
    if model_key == "cnn":
        min_size = int(training.get("min_size", 800))
        max_size = int(training.get("max_size", 1333))
        if min_size < 1 or max_size < min_size:
            raise ValueError(
                "CNN resize requires 1 <= training.min_size <= training.max_size"
            )
        training["min_size"] = min_size
        training["max_size"] = max_size
    backend_required = {
        "cnn": set(),
        "transformer": {"model_name"},
        "yolo": {"model_path", "model_config"},
    }[model_key]
    missing_model_keys = sorted(backend_required - set(model))
    if missing_model_keys:
        raise ValueError(f"Missing model configuration keys: {missing_model_keys}")

    training = resolved["training"]
    for positive_key in ("epochs", "batch_size", "num_workers"):
        value = int(training[positive_key])
        if positive_key == "num_workers":
            if value < 0:
                raise ValueError("num_workers cannot be negative")
        elif value < 1:
            raise ValueError(f"{positive_key} must be at least one")
    if float(training["learning_rate"]) <= 0:
        raise ValueError("learning_rate must be positive")
    if not 0.0 <= float(training["momentum"]) < 1.0:
        raise ValueError("momentum must be in [0, 1)")
    if float(training["weight_decay"]) < 0:
        raise ValueError("weight_decay cannot be negative")
    if str(training["optimizer"]).lower() not in {"adamw", "sgd"}:
        raise ValueError("optimizer must be adamw or sgd")
    if str(training["scheduler"]).lower() not in {"cosine", "none"}:
        raise ValueError("scheduler must be cosine or none")
    if int(training["warmup_epochs"]) < 0:
        raise ValueError("warmup_epochs cannot be negative")
    if int(training["early_stopping_patience"]) < 0:
        raise ValueError("early_stopping_patience cannot be negative")
    flip_probability = float(training["horizontal_flip_probability"])
    if not 0.0 <= flip_probability <= 1.0:
        raise ValueError("horizontal_flip_probability must be in [0, 1]")
    if int(training.get("image_size", 0)) < 1:
        raise ValueError("training.image_size must be at least one")

    thresholds = resolved["evaluation"]["iou_thresholds"]
    if not isinstance(thresholds, list) or not thresholds:
        raise ValueError("evaluation.iou_thresholds must be a non-empty list")
    if any(not 0.0 < float(value) <= 1.0 for value in thresholds):
        raise ValueError("Every IoU threshold must be in (0, 1]")
    confidence = float(resolved["evaluation"]["confidence_threshold"])
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence_threshold must be in [0, 1]")
    return resolved


def write_resolved_config(config: dict[str, Any], path: Path) -> None:
    """Archive the exact configuration used by a run."""
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
