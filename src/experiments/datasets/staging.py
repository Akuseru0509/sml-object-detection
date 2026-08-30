"""Validate YOLO splits and build task-specific detection datasets."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any


IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
STAGING_SCHEMA_VERSION = 2


def _split_paths(data_root: Path, split: str) -> tuple[Path, Path] | None:
    layouts = (
        (data_root / "images" / split, data_root / "labels" / split),
        (data_root / split / "images", data_root / split / "labels"),
    )
    for images, labels in layouts:
        if images.is_dir() and labels.is_dir():
            return images, labels
    return None


def _files_by_stem(directory: Path, extensions: set[str]) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        if path.stem in files:
            raise ValueError(f"Duplicate sample stem {path.stem!r} in {directory}")
        files[path.stem] = path
    return files


def _source_inventory(
    data_root: Path,
) -> dict[str, tuple[Path, Path, dict[str, Path]]]:
    inventory: dict[str, tuple[Path, Path, dict[str, Path]]] = {}
    for split in ("train", "val", "test"):
        paths = _split_paths(data_root, split)
        if paths is None:
            if split == "test":
                continue
            raise FileNotFoundError(
                f"Missing {split} images/labels under {data_root}"
            )
        images_dir, labels_dir = paths
        images = _files_by_stem(images_dir, set(IMAGE_EXTENSIONS))
        labels = _files_by_stem(labels_dir, {".txt"})
        missing_images = sorted(set(labels) - set(images))
        missing_labels = sorted(set(images) - set(labels))
        if missing_images or missing_labels:
            raise ValueError(
                f"{split} image/label stems differ: "
                f"missing_images={missing_images[:10]}, "
                f"missing_labels={missing_labels[:10]}"
            )
        if not images:
            raise ValueError(f"No samples found in {images_dir}")
        inventory[split] = (images_dir, labels_dir, images)
    return inventory


def _axis_aligned_record(
    line: str,
    path: Path,
    line_number: int,
    class_remap: dict[int, int] | None,
) -> str | None:
    fields = line.split()
    if len(fields) != 5:
        raise ValueError(
            f"{path}:{line_number}: expected class_id x_center y_center width height"
        )
    try:
        source_class = int(fields[0])
        x_center, y_center, width, height = (
            float(value) for value in fields[1:]
        )
    except ValueError as error:
        raise ValueError(f"{path}:{line_number}: non-numeric label") from error
    values = (x_center, y_center, width, height)
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{path}:{line_number}: coordinates must be finite")
    if not all(0.0 <= value <= 1.0 for value in values):
        raise ValueError(f"{path}:{line_number}: coordinates must be normalized")
    if width <= 0 or height <= 0:
        raise ValueError(f"{path}:{line_number}: box has no area")
    x_min, y_min = x_center - width / 2, y_center - height / 2
    x_max, y_max = x_center + width / 2, y_center + height / 2
    tolerance = 1e-6
    if (
        x_min < -tolerance
        or y_min < -tolerance
        or x_max > 1.0 + tolerance
        or y_max > 1.0 + tolerance
    ):
        raise ValueError(f"{path}:{line_number}: box extends outside the image")
    if class_remap is None:
        target_class = source_class
    elif source_class in class_remap:
        target_class = class_remap[source_class]
    else:
        return None
    return (
        f"{target_class} {x_center:.8f} {y_center:.8f} "
        f"{width:.8f} {height:.8f}"
    )


def _convert_label(
    source: Path,
    destination: Path,
    class_remap: dict[int, int] | None,
) -> None:
    records = []
    for line_number, line in enumerate(
        source.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        record = _axis_aligned_record(
            line.strip(), source, line_number, class_remap
        )
        if record is not None:
            records.append(record)
    destination.write_text(
        "\n".join(records) + ("\n" if records else ""), encoding="utf-8"
    )


def _link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
        return
    except OSError:
        pass
    try:
        destination.symlink_to(source.resolve())
        return
    except OSError:
        shutil.copy2(source, destination)


def _fingerprint(
    data_root: Path,
    inventory: dict[str, tuple[Path, Path, dict[str, Path]]],
    config: dict[str, Any],
) -> str:
    records: list[tuple[str, str, int, int]] = []
    for split, (_, labels_dir, images) in inventory.items():
        for stem, image in images.items():
            label = labels_dir / f"{stem}.txt"
            records.append(
                (split, image.name, image.stat().st_size, label.stat().st_size)
            )
    payload = {
        "staging_schema_version": STAGING_SCHEMA_VERSION,
        "source_label_format": "yolo_normalized_xywh",
        "source": str(data_root.resolve()),
        "task": config["task"],
        "class_names": config["data"]["class_names"],
        "class_remap": config["data"].get("class_remap"),
        "files": records,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def prepare_task_dataset(config: dict[str, Any]) -> Path:
    """Validate and remap YOLO labels into a reusable task split."""
    if not config["data"].get("available", True):
        raise ValueError(config["data"]["unavailable_reason"])
    data_root = Path(config["data"]["data"])
    inventory = _source_inventory(data_root)
    fingerprint = _fingerprint(data_root, inventory, config)
    output_root = (
        Path(config["runtime"]["output_dir"])
        / "prepared_data"
        / config["task"]
        / fingerprint
    )
    metadata_path = output_root / "metadata.json"
    if metadata_path.is_file():
        return output_root
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Incomplete prepared dataset exists: {output_root}")

    class_remap = config["data"].get("class_remap")
    split_counts: dict[str, int] = {}
    for split, (_, labels_dir, images) in inventory.items():
        output_images = output_root / split / "images"
        output_labels = output_root / split / "labels"
        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)
        for stem, image in images.items():
            _link_or_copy(image, output_images / image.name)
            _convert_label(
                labels_dir / f"{stem}.txt",
                output_labels / f"{stem}.txt",
                class_remap,
            )
        split_counts[split] = len(images)

    import yaml

    dataset_document: dict[str, Any] = {
        "path": output_root.resolve().as_posix(),
        "train": "train/images",
        "val": "val/images",
        "names": {
            index: name
            for index, name in enumerate(config["data"]["class_names"])
        },
    }
    if "test" in inventory:
        dataset_document["test"] = "test/images"
    (output_root / "dataset.yaml").write_text(
        yaml.safe_dump(dataset_document, sort_keys=False), encoding="utf-8"
    )
    metadata_path.write_text(
        json.dumps(
            {
                "source": str(data_root.resolve()),
                "task": config["task"],
                "class_names": config["data"]["class_names"],
                "class_remap": class_remap,
                "split_counts": split_counts,
                "fingerprint": fingerprint,
                "staging_schema_version": STAGING_SCHEMA_VERSION,
                "source_label_format": "normalized class_id x_center y_center width height",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return output_root
