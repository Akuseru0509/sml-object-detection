"""Read normalized axis-aligned YOLO labels for PyTorch backends."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


class DetectionDataset(Dataset[tuple[Image.Image, dict[str, Any]]]):
    """Load a standardized ``<split>/images`` and ``labels`` directory."""

    def __init__(
        self,
        split_dir: str | Path,
        num_classes: int,
        horizontal_flip_probability: float = 0.0,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.images_dir = self.split_dir / "images"
        self.labels_dir = self.split_dir / "labels"
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        self.num_classes = num_classes
        if not 0.0 <= horizontal_flip_probability <= 1.0:
            raise ValueError("horizontal_flip_probability must be in [0, 1]")
        self.horizontal_flip_probability = horizontal_flip_probability
        if not self.images_dir.is_dir() or not self.labels_dir.is_dir():
            raise FileNotFoundError(
                f"Expected images/ and labels/ under {self.split_dir}"
            )
        self.images = sorted(
            path
            for path in self.images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.images:
            raise ValueError(f"No images found in {self.images_dir}")
        for image in self.images:
            label = self.labels_dir / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(f"Missing label for {image.name}: {label}")

    def __len__(self) -> int:
        return len(self.images)

    def _target(
        self, path: Path, width: int, height: int, image_id: int
    ) -> dict[str, Any]:
        boxes: list[list[float]] = []
        labels: list[int] = []
        for line_number, raw_line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            fields = raw_line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(f"{path}:{line_number}: expected 5 fields")
            class_id = int(fields[0])
            x_center, y_center, box_width, box_height = map(float, fields[1:])
            values = (x_center, y_center, box_width, box_height)
            if (
                not 0 <= class_id < self.num_classes
                or not all(math.isfinite(value) for value in values)
                or not all(0.0 <= value <= 1.0 for value in values)
                or box_width <= 0
                or box_height <= 0
            ):
                raise ValueError(f"{path}:{line_number}: invalid detection label")
            if (
                x_center - box_width / 2 < -1e-6
                or y_center - box_height / 2 < -1e-6
                or x_center + box_width / 2 > 1.0 + 1e-6
                or y_center + box_height / 2 > 1.0 + 1e-6
            ):
                raise ValueError(
                    f"{path}:{line_number}: box extends outside the image"
                )
            x1 = (x_center - box_width / 2) * width
            y1 = (y_center - box_height / 2) * height
            x2 = (x_center + box_width / 2) * width
            y2 = (y_center + box_height / 2) * height
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"{path}:{line_number}: box has no area")
            boxes.append([x1, y1, x2, y2])
            labels.append(class_id)

        box_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        label_tensor = torch.tensor(labels, dtype=torch.long)
        areas = (
            (box_tensor[:, 2] - box_tensor[:, 0])
            * (box_tensor[:, 3] - box_tensor[:, 1])
        )
        return {
            "boxes": box_tensor,
            "labels": label_tensor,
            "image_id": torch.tensor(image_id, dtype=torch.long),
            "area": areas,
            "iscrowd": torch.zeros(len(boxes), dtype=torch.long),
            "original_size": torch.tensor([height, width], dtype=torch.long),
        }

    def __getitem__(self, index: int) -> tuple[Image.Image, dict[str, Any]]:
        image_path = self.images[index]
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        width, height = image.size
        target = self._target(
            self.labels_dir / f"{image_path.stem}.txt", width, height, index
        )
        if random.random() < self.horizontal_flip_probability:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            boxes = target["boxes"]
            old_x1 = boxes[:, 0].clone()
            old_x2 = boxes[:, 2].clone()
            boxes[:, 0] = width - old_x2
            boxes[:, 2] = width - old_x1
        return image, target


def _pil_to_float_tensor(image: Image.Image) -> Tensor:
    from torchvision.transforms.functional import pil_to_tensor

    return pil_to_tensor(image).to(dtype=torch.float32).div_(255.0)


def collate_cnn(
    samples: list[tuple[Image.Image, dict[str, Any]]],
) -> tuple[list[Tensor], list[dict[str, Tensor]]]:
    """Build TorchVision inputs, reserving class zero for background."""
    images: list[Tensor] = []
    targets: list[dict[str, Tensor]] = []
    for image, target in samples:
        images.append(_pil_to_float_tensor(image))
        targets.append(
            {
                "boxes": target["boxes"],
                "labels": target["labels"] + 1,
                "image_id": target["image_id"],
                "area": target["area"],
                "iscrowd": target["iscrowd"],
                "original_size": target["original_size"],
            }
        )
    return images, targets


class TransformerCollator:
    """Convert neutral targets to COCO records expected by RT-DETR."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def __call__(
        self,
        samples: list[tuple[Image.Image, dict[str, Any]]],
    ) -> dict[str, Any]:
        images: list[Image.Image] = []
        annotations: list[dict[str, Any]] = []
        neutral_targets: list[dict[str, Any]] = []
        for image, target in samples:
            images.append(image)
            objects = []
            for box, label, area, iscrowd in zip(
                target["boxes"],
                target["labels"],
                target["area"],
                target["iscrowd"],
                strict=True,
            ):
                x1, y1, x2, y2 = box.tolist()
                objects.append(
                    {
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "category_id": int(label.item()),
                        "area": float(area.item()),
                        "iscrowd": int(iscrowd.item()),
                    }
                )
            annotations.append(
                {
                    "image_id": int(target["image_id"].item()),
                    "annotations": objects,
                }
            )
            neutral_targets.append(target)
        encoded = self.processor(
            images=images, annotations=annotations, return_tensors="pt"
        )
        return {"model_inputs": dict(encoded), "targets": neutral_targets}
