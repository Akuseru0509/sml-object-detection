"""Shared contract for vehicle and license-plate detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, Self

import torch
from torch import Tensor, nn


VEHICLE_AND_PLATE = "vehicle_and_plate"
PLATE_ONLY = "plate_only"
SUPPORTED_TASKS = frozenset({VEHICLE_AND_PLATE, PLATE_ONLY})


class ObjectDetection(nn.Module, ABC):
    """Base class for the project's two object-detection tasks."""

    def __init__(
        self,
        *,
        task: str,
        class_names: Sequence[str],
        plate_class_name: str = "license_plate_2line",
        **config: Any,
    ) -> None:
        super().__init__()
        if task not in SUPPORTED_TASKS:
            choices = ", ".join(sorted(SUPPORTED_TASKS))
            raise ValueError(f"task must be one of: {choices}")

        names = tuple(str(name) for name in class_names)
        if not names:
            raise ValueError("class_names must not be empty")
        if len(set(names)) != len(names):
            raise ValueError("class_names must not contain duplicates")
        if plate_class_name not in names:
            raise ValueError(
                f"class_names must contain the plate class {plate_class_name!r}"
            )
        if task == VEHICLE_AND_PLATE and len(names) == 1:
            raise ValueError(
                "vehicle_and_plate requires at least one vehicle class"
            )
        if "__background__" in names:
            raise ValueError("Do not include __background__ in class_names")

        self.task = task
        self.class_names = names
        self.plate_class_name = plate_class_name
        self.config: dict[str, Any] = {
            "task": task,
            "class_names": list(names),
            "plate_class_name": plate_class_name,
            **config,
        }

    @property
    def device(self) -> torch.device:
        """Return the device containing this model's parameters or buffers."""
        item = next(iter(self.parameters()), None)
        if item is None:
            item = next(iter(self.buffers()), None)
        return item.device if item is not None else torch.device("cpu")

    @staticmethod
    def move_to_device(value: Any, device: torch.device) -> Any:
        """Move nested tensors to a device while preserving the structure."""
        if isinstance(value, Tensor):
            return value.to(device)
        if isinstance(value, Mapping):
            return {
                key: ObjectDetection.move_to_device(item, device)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [ObjectDetection.move_to_device(item, device) for item in value]
        if isinstance(value, tuple):
            return tuple(
                ObjectDetection.move_to_device(item, device) for item in value
            )
        return value

    @staticmethod
    def image_tensors(inputs: Tensor | Sequence[Tensor]) -> list[Tensor]:
        """Normalize one image or a batch into a list of CHW tensors."""
        if isinstance(inputs, Tensor):
            if inputs.ndim == 3:
                return [inputs]
            if inputs.ndim == 4:
                return list(inputs)
            raise ValueError("Image tensor must have shape [C,H,W] or [N,C,H,W]")
        images = list(inputs)
        if not all(isinstance(image, Tensor) and image.ndim == 3 for image in images):
            raise ValueError("Every image must be a CHW tensor")
        return images

    @abstractmethod
    def forward(self, inputs: Any, **kwargs: Any) -> Any:
        """Run the backend-specific forward pass."""
        raise NotImplementedError

    @abstractmethod
    def fit(self, data: Any, **kwargs: Any) -> Any:
        """Fine-tune the detector."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, inputs: Any, **kwargs: Any) -> list[dict[str, Any] | None]:
        """Return one normalized result per input image."""
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, data: Any, **kwargs: Any) -> Mapping[str, float]:
        """Evaluate the detector and return numeric metrics."""
        raise NotImplementedError

    def format_predictions(
        self,
        boxes: Sequence[Tensor],
        labels: Sequence[Tensor],
        scores: Sequence[Tensor],
        *,
        label_offset: int,
        plate_confidence: float,
        vehicle_confidence: float,
    ) -> list[dict[str, Any] | None]:
        """Convert backend detections into the common two-task schema."""
        for threshold_name, threshold in (
            ("plate_confidence", plate_confidence),
            ("vehicle_confidence", vehicle_confidence),
        ):
            if not 0.0 <= threshold <= 1.0:
                raise ValueError(f"{threshold_name} must be between 0 and 1")

        plate_class_index = self.class_names.index(self.plate_class_name)
        predictions: list[dict[str, Any] | None] = []

        for image_boxes, image_labels, image_scores in zip(
            boxes, labels, scores, strict=True
        ):
            class_indices = image_labels.to(dtype=torch.long) - label_offset
            valid = (class_indices >= 0) & (class_indices < len(self.class_names))
            plate_mask = (
                valid
                & (class_indices == plate_class_index)
                & (image_scores >= plate_confidence)
            )
            plate_candidates = torch.where(plate_mask)[0]
            if plate_candidates.numel() == 0:
                predictions.append(None)
                continue

            plate_candidates = plate_candidates[
                image_scores[plate_candidates].argsort(descending=True)
            ]
            vehicle_mask = (
                valid
                & (class_indices != plate_class_index)
                & (image_scores >= vehicle_confidence)
            )
            vehicle_candidates = torch.where(vehicle_mask)[0]
            associations: list[dict[str, Any]] = []

            for plate_choice in plate_candidates:
                plate_box = image_boxes[plate_choice]
                association: dict[str, Any] = {
                    "license_plate_box": plate_box.detach().cpu().tolist(),
                    "license_plate_confidence": float(
                        image_scores[plate_choice].detach().cpu().item()
                    ),
                }

                if self.task == VEHICLE_AND_PLATE:
                    vehicle_choice: Tensor | None = None
                    if vehicle_candidates.numel() > 0:
                        center_x = (plate_box[0] + plate_box[2]) / 2
                        center_y = (plate_box[1] + plate_box[3]) / 2
                        candidate_boxes = image_boxes[vehicle_candidates]
                        enclosing = (
                            (candidate_boxes[:, 0] <= center_x)
                            & (candidate_boxes[:, 1] <= center_y)
                            & (candidate_boxes[:, 2] >= center_x)
                            & (candidate_boxes[:, 3] >= center_y)
                        )
                        enclosing_candidates = vehicle_candidates[enclosing]
                        if enclosing_candidates.numel() > 0:
                            enclosing_boxes = image_boxes[enclosing_candidates]
                            areas = (
                                (enclosing_boxes[:, 2] - enclosing_boxes[:, 0])
                                * (enclosing_boxes[:, 3] - enclosing_boxes[:, 1])
                            )
                            vehicle_choice = enclosing_candidates[areas.argmin()]

                    if vehicle_choice is None:
                        association.update(
                            vehicle_type=None,
                            vehicle_confidence=None,
                            vehicle_box=None,
                        )
                    else:
                        vehicle_index = int(class_indices[vehicle_choice].item())
                        association.update(
                            vehicle_type=self.class_names[vehicle_index],
                            vehicle_confidence=float(
                                image_scores[vehicle_choice]
                                .detach()
                                .cpu()
                                .item()
                            ),
                            vehicle_box=image_boxes[vehicle_choice]
                            .detach()
                            .cpu()
                            .tolist(),
                        )
                associations.append(association)

            prediction = dict(associations[0])
            if self.task == VEHICLE_AND_PLATE:
                prediction["associations"] = associations
            else:
                prediction["license_plates"] = associations
            predictions.append(prediction)

        return predictions

    def save(self, path: str | PathLike[str]) -> None:
        """Save model parameters and construction configuration."""
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": self.state_dict(), "config": self.config},
            checkpoint_path,
        )

    def load(
        self,
        path: str | PathLike[str],
        map_location: str | torch.device | None = None,
        *,
        strict: bool = True,
    ) -> Self:
        """Load parameters saved by :meth:`save` into this instance."""
        checkpoint = torch.load(
            path,
            map_location=map_location or self.device,
            weights_only=True,
        )
        state_dict = checkpoint
        for key in ("state_dict", "model_state", "model"):
            if isinstance(checkpoint, Mapping) and key in checkpoint:
                state_dict = checkpoint[key]
                break
        self.load_state_dict(state_dict, strict=strict)
        return self
