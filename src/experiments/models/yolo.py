"""Ultralytics YOLO backend for vehicle and license-plate detection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, Self

import torch
from torch import Tensor

from .model import ObjectDetection


class YOLO(ObjectDetection):
    """Adapter for an Ultralytics YOLO26 detection model."""

    def __init__(
        self,
        *,
        task: str = "plate_only",
        class_names: Sequence[str] | None = None,
        plate_class_name: str = "license_plate_2line",
        model_path: str = "yolo26n.pt",
        pretrained: bool = True,
        model_config: str = "yolo26n.yaml",
        device: str | int | None = None,
    ) -> None:
        names = tuple(class_names or (plate_class_name,))
        super().__init__(
            task=task,
            class_names=names,
            plate_class_name=plate_class_name,
            model_path=model_path,
            pretrained=pretrained,
            model_config=model_config,
            device=device,
        )

        try:
            from ultralytics import YOLO as UltralyticsYOLO
        except ImportError as error:
            raise ImportError(
                "YOLO requires a current version of the 'ultralytics' package"
            ) from error

        self._yolo_type = UltralyticsYOLO
        source = model_path if pretrained else model_config
        self.detector = UltralyticsYOLO(source)

    def _device_option(self, options: dict[str, Any]) -> None:
        if self.config.get("device") is not None:
            options.setdefault("device", self.config["device"])

    def forward(self, inputs: Any, **kwargs: Any) -> Any:
        options = dict(kwargs)
        options.setdefault("verbose", False)
        self._device_option(options)
        return self.detector.predict(source=inputs, **options)

    def fit(self, data: str | PathLike[str], **kwargs: Any) -> Any:
        """Train from an Ultralytics detection dataset YAML file."""
        options = dict(kwargs)
        options.setdefault("data", str(data))
        self._device_option(options)
        return self.detector.train(**options)

    def _validate_result_names(self, result: Any) -> None:
        names = getattr(result, "names", None)
        if isinstance(names, Mapping):
            detected_names = tuple(str(names[index]) for index in sorted(names))
        elif isinstance(names, Sequence) and not isinstance(names, str):
            detected_names = tuple(str(name) for name in names)
        else:
            return
        if detected_names != self.class_names:
            raise ValueError(
                "YOLO checkpoint classes do not match class_names: "
                f"checkpoint={detected_names}, configured={self.class_names}"
            )

    def predict(self, inputs: Any, **kwargs: Any) -> list[dict[str, Any] | None]:
        options = dict(kwargs)
        plate_confidence = float(options.pop("plate_confidence", 0.25))
        vehicle_confidence = float(options.pop("vehicle_confidence", 0.25))
        options.setdefault("conf", min(plate_confidence, vehicle_confidence))
        results = self(inputs, **options)

        boxes: list[Tensor] = []
        labels: list[Tensor] = []
        scores: list[Tensor] = []
        for result in results:
            self._validate_result_names(result)
            if result.boxes is None:
                boxes.append(torch.empty((0, 4)))
                labels.append(torch.empty(0, dtype=torch.long))
                scores.append(torch.empty(0))
            else:
                boxes.append(result.boxes.xyxy)
                labels.append(result.boxes.cls.to(dtype=torch.long))
                scores.append(result.boxes.conf)

        return self.format_predictions(
            boxes,
            labels,
            scores,
            label_offset=0,
            plate_confidence=plate_confidence,
            vehicle_confidence=vehicle_confidence,
        )

    def evaluate(
        self,
        data: str | PathLike[str] | None = None,
        **kwargs: Any,
    ) -> Mapping[str, float]:
        options = dict(kwargs)
        if data is not None:
            options.setdefault("data", str(data))
        self._device_option(options)
        metrics = self.detector.val(**options)

        values: dict[str, float] = {}
        for name, value in getattr(metrics, "results_dict", {}).items():
            if isinstance(value, Tensor):
                value = value.detach().cpu().item()
            if isinstance(value, (int, float)):
                values[str(name)] = float(value)
        return values

    def save(self, path: str | PathLike[str]) -> None:
        """Save an Ultralytics-native checkpoint."""
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.detector.save(filename=str(checkpoint_path))

    def load(
        self,
        path: str | PathLike[str],
        map_location: str | torch.device | None = None,
        *,
        strict: bool = True,
    ) -> Self:
        """Replace the current detector with an Ultralytics checkpoint."""
        del strict
        self.detector = self._yolo_type(str(path))
        if map_location is not None:
            self.config["device"] = str(map_location)
        return self
