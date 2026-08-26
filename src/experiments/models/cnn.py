"""Faster R-CNN backend for vehicle and license-plate detection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from .model import ObjectDetection


class CNN(ObjectDetection):
    """Faster R-CNN with a ResNet-50 FPN backbone."""

    def __init__(
        self,
        *,
        task: str = "plate_only",
        class_names: Sequence[str] | None = None,
        plate_class_name: str = "license_plate_2line",
        pretrained: bool = True,
        learning_rate: float = 1e-4,
        min_size: int = 800,
        max_size: int = 1333,
    ) -> None:
        names = tuple(class_names or (plate_class_name,))
        super().__init__(
            task=task,
            class_names=names,
            plate_class_name=plate_class_name,
            pretrained=pretrained,
            learning_rate=learning_rate,
        )

        weights = (
            FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        )
        self.detector = fasterrcnn_resnet50_fpn_v2(
            weights=weights,
            weights_backbone=None,
            min_size=min_size,
            max_size=max_size,
        )
        input_features = (
            self.detector.roi_heads.box_predictor.cls_score.in_features
        )
        self.detector.roi_heads.box_predictor = FastRCNNPredictor(
            input_features,
            len(self.class_names) + 1,
        )

    def forward(
        self,
        inputs: list[Tensor],
        targets: list[dict[str, Tensor]] | None = None,
        **kwargs: Any,
    ) -> Any:
        return self.detector(inputs, targets)

    def _prepare_batch(
        self,
        images: Sequence[Tensor],
        targets: Sequence[Mapping[str, Any]],
    ) -> tuple[list[Tensor], list[dict[str, Any]]]:
        prepared_images = [image.to(self.device) for image in images]
        prepared_targets = [
            {
                key: value.to(self.device)
                if isinstance(value, Tensor)
                else value
                for key, value in target.items()
            }
            for target in targets
        ]
        return prepared_images, prepared_targets

    def fit(self, data: DataLoader, **kwargs: Any) -> dict[str, list[float]]:
        """Train on batches of ``(images, targets)`` in TorchVision format."""
        epochs = int(kwargs.get("epochs", 10))
        if epochs < 1:
            raise ValueError("epochs must be at least 1")

        optimizer = kwargs.get("optimizer")
        if optimizer is None:
            optimizer = torch.optim.AdamW(
                (
                    parameter
                    for parameter in self.parameters()
                    if parameter.requires_grad
                ),
                lr=float(kwargs.get("learning_rate", self.config["learning_rate"])),
            )
        scheduler = kwargs.get("scheduler")
        max_grad_norm = kwargs.get("max_grad_norm")

        history: list[float] = []
        for _ in range(epochs):
            self.train()
            total_loss = 0.0
            batch_count = 0

            for images, targets in data:
                images, targets = self._prepare_batch(images, targets)
                loss_dict = self(images, targets)
                loss = sum(loss_dict.values())

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.parameters(), float(max_grad_norm)
                    )
                optimizer.step()

                total_loss += float(loss.detach().item())
                batch_count += 1

            if batch_count == 0:
                raise ValueError("Training DataLoader produced no batches")
            if scheduler is not None:
                scheduler.step()
            history.append(total_loss / batch_count)

        return {"loss": history}

    def predict(
        self,
        inputs: Tensor | Sequence[Tensor],
        **kwargs: Any,
    ) -> list[dict[str, Any] | None]:
        images = [image.to(self.device) for image in self.image_tensors(inputs)]
        plate_confidence = float(kwargs.get("plate_confidence", 0.25))
        vehicle_confidence = float(kwargs.get("vehicle_confidence", 0.25))

        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                outputs = self(images)
        finally:
            self.train(was_training)

        return self.format_predictions(
            [output["boxes"] for output in outputs],
            [output["labels"] for output in outputs],
            [output["scores"] for output in outputs],
            label_offset=1,
            plate_confidence=plate_confidence,
            vehicle_confidence=vehicle_confidence,
        )

    def evaluate(
        self,
        data: DataLoader,
        **kwargs: Any,
    ) -> Mapping[str, float]:
        """Return mean validation loss for a labeled DataLoader."""
        was_training = self.training
        self.train()
        total_loss = 0.0
        batch_count = 0
        try:
            with torch.no_grad():
                for images, targets in data:
                    images, targets = self._prepare_batch(images, targets)
                    losses = self(images, targets)
                    total_loss += float(sum(losses.values()).item())
                    batch_count += 1
        finally:
            self.train(was_training)

        if batch_count == 0:
            raise ValueError("Evaluation DataLoader produced no batches")
        return {"validation_loss": total_loss / batch_count}
