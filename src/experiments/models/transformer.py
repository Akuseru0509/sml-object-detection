"""RT-DETRv2 backend for vehicle and license-plate detection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from .model import ObjectDetection


class Transformer(ObjectDetection):
    """RT-DETRv2 with a configurable Hugging Face checkpoint."""

    def __init__(
        self,
        *,
        task: str = "plate_only",
        class_names: Sequence[str] | None = None,
        plate_class_name: str = "license_plate_2line",
        model_name: str = "PekingU/rtdetr_v2_r50vd",
        pretrained: bool = True,
        learning_rate: float = 1e-5,
    ) -> None:
        names = tuple(class_names or (plate_class_name,))
        super().__init__(
            task=task,
            class_names=names,
            plate_class_name=plate_class_name,
            model_name=model_name,
            pretrained=pretrained,
            learning_rate=learning_rate,
        )

        try:
            from transformers import (
                AutoConfig,
                AutoImageProcessor,
                AutoModelForObjectDetection,
            )
        except ImportError as error:
            raise ImportError(
                "Transformer requires a current 'transformers' installation "
                "and its image-processing dependencies"
            ) from error

        id2label = dict(enumerate(self.class_names))
        label2id = {name: index for index, name in id2label.items()}
        self.processor = AutoImageProcessor.from_pretrained(model_name)

        if pretrained:
            self.detector = AutoModelForObjectDetection.from_pretrained(
                model_name,
                num_labels=len(self.class_names),
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
            )
        else:
            detector_config = AutoConfig.from_pretrained(
                model_name,
                num_labels=len(self.class_names),
                id2label=id2label,
                label2id=label2id,
            )
            self.detector = AutoModelForObjectDetection.from_config(
                detector_config
            )

    def forward(self, inputs: Tensor | Mapping[str, Any], **kwargs: Any) -> Any:
        if isinstance(inputs, Mapping):
            arguments = dict(inputs)
            arguments.update(kwargs)
            return self.detector(**arguments)
        return self.detector(pixel_values=inputs, **kwargs)

    def fit(self, data: DataLoader, **kwargs: Any) -> dict[str, list[float]]:
        """Train on batches produced by the model's image processor."""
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

            for batch in data:
                batch = self.move_to_device(batch, self.device)
                output = self(batch)
                if output.loss is None:
                    raise ValueError("Training batches must include labels")

                optimizer.zero_grad(set_to_none=True)
                output.loss.backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.parameters(), float(max_grad_norm)
                    )
                optimizer.step()

                total_loss += float(output.loss.detach().item())
                batch_count += 1

            if batch_count == 0:
                raise ValueError("Training DataLoader produced no batches")
            if scheduler is not None:
                scheduler.step()
            history.append(total_loss / batch_count)

        return {"loss": history}

    @staticmethod
    def _images(inputs: Any) -> list[Any]:
        if isinstance(inputs, Tensor):
            if inputs.ndim == 3:
                return [inputs]
            if inputs.ndim == 4:
                return list(inputs)
            raise ValueError("Image tensor must have shape [C,H,W] or [N,C,H,W]")
        return list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]

    @staticmethod
    def _image_size(image: Any) -> tuple[int, int]:
        if isinstance(image, Tensor):
            return int(image.shape[-2]), int(image.shape[-1])
        if hasattr(image, "size") and isinstance(image.size, tuple):
            width, height = image.size
            return int(height), int(width)
        if hasattr(image, "shape"):
            return int(image.shape[0]), int(image.shape[1])
        raise TypeError("Unsupported image type")

    def predict(self, inputs: Any, **kwargs: Any) -> list[dict[str, Any] | None]:
        images = self._images(inputs)
        plate_confidence = float(kwargs.get("plate_confidence", 0.25))
        vehicle_confidence = float(kwargs.get("vehicle_confidence", 0.25))
        target_sizes = torch.tensor(
            [self._image_size(image) for image in images],
            device=self.device,
        )
        encoded = self.processor(images=images, return_tensors="pt")
        encoded = self.move_to_device(encoded, self.device)

        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                outputs = self(encoded)
        finally:
            self.train(was_training)

        detections = self.processor.post_process_object_detection(
            outputs,
            threshold=0.0,
            target_sizes=target_sizes,
        )
        return self.format_predictions(
            [result["boxes"] for result in detections],
            [result["labels"] for result in detections],
            [result["scores"] for result in detections],
            label_offset=0,
            plate_confidence=plate_confidence,
            vehicle_confidence=vehicle_confidence,
        )

    def evaluate(
        self,
        data: DataLoader,
        **kwargs: Any,
    ) -> Mapping[str, float]:
        """Return mean validation loss for processor-formatted batches."""
        was_training = self.training
        self.eval()
        total_loss = 0.0
        batch_count = 0
        try:
            with torch.no_grad():
                for batch in data:
                    batch = self.move_to_device(batch, self.device)
                    output = self(batch)
                    if output.loss is None:
                        raise ValueError("Evaluation batches must include labels")
                    total_loss += float(output.loss.item())
                    batch_count += 1
        finally:
            self.train(was_training)

        if batch_count == 0:
            raise ValueError("Evaluation DataLoader produced no batches")
        return {"validation_loss": total_loss / batch_count}
