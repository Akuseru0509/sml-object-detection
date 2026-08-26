"""Backend-independent object-detection average precision metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor


def box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """Return pairwise IoU for two sets of absolute ``xyxy`` boxes."""
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((len(boxes1), len(boxes2)))
    top_left = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    intersection = (bottom_right - top_left).clamp(min=0).prod(dim=2)
    area1 = (boxes1[:, 2:] - boxes1[:, :2]).clamp(min=0).prod(dim=1)
    area2 = (boxes2[:, 2:] - boxes2[:, :2]).clamp(min=0).prod(dim=1)
    union = area1[:, None] + area2[None, :] - intersection
    return intersection / union.clamp(min=torch.finfo(intersection.dtype).eps)


def _interpolated_ap(recalls: Tensor, precisions: Tensor) -> float:
    levels = torch.linspace(0, 1, 101, device=recalls.device)
    values = []
    for level in levels:
        valid = precisions[recalls >= level]
        values.append(valid.max() if valid.numel() else precisions.new_tensor(0.0))
    return float(torch.stack(values).mean().item())


def _class_ap(
    predictions: Sequence[dict[str, Tensor]],
    targets: Sequence[dict[str, Any]],
    class_id: int,
    threshold: float,
) -> tuple[float, float] | None:
    ground_truth: dict[int, Tensor] = {}
    total_ground_truth = 0
    for image_index, target in enumerate(targets):
        labels = target["labels"].detach().cpu()
        boxes = target["boxes"].detach().cpu()
        selected = boxes[labels == class_id]
        ground_truth[image_index] = selected
        total_ground_truth += len(selected)
    if total_ground_truth == 0:
        return None

    candidates: list[tuple[float, int, Tensor]] = []
    for image_index, prediction in enumerate(predictions):
        labels = prediction["labels"].detach().cpu()
        boxes = prediction["boxes"].detach().cpu()
        scores = prediction["scores"].detach().cpu()
        for box, score in zip(
            boxes[labels == class_id], scores[labels == class_id], strict=True
        ):
            candidates.append((float(score.item()), image_index, box))
    candidates.sort(key=lambda item: item[0], reverse=True)
    if not candidates:
        return 0.0, 0.0

    matched = {
        index: torch.zeros(len(boxes), dtype=torch.bool)
        for index, boxes in ground_truth.items()
    }
    true_positives: list[float] = []
    false_positives: list[float] = []
    for _, image_index, box in candidates:
        gt_boxes = ground_truth[image_index]
        if gt_boxes.numel() == 0:
            true_positives.append(0.0)
            false_positives.append(1.0)
            continue
        available_indices = (~matched[image_index]).nonzero(
            as_tuple=False
        ).flatten()
        if not len(available_indices):
            true_positives.append(0.0)
            false_positives.append(1.0)
            continue
        ious = box_iou(
            box.unsqueeze(0), gt_boxes[available_indices]
        ).squeeze(0)
        best_iou, local_index = ious.max(dim=0)
        best_index = available_indices[local_index]
        is_match = float(best_iou.item()) >= threshold
        true_positives.append(float(is_match))
        false_positives.append(float(not is_match))
        if is_match:
            matched[image_index][best_index] = True

    tp = torch.tensor(true_positives).cumsum(0)
    fp = torch.tensor(false_positives).cumsum(0)
    recalls = tp / total_ground_truth
    precisions = tp / (tp + fp).clamp(min=1)
    return _interpolated_ap(recalls, precisions), float(recalls[-1].item())


def detection_metrics(
    predictions: Sequence[dict[str, Tensor]],
    targets: Sequence[dict[str, Any]],
    class_names: Sequence[str],
    iou_thresholds: Sequence[float],
) -> dict[str, float]:
    """Calculate COCO-style 101-point AP and recall without extra packages."""
    if len(predictions) != len(targets):
        raise ValueError("Predictions and targets must contain the same images")
    if not predictions:
        raise ValueError("Cannot evaluate an empty dataset")

    per_class_thresholds: dict[int, list[float]] = {}
    recall_at_50: dict[int, float] = {}
    for class_id in range(len(class_names)):
        values = []
        for threshold in iou_thresholds:
            result = _class_ap(predictions, targets, class_id, float(threshold))
            if result is None:
                continue
            ap, recall = result
            values.append(ap)
            if abs(float(threshold) - 0.5) < 1e-8:
                recall_at_50[class_id] = recall
        if values:
            per_class_thresholds[class_id] = values

    metrics: dict[str, float] = {}
    class_maps = []
    for class_id, values in per_class_thresholds.items():
        class_map = sum(values) / len(values)
        class_maps.append(class_map)
        name = class_names[class_id]
        metrics[f"ap/{name}"] = class_map
        if class_id in recall_at_50:
            metrics[f"recall_50/{name}"] = recall_at_50[class_id]
    metrics["map"] = sum(class_maps) / len(class_maps) if class_maps else 0.0

    for requested, label in ((0.5, "map_50"), (0.75, "map_75")):
        closest = min(
            range(len(iou_thresholds)),
            key=lambda index: abs(float(iou_thresholds[index]) - requested),
        )
        if abs(float(iou_thresholds[closest]) - requested) < 1e-8:
            values = [
                class_values[closest]
                for class_values in per_class_thresholds.values()
                if closest < len(class_values)
            ]
            metrics[label] = sum(values) / len(values) if values else 0.0
    return metrics


def selection_score(
    metrics: dict[str, float],
    task: str,
    class_names: Sequence[str],
) -> float:
    """Return the task-aware score used to choose a best checkpoint."""
    plate_ap = metrics.get("ap/license_plate_2line", 0.0)
    if task == "plate_only":
        return plate_ap
    vehicle_values = [
        metrics.get(f"ap/{name}", 0.0)
        for name in class_names
        if name != "license_plate_2line"
    ]
    vehicle_map = (
        sum(vehicle_values) / len(vehicle_values) if vehicle_values else 0.0
    )
    return 0.5 * plate_ap + 0.5 * vehicle_map
