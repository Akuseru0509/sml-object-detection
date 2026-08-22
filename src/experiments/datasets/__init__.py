"""Datasets and task-specific staging for detection experiments."""

from .dataset import DetectionDataset, TransformerCollator, collate_cnn
from .staging import prepare_task_dataset

__all__ = [
    "DetectionDataset",
    "TransformerCollator",
    "collate_cnn",
    "prepare_task_dataset",
]

