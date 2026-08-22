"""Object-detection model backends."""

from .cnn import CNN
from .model import ObjectDetection
from .transformer import Transformer
from .yolo import YOLO

__all__ = ["CNN", "ObjectDetection", "Transformer", "YOLO"]

