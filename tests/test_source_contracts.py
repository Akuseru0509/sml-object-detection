"""Regression tests for data, metric, and checkpoint contracts."""

from __future__ import annotations

import tempfile
import unittest
import importlib.util
from pathlib import Path

from src.experiments.config import load_config

try:
    import torch
    from torch import nn

    from src.experiments.metrics import _class_ap
    from src.experiments.models.model import ObjectDetection
except ModuleNotFoundError:
    torch = None


ROOT = Path(__file__).resolve().parents[1]
_staging_spec = importlib.util.spec_from_file_location(
    "standalone_staging", ROOT / "src/experiments/datasets/staging.py"
)
assert _staging_spec and _staging_spec.loader
_staging_module = importlib.util.module_from_spec(_staging_spec)
_staging_spec.loader.exec_module(_staging_module)
_axis_aligned_record = _staging_module._axis_aligned_record


if torch is not None:
    class DummyDetector(ObjectDetection):
        def __init__(
            self,
            task: str = "plate_only",
            class_names: list[str] | None = None,
        ) -> None:
            super().__init__(
                task=task,
                class_names=class_names or ["license_plate_2line"],
            )
            self.layer = nn.Linear(2, 2)

        def forward(self, inputs, **kwargs):
            return self.layer(inputs)

        def fit(self, data, **kwargs):
            return None

        def predict(self, inputs, **kwargs):
            return []

        def evaluate(self, data, **kwargs):
            return {}


class SourceContractTests(unittest.TestCase):
    def test_runtime_dependency_contract_is_reproducible(self) -> None:
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        for requirement in (
            "PyYAML==6.0.2",
            "transformers==4.49.0",
            "ultralytics==8.4.115",
        ):
            self.assertIn(requirement, requirements)

    def test_all_model_task_configs_share_the_class_contract(self) -> None:
        for model_key in ("cnn", "transformer", "yolo"):
            config_path = ROOT / "config" / f"{model_key}.yaml"
            for task in ("vehicle_and_plate", "plate_only"):
                with self.subTest(model=model_key, task=task):
                    try:
                        config = load_config(ROOT / "config", model_key, task)
                    except ImportError:
                        text = config_path.read_text(encoding="utf-8")
                        self.assertIn("license_plate_2line", text)
                        self.assertNotIn("available: false", text)
                        self.assertIn("class_remap: {5: 0}", text)
                        continue
                    self.assertTrue(config["data"]["available"])
                    self.assertIn(
                        "license_plate_2line", config["data"]["class_names"]
                    )

    def test_source_yolo_is_preserved_while_class_is_remapped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.txt"
            converted = _axis_aligned_record(
                "5 0.40 0.55 0.10 0.05", path, 1, {5: 0}
            )
        self.assertEqual(converted, "0 0.40000000 0.55000000 0.10000000 0.05000000")

    def test_plate_only_staging_ignores_vehicle_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.txt"
            converted = _axis_aligned_record(
                "1 0.50 0.50 0.40 0.30", path, 1, {5: 0}
            )
        self.assertIsNone(converted)

    def test_yolo_width_and_height_are_not_mistaken_for_corners(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.txt"
            converted = _axis_aligned_record(
                "5 0.672055 0.460409 0.655890 0.460409", path, 16, {5: 0}
            )
        self.assertEqual(
            converted,
            "0 0.67205500 0.46040900 0.65589000 0.46040900",
        )

    def test_ap_matches_an_available_ground_truth(self) -> None:
        if torch is None:
            self.skipTest("torch is not installed in the local test interpreter")
        targets = [{
            "boxes": torch.tensor([[0, 0, 10, 10], [1, 0, 11, 10]], dtype=torch.float32),
            "labels": torch.tensor([0, 0]),
        }]
        predictions = [{
            "boxes": torch.tensor([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=torch.float32),
            "labels": torch.tensor([0, 0]),
            "scores": torch.tensor([0.9, 0.8]),
        }]
        ap, recall = _class_ap(predictions, targets, class_id=0, threshold=0.5)
        self.assertAlmostEqual(recall, 1.0)
        self.assertGreater(ap, 0.99)

    def test_model_loader_accepts_notebook_model_key(self) -> None:
        if torch is None:
            self.skipTest("torch is not installed in the local test interpreter")
        source = DummyDetector()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            torch.save({"model": source.state_dict()}, checkpoint)
            loaded = DummyDetector().load(checkpoint, map_location="cpu")
        for expected, actual in zip(
            source.state_dict().values(), loaded.state_dict().values(), strict=True
        ):
            self.assertTrue(torch.equal(expected, actual))

    def test_vehicle_task_returns_all_plate_associations(self) -> None:
        if torch is None:
            self.skipTest("torch is not installed in the local test interpreter")
        detector = DummyDetector(
            task="vehicle_and_plate",
            class_names=["car", "truck", "license_plate_2line"],
        )
        result = detector.format_predictions(
            boxes=[torch.tensor([
                [0, 0, 100, 100], [110, 0, 220, 100],
                [20, 60, 50, 80], [140, 60, 180, 82],
            ], dtype=torch.float32)],
            labels=[torch.tensor([0, 1, 2, 2])],
            scores=[torch.tensor([0.90, 0.85, 0.95, 0.80])],
            label_offset=0,
            plate_confidence=0.25,
            vehicle_confidence=0.25,
        )[0]
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(len(result["associations"]), 2)
        self.assertEqual(
            [item["vehicle_type"] for item in result["associations"]],
            ["car", "truck"],
        )


if __name__ == "__main__":
    unittest.main()
