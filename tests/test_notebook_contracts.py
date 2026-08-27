"""Static regression tests for the self-contained Kaggle notebooks."""

from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
AUXILIARY_NOTEBOOKS = {
    "kaggle_split_dataset.ipynb",
    "kaggle_dataset_eda.ipynb",
}
TRAINING_NOTEBOOKS = [
    path for path in sorted(NOTEBOOKS.glob("kaggle_*.ipynb"))
    if path.name not in AUXILIARY_NOTEBOOKS
]


def notebook_source(path: Path) -> tuple[dict, str]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = "".join(
        "".join(cell.get("source", []))
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    )
    return notebook, source


class NotebookContractTests(unittest.TestCase):
    def test_every_code_cell_compiles(self) -> None:
        paths = [
            NOTEBOOKS / "kaggle_split_dataset.ipynb",
            NOTEBOOKS / "kaggle_dataset_eda.ipynb",
            *TRAINING_NOTEBOOKS,
        ]
        for path in paths:
            notebook, _ = notebook_source(path)
            for index, cell in enumerate(notebook.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                with self.subTest(notebook=path.name, cell=index):
                    compile(
                        "".join(cell.get("source", [])),
                        f"{path.name}:cell-{index}",
                        "exec",
                    )

    def test_training_notebook_contracts(self) -> None:
        required = (
            "'\\n'.join(records)",
            "import shutil",
            "CHECKPOINT_SELECTION_METRIC = 'validation_mAP50'",
            "def inverse_letterbox_boxes",
            "scale_x = resized_width / width",
            "detection_average_precision",
            "map50_95",
            "per_class_ap",
            "latency_ms_per_image",
            "peak_vram_mib",
            "format_task_predictions",
            "test_predictions.json",
            "'transformers': '4.49.0'",
            "'ultralytics': '8.4.115'",
            "'epochs': 50",
            "PRE-FLIGHT PASSED",
            "LOCAL_WHEEL_DIR",
            "'config': config",
            "EVALUATE_TEST_AFTER_TRAINING",
            "EVALUATE_TEST_AFTER_TRAINING = False",
            "RUN_SMOKE_TEST = True",
            "SMOKE_TEST_BATCH_SIZE = 2",
            "def run_torch_smoke_test",
            "RUN_ROOT / 'smoke_tests'",
            "Smoke test passed",
            "CREATE_ARTIFACT_ZIP = True",
            "Downloadable ZIP:",
            "Download model artifact:",
            "display(FileLink",
            "Path('/kaggle/working').resolve()",
            "dataloader_rng_state",
            "'associations'",
            "'vehicle_box'",
        )
        forbidden = ("''.join(records)", "cache='ram'")
        for path in TRAINING_NOTEBOOKS:
            _, source = notebook_source(path)
            for fragment in required:
                with self.subTest(notebook=path.name, required=fragment):
                    self.assertIn(fragment, source)
            for fragment in forbidden:
                with self.subTest(notebook=path.name, forbidden=fragment):
                    self.assertNotIn(fragment, source)

            if "_cnn_" in path.name:
                self.assertIn("'min_size': 800", source)
                self.assertIn("'max_size': 1333", source)
                self.assertIn("dataset_image_size = None", source)
            elif "_transformer_" in path.name:
                self.assertIn("'image_size': 640", source)
            elif "_yolo_" in path.name:
                self.assertIn("'image_size': 640", source)
                self.assertIn("'rect': False", source)
                self.assertIn("run_contract.json", source)
                self.assertIn("def run_yolo_smoke_test", source)
                self.assertIn("fraction=SMOKE_TEST_FRACTION", source)

    def test_split_is_group_and_class_aware(self) -> None:
        _, source = notebook_source(NOTEBOOKS / "kaggle_split_dataset.ipynb")
        for fragment in (
            "class BKTree",
            "eligible_coverage_classes",
            "total_objects",
            "total_class_images",
            "missing_coverage",
            "at least 3 are required",
            "ratio_deviations",
            "large_deviations",
            "object_cost + image_cost",
            "DROP_ZERO_AREA_BOXES = True",
            "dropped_zero_area_boxes",
            "images_without_license_plate",
            "sanitized_records",
            "CREATE_DOWNLOAD_ZIP = True",
            "OUTPUT_ZIP_PATH",
            "zipfile.ZipFile",
            "path.relative_to(PREPARED_ROOT).as_posix()",
            "/kaggle/working/license_plate_split.zip",
            "compression=zipfile.ZIP_STORED",
            "display(FileLink",
            "ZIP files in /kaggle/working",
            "existing_output_files",
            "is_hidden_notebook_metadata",
            "contains existing output files",
        ):
            self.assertIn(fragment, source)

    def test_eda_notebook_contract(self) -> None:
        _, source = notebook_source(NOTEBOOKS / "kaggle_dataset_eda.ipynb")
        for fragment in (
            "normalized class_id x1 y1 x2 y2",
            "split_summary.csv",
            "class_distribution.csv",
            "bbox_statistics.csv",
            "annotation_issues.csv",
            "images_without_license_plate",
            "class_distribution_by_split.png",
            "bbox_size_distribution.png",
            "dataset_eda_reports.zip",
        ):
            self.assertIn(fragment, source)

    def test_notebooks_have_no_committed_execution_state(self) -> None:
        for path in [
            NOTEBOOKS / "kaggle_split_dataset.ipynb",
            NOTEBOOKS / "kaggle_dataset_eda.ipynb",
            *TRAINING_NOTEBOOKS,
        ]:
            notebook, _ = notebook_source(path)
            for index, cell in enumerate(notebook.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                with self.subTest(notebook=path.name, cell=index):
                    self.assertIsNone(cell.get("execution_count"))
                    self.assertFalse(cell.get("outputs", []))


if __name__ == "__main__":
    unittest.main()
