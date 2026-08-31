"""Static regression tests for the self-contained Kaggle notebooks."""

from __future__ import annotations

import ast
import json
import math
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
ALL_NOTEBOOKS = sorted(NOTEBOOKS.rglob("*.ipynb"))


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
        for path in ALL_NOTEBOOKS:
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
            "SMOKE_TEST_ONLY = False",
            "SMOKE_TEST_BATCH_SIZE = 2",
            "def run_torch_smoke_test",
            "def score_first_correct_matrix",
            "if workers > 0",
            "RUN_ROOT / 'smoke_tests'",
            "Smoke test passed",
            "CREATE_ARTIFACT_ZIP = True",
            "Downloadable ZIP:",
            "Download model artifact:",
            "display(FileLink",
            "Path('/kaggle/working').resolve()",
            "OUTPUT_FOLDER_ZIP = OUTPUT_ROOT.parent",
            "output_checkpoint = OUTPUT_ROOT / 'best.pt'",
            "path.relative_to(OUTPUT_ROOT).as_posix()",
            "compression=zipfile.ZIP_STORED",
            "Kaggle output folder:",
            "ZIP of output folder:",
            "OUTPUT_ROOT must be inside /kaggle/working",
            "dataloader_rng_state",
            "'associations'",
            "'vehicle_box'",
            "def parse_source_yolo",
            "normalized class_id x_center y_center width height",
            "DATA_CONTRACT_VERSION = 2",
            "'data_contract_version': DATA_CONTRACT_VERSION",
        )
        forbidden = (
            "''.join(records)", "cache='ram'", "def parse_source_xyxy",
            "def normalized_xyxy_to_yolo", "normalized class_id x1 y1 x2 y2",
        )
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
                self.assertIn("boxes = source_boxes.clone()", source)
                self.assertIn("'processed_size': torch.tensor([height, width])", source)
            elif "_yolo_" in path.name:
                self.assertIn("'image_size': 640", source)
                self.assertIn("'rect': False", source)
                self.assertIn("run_contract.json", source)
                self.assertIn("def run_yolo_smoke_test", source)
                self.assertIn("def build_yolo_smoke_dataset", source)
                self.assertIn("select_representative_smoke_images", source)
                self.assertIn("data=str(smoke_yaml), trainer=smoke_trainer", source)
                training_source = source.split("def train_yolo_model", 1)[1].split(
                    "def evaluate_yolo_model", 1
                )[0]
                self.assertIn("trainer=MAP50DetectionTrainer", training_source)
                self.assertIn("YOLO_RESUME_CHECKPOINT = None", source)
                self.assertIn("resume=str(resume_checkpoint) if is_resume else False", training_source)
                self.assertIn("save_dir=str(native_dir)", training_source)
                self.assertIn("def check_resume(self, overrides)", source)
                self.assertIn("self.args.epochs = int(requested_epochs)", source)

    def test_notebook_score_first_matcher_handles_overlapping_targets(self) -> None:
        try:
            import numpy as np
            import torch
            from torchvision.ops import box_iou
        except (ImportError, RuntimeError) as error:
            self.skipTest(f"PyTorch/torchvision is unavailable: {error}")
        for path in TRAINING_NOTEBOOKS:
            _, source = notebook_source(path)
            tree = ast.parse(source)
            function = next(
                node for node in tree.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "score_first_correct_matrix"
            )
            namespace = {
                "np": np,
                "torch": torch,
                "pairwise_box_iou": box_iou,
            }
            exec(
                compile(
                    ast.Module(body=[function], type_ignores=[]),
                    f"{path.name}:score_first_correct_matrix",
                    "exec",
                ),
                namespace,
            )
            correct = namespace["score_first_correct_matrix"](
                boxes=torch.tensor([
                    [0.0, 0.0, 10.0, 10.0],
                    [0.0, 0.0, 10.0, 10.0],
                ]),
                scores=torch.tensor([0.9, 0.8]),
                labels=torch.tensor([0, 0]),
                target_boxes=torch.tensor([
                    [0.0, 0.0, 10.0, 10.0],
                    [1.0, 0.0, 11.0, 10.0],
                ]),
                target_labels=torch.tensor([0, 0]),
                thresholds=torch.tensor([0.5]),
            )
            with self.subTest(notebook=path.name):
                self.assertEqual(correct[:, 0].tolist(), [True, True])

    def test_split_is_group_and_class_aware(self) -> None:
        _, source = notebook_source(NOTEBOOKS / "kaggle_split_dataset.ipynb")
        for fragment in (
            "class BKTree",
            "eligible_coverage_classes",
            "required_coverage_classes = set(CLASS_NAMES)",
            "insufficient_class_groups",
            "Required at least 3 independent groups per",
            "total_objects",
            "total_class_images",
            "missing_coverage",
            "at least 3 are required",
            "ratio_deviations",
            "large_deviations",
            "object_cost + image_cost",
            "SKIP_INVALID_LABEL_ROWS = True",
            "skipped_invalid_label_rows",
            "def parse_source_yolo",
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
            "PREPARED_ROOT must be inside /kaggle/working",
            "existing_output_files",
            "is_hidden_notebook_metadata",
            "contains existing output files",
        ):
            self.assertIn(fragment, source)

    def test_eda_notebook_contract(self) -> None:
        _, source = notebook_source(NOTEBOOKS / "kaggle_dataset_eda.ipynb")
        for fragment in (
            "normalized class_id x_center y_center width height",
            "split_summary.csv",
            "class_distribution.csv",
            "bbox_statistics.csv",
            "annotation_issues.csv",
            "images_without_license_plate",
            "class_distribution_by_split.png",
            "bbox_size_distribution.png",
            "dataset_eda_reports.zip",
            "EDA_OUTPUT_ROOT must be inside /kaggle/working",
        ):
            self.assertIn(fragment, source)

    def test_notebooks_have_no_committed_execution_state(self) -> None:
        for path in ALL_NOTEBOOKS:
            notebook, _ = notebook_source(path)
            for index, cell in enumerate(notebook.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                with self.subTest(notebook=path.name, cell=index):
                    self.assertIsNone(cell.get("execution_count"))
                    self.assertFalse(cell.get("outputs", []))

    def test_split_parser_preserves_yolo_geometry(self) -> None:
        _, source = notebook_source(NOTEBOOKS / "kaggle_split_dataset.ipynb")
        tree = ast.parse(source)
        function = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "parse_source_yolo"
        )
        namespace = {
            "math": math,
            "CLASS_NAMES": {0: "motorcycle", 1: "car", 2: "truck", 3: "bus", 4: "van", 5: "license_plate_2line"},
        }
        exec(
            compile(ast.Module(body=[function], type_ignores=[]), "split-parser", "exec"),
            namespace,
        )
        parsed = namespace["parse_source_yolo"](
            "5 0.398438 0.542448 0.131771 0.070312", Path("sample.txt"), 1
        )
        self.assertEqual(parsed, (5, 0.398438, 0.542448, 0.131771, 0.070312))


if __name__ == "__main__":
    unittest.main()
