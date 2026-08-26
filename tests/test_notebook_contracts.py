"""Static regression tests for the self-contained Kaggle notebooks."""

from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
TRAINING_NOTEBOOKS = sorted(NOTEBOOKS.glob("kaggle_*.ipynb"))
TRAINING_NOTEBOOKS = [
    path for path in TRAINING_NOTEBOOKS if path.name != "kaggle_split_dataset.ipynb"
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
        paths = [NOTEBOOKS / "kaggle_split_dataset.ipynb", *TRAINING_NOTEBOOKS]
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
            "'transformers==4.49.0'",
            "'ultralytics==8.4.115'",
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

    def test_split_is_group_and_class_aware(self) -> None:
        _, source = notebook_source(NOTEBOOKS / "kaggle_split_dataset.ipynb")
        for fragment in (
            "class BKTree",
            "eligible_coverage_classes",
            "total_objects",
            "total_class_images",
            "missing_coverage",
            "at least 3 are required",
        ):
            self.assertIn(fragment, source)

    def test_notebooks_have_no_committed_execution_state(self) -> None:
        for path in [NOTEBOOKS / "kaggle_split_dataset.ipynb", *TRAINING_NOTEBOOKS]:
            notebook, _ = notebook_source(path)
            for index, cell in enumerate(notebook.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                with self.subTest(notebook=path.name, cell=index):
                    self.assertIsNone(cell.get("execution_count"))
                    self.assertFalse(cell.get("outputs", []))


if __name__ == "__main__":
    unittest.main()
