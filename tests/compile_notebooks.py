"""Compile every code cell without importing notebook dependencies."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
failures: list[str] = []
notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
for path in notebooks:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        try:
            compile(
                "".join(cell.get("source", [])),
                f"{path.name}:cell-{index}",
                "exec",
            )
        except SyntaxError as error:
            failures.append(f"{path.name} cell {index}: {error}")

for failure in failures:
    print(failure)
print(f"compiled_notebooks={len(notebooks)} failures={len(failures)}")
raise SystemExit(bool(failures))
