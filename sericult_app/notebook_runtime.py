"""Expose the ML definitions from the project's checked-in notebook to Python."""

import json
from pathlib import Path


def _load_runtime():
    notebook = Path(__file__).resolve().parents[1] / "SeriCult.ipynb"
    with notebook.open(encoding="utf-8") as handle:
        cells = json.load(handle)["cells"]
    for index, cell in enumerate(cells, start=1):
        if cell["cell_type"] == "code" and "ml-runtime" in cell["metadata"].get("tags", []):
            source = "".join(cell["source"])
            code = compile(source, f"{notebook} (cell {index})", "exec")
            exec(code, globals())


_load_runtime()
