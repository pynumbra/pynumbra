# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


def _notebook_paths() -> list[Path]:
    repo_root = Path(__file__).resolve().parents[2]
    nb_dir = repo_root / "examples" / "notebooks"
    if not nb_dir.is_dir():
        return []
    return sorted(nb_dir.glob("*.ipynb"))


@pytest.mark.parametrize(
    "nb_path",
    _notebook_paths(),
    ids=lambda p: p.name,
)
def test_vignette_notebook_executes_cleanly(nb_path: Path) -> None:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert code_cells, f"Notebook {nb_path.name} contains no code cells."

    namespace: dict[str, Any] = {}
    for idx, cell in enumerate(code_cells):
        source = "".join(cell.get("source", []))
        compiled = compile(source, f"{nb_path.name}::cell[{idx}]", "exec")
        exec(compiled, namespace)
