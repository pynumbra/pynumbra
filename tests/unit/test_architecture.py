# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ast
from pathlib import Path

import pynumbra

_FORBIDDEN_PACKAGES = {
    "torch",
    "monai",
    "sklearn",
    "tensorflow",
    "SimpleITK",
    "nibabel",
    "matplotlib",
    "tkinter",
    "PyQt5",
    "PySide6",
    "fastapi",
    "flask",
    "streamlit",
}


def _top_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    return imported


def test_package_layering_and_dependency_boundaries() -> None:
    src_root = Path(pynumbra.__file__).resolve().parent
    py_files = sorted(src_root.rglob("*.py"))
    assert py_files, "Expected Python modules under pynumbra package."

    for py_file in py_files:
        rel = py_file.relative_to(src_root)
        imports = _top_imports(py_file)
        top_roots = {name.split(".")[0] for name in imports}

        # No module in core/artifacts/imaging/cli may import heavy ML, reference, or UI frameworks.
        forbidden = top_roots & _FORBIDDEN_PACKAGES
        assert not forbidden, f"{rel} imports forbidden package(s): {sorted(forbidden)}"

        if rel.parts[0] == "core":
            bad_internal = {
                m
                for m in imports
                if m.startswith("pynumbra.")
                and not m.startswith(("pynumbra.core", "pynumbra.errors"))
            }
            assert not bad_internal, (
                f"core module {rel} imports disallowed internal module(s): {bad_internal}"
            )
            assert "pydicom" not in top_roots, f"core module {rel} must not depend on pydicom"

        elif rel.parts[0] == "artifacts":
            bad_internal = {
                m
                for m in imports
                if m.startswith("pynumbra.")
                and not m.startswith(("pynumbra.core", "pynumbra.artifacts", "pynumbra.errors"))
            }
            assert not bad_internal, (
                f"artifacts module {rel} imports disallowed internal module(s): {bad_internal}"
            )
            assert "pydicom" not in top_roots, f"artifacts module {rel} must not depend on pydicom"

        elif rel.parts[0] == "imaging":
            bad_internal = {
                m
                for m in imports
                if m.startswith("pynumbra.")
                and not m.startswith(
                    ("pynumbra.core", "pynumbra.artifacts", "pynumbra.imaging", "pynumbra.errors")
                )
            }
            assert not bad_internal, (
                f"imaging module {rel} imports disallowed internal module(s): {bad_internal}"
            )

        elif rel.parts[0] == "models":
            bad_internal = {
                m
                for m in imports
                if m.startswith("pynumbra.")
                and not m.startswith(
                    ("pynumbra.core", "pynumbra.artifacts", "pynumbra.models", "pynumbra.errors")
                )
            }
            assert not bad_internal, (
                f"models module {rel} imports disallowed internal module(s): {bad_internal}"
            )
            assert "pydicom" not in top_roots, f"models module {rel} must not depend on pydicom"

        elif rel.parts[0] == "evaluation":
            bad_internal = {
                m
                for m in imports
                if m.startswith("pynumbra.")
                and not m.startswith(
                    (
                        "pynumbra.core",
                        "pynumbra.artifacts",
                        "pynumbra.models",
                        "pynumbra.evaluation",
                        "pynumbra.errors",
                    )
                )
            }
            assert not bad_internal, (
                f"evaluation module {rel} imports disallowed internal module(s): {bad_internal}"
            )
            assert "pydicom" not in top_roots, f"evaluation module {rel} must not depend on pydicom"

        elif rel.parts[0] == "analysis":
            bad_internal = {
                m
                for m in imports
                if m.startswith("pynumbra.")
                and not m.startswith(
                    (
                        "pynumbra.core",
                        "pynumbra.artifacts",
                        "pynumbra.models",
                        "pynumbra.analysis",
                        "pynumbra.errors",
                    )
                )
            }
            assert not bad_internal, (
                f"analysis module {rel} imports disallowed internal module(s): {bad_internal}"
            )
            assert "pydicom" not in top_roots, f"analysis module {rel} must not depend on pydicom"
        elif rel.parts[0] == "studio":
            bad_internal = {
                m
                for m in imports
                if m.startswith("pynumbra.")
                and not m.startswith(
                    (
                        "pynumbra.core",
                        "pynumbra.artifacts",
                        "pynumbra.models",
                        "pynumbra.evaluation",
                        "pynumbra.analysis",
                        "pynumbra.studio",
                        "pynumbra.errors",
                    )
                )
            }
            assert not bad_internal, (
                f"studio module {rel} imports disallowed internal module(s): {bad_internal}"
            )
            assert "pydicom" not in top_roots, f"studio module {rel} must not depend on pydicom"
        elif rel.parts[0] == "viz":
            bad_internal = {
                m
                for m in imports
                if m.startswith("pynumbra.")
                and not m.startswith(
                    ("pynumbra.core", "pynumbra.evaluation", "pynumbra.viz", "pynumbra.errors")
                )
            }
            assert not bad_internal, (
                f"viz module {rel} imports disallowed internal module(s): {bad_internal}"
            )
            assert "pydicom" not in top_roots, f"viz module {rel} must not depend on pydicom"
