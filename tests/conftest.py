# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib
import os
from pathlib import Path

import pytest

import pynumbra

# Keep in sync with [dependency-groups].reference in pyproject.toml.
# Import names used by tests/reference/ (scikit-learn is imported as sklearn.linear_model).
_REFERENCE_REQUIREMENTS: tuple[tuple[str, str], ...] = (
    ("SimpleITK", "SimpleITK"),
    ("lifelines", "lifelines"),
    ("nibabel", "nibabel"),
    ("scikit-learn", "sklearn.linear_model"),
)


def pytest_report_header(config: pytest.Config) -> str:
    _ = config
    return f"pynumbra: {Path(pynumbra.__file__).resolve()}"


def pytest_configure(config: pytest.Config) -> None:
    _ = config
    if os.environ.get("PYNUMBRA_REQUIRE_REFERENCE") != "1":
        return
    missing: list[str] = []
    for label, module_name in _REFERENCE_REQUIREMENTS:
        try:
            importlib.import_module(module_name)
        except ImportError:
            missing.append(label)
    if missing:
        raise pytest.UsageError(
            "PYNUMBRA_REQUIRE_REFERENCE=1 is set, but required reference libraries are not "
            f"installed: {', '.join(missing)}. Install them with `uv sync --group reference`."
        )
