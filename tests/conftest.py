# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
from pathlib import Path

import pytest

import pynumbra


def pytest_report_header(config: pytest.Config) -> str:
    _ = config
    return f"pynumbra: {Path(pynumbra.__file__).resolve()}"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    _ = config
    if os.environ.get("PYNUMBRA_REQUIRE_REFERENCE") == "1":
        try:
            import SimpleITK  # noqa: F401
        except ImportError as exc:
            for item in items:
                if "reference" in item.keywords:
                    raise pytest.UsageError(
                        "PYNUMBRA_REQUIRE_REFERENCE=1 is set, but SimpleITK is not installed."
                    ) from exc
