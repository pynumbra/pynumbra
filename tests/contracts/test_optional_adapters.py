# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib

import pytest

from pynumbra.errors import UnsupportedInputError
from pynumbra.models import ModelTask, MonaiSlidingWindowAdapter, ScikitLearnModelAdapter


def test_sklearn_adapter_raises_clear_error_without_sklearn_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = importlib.import_module

    def _blocked_import(name: str, package: str | None = None) -> object:
        if name == "sklearn" or name.startswith("sklearn."):
            raise ImportError("Simulated missing sklearn extra")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _blocked_import)
    with pytest.raises(UnsupportedInputError, match=r"pynumbra\[sklearn\]"):
        ScikitLearnModelAdapter(object(), name="missing_sklearn", task=ModelTask.CLASSIFICATION)


def test_monai_adapter_raises_clear_error_without_monai_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = importlib.import_module

    def _blocked_import(name: str, package: str | None = None) -> object:
        if name == "monai" or name.startswith("monai."):
            raise ImportError("Simulated missing monai extra")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _blocked_import)
    with pytest.raises(UnsupportedInputError, match=r"pynumbra\[monai\]"):
        MonaiSlidingWindowAdapter(
            object(),
            name="missing_monai",
            roi_size=(16, 16, 16),
        )
