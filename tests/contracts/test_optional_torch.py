# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib

import pytest

from pynumbra.errors import UnsupportedInputError
from pynumbra.models import ModelTask, PyTorchModelAdapter


def test_pytorch_adapter_raises_clear_error_without_torch_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = importlib.import_module

    def _blocked_import(name: str, package: str | None = None) -> object:
        if name == "torch" or name.startswith("torch."):
            raise ImportError("Simulated missing torch extra")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _blocked_import)
    with pytest.raises(UnsupportedInputError, match=r"pynumbra\[torch\]"):
        PyTorchModelAdapter(object(), name="missing_torch", task=ModelTask.SEGMENTATION)
