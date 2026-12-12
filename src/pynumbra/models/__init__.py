# SPDX-License-Identifier: Apache-2.0
"""Model adapters and framework-independent prediction/introspection contracts."""

from __future__ import annotations

from pynumbra.models.callable import CallableModelAdapter
from pynumbra.models.contracts import (
    ActivationSummary,
    GradientResult,
    InspectionResult,
    ModelAdapter,
    ModelCapability,
    ModelSpec,
    ModelTask,
    PredictionBundle,
    TargetSpec,
)
from pynumbra.models.pytorch import PyTorchModelAdapter

__all__ = [
    "ActivationSummary",
    "CallableModelAdapter",
    "GradientResult",
    "InspectionResult",
    "ModelAdapter",
    "ModelCapability",
    "ModelSpec",
    "ModelTask",
    "PredictionBundle",
    "PyTorchModelAdapter",
    "TargetSpec",
]
