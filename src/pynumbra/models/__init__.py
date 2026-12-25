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
from pynumbra.models.graph import ExecutedGraph, GraphEdge, GraphNode, trace_executed_graph
from pynumbra.models.monai import (
    MonaiBundleAdapter,
    MonaiModelAdapter,
    MonaiSlidingWindowAdapter,
    load_monai_bundle_adapter,
)
from pynumbra.models.nnunet import NNUNetV2Adapter
from pynumbra.models.pytorch import PyTorchModelAdapter, load_torch_state_dict
from pynumbra.models.sklearn import ScikitLearnModelAdapter

__all__ = [
    "ActivationSummary",
    "CallableModelAdapter",
    "ExecutedGraph",
    "GradientResult",
    "GraphEdge",
    "GraphNode",
    "InspectionResult",
    "ModelAdapter",
    "ModelCapability",
    "ModelSpec",
    "ModelTask",
    "MonaiBundleAdapter",
    "MonaiModelAdapter",
    "MonaiSlidingWindowAdapter",
    "NNUNetV2Adapter",
    "PredictionBundle",
    "PyTorchModelAdapter",
    "ScikitLearnModelAdapter",
    "TargetSpec",
    "load_monai_bundle_adapter",
    "load_torch_state_dict",
    "trace_executed_graph",
]
