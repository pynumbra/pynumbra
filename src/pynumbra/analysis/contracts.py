# SPDX-License-Identifier: Apache-2.0
"""Capability-negotiated scientific analysis request, result, and plugin contracts."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.artifacts.hashing import sha256_array
from pynumbra.core.findings import Finding
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import JSONValue, SpatialImage
from pynumbra.errors import ContractViolationError
from pynumbra.models.contracts import ModelAdapter, ModelCapability, TargetSpec

__all__ = ["AnalysisPlugin", "AnalysisRequest", "AnalysisResult"]


def _to_json_safe(value: Any) -> Any:
    """Recursively unwrap read-only mappings, arrays (metadata-only), and NumPy scalars."""
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _to_json_safe(value.item())
    if isinstance(value, np.ndarray):
        arr = cast(NDArray[Any], value)
        return {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "sha256": sha256_array(arr),
        }
    if isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        return {str(k): _to_json_safe(v) for k, v in mapping.items()}
    if isinstance(value, list | tuple):
        seq = cast(Sequence[Any], value)
        return [_to_json_safe(v) for v in seq]
    return value


def _empty_json_dict() -> dict[str, JSONValue]:
    return {}


def _empty_any_dict() -> dict[str, Any]:
    return {}


@dataclass(frozen=True)
class AnalysisRequest:
    """Versioned scientific analysis configuration tied to an explicit :class:`TargetSpec`.

    Parameters
    ----------
    method : str
        Namespaced analysis method identifier (e.g., ``"attribution.integrated_gradients"``).
    target : TargetSpec
        Explicit output head, source representation, reduction, and ROI target.
    parameters : Mapping[str, JSONValue], optional
        Method-specific JSON-serializable parameters.
    seed : int, optional
        Deterministic RNG seed for stochastic methods/controls. Defaults to ``0``.
    case_ref : CaseRef | None, optional
        Optional pseudonymous case reference.
    baseline_description : str, optional
        Explicit description of baseline/reference input used (e.g., ``"zeros"``).
    """

    method: str
    target: TargetSpec
    parameters: Mapping[str, JSONValue] = field(default_factory=_empty_json_dict)
    seed: int = 0
    case_ref: CaseRef | None = None
    baseline_description: str = "zeros"

    def __post_init__(self) -> None:
        """Validate method identifier, seed, and freeze parameters."""
        if type(self.method) is not str or not self.method.strip():
            raise ContractViolationError("AnalysisRequest.method must be a non-empty string.")
        if isinstance(self.seed, bool) or type(self.seed) is not int:
            raise ContractViolationError("AnalysisRequest.seed must be an integer.")
        if type(self.baseline_description) is not str or not self.baseline_description.strip():
            raise ContractViolationError(
                "AnalysisRequest.baseline_description must be a non-empty string."
            )
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize analysis request deterministically."""
        return {
            "method": self.method,
            "target": self.target.to_dict(),
            "parameters": _to_json_safe(self.parameters),
            "seed": self.seed,
            "case_ref": self.case_ref.to_dict() if self.case_ref is not None else None,
            "baseline_description": self.baseline_description,
        }


@dataclass(frozen=True, eq=False)
class AnalysisResult:
    """Typed output of an attribution or controlled intervention analysis."""

    request: AnalysisRequest
    metrics: Mapping[str, float]
    spatial_map: NDArray[np.float32] | None = None
    assumptions: tuple[str, ...] = ()
    units: str = ""
    warnings: tuple[Finding, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=_empty_any_dict)

    def __post_init__(self) -> None:
        """Freeze metrics, optional float32 spatial map, and metadata."""
        frozen_metrics: dict[str, float] = {}
        for k, v in self.metrics.items():
            if type(k) is not str or not k.strip():
                raise ContractViolationError("AnalysisResult.metrics keys must be non-empty.")
            frozen_metrics[k] = float(v)
        object.__setattr__(self, "metrics", MappingProxyType(frozen_metrics))

        if self.spatial_map is not None:
            arr = np.array(self.spatial_map, dtype=np.float32, copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, "spatial_map", arr)

        object.__setattr__(self, "assumptions", tuple(self.assumptions))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize numeric results, SHA-256 spatial digest, assumptions, and warnings."""
        return {
            "request": self.request.to_dict(),
            "metrics": _to_json_safe(self.metrics),
            "units": self.units,
            "assumptions": list(self.assumptions),
            "warnings": [w.to_dict() for w in self.warnings],
            "metadata": _to_json_safe(self.metadata),
            "spatial_map_shape": (
                list(self.spatial_map.shape) if self.spatial_map is not None else None
            ),
            "spatial_map_sha256": (
                sha256_array(self.spatial_map) if self.spatial_map is not None else None
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        """Alias for :meth:`to_summary_dict` returning a JSON-safe metadata dictionary."""
        return self.to_summary_dict()


class AnalysisPlugin(Protocol):
    """Protocol implemented by capability-negotiated scientific analysis plugins."""

    @property
    def name(self) -> str:
        """Unique method name for this plugin."""
        ...

    def required_capabilities(self) -> frozenset[ModelCapability]:
        """Capabilities required on the target :class:`ModelAdapter`."""
        ...

    def run(
        self,
        adapter: ModelAdapter,
        image: SpatialImage | NDArray[Any],
        request: AnalysisRequest,
    ) -> AnalysisResult:
        """Execute the analysis after validating declared model capabilities."""
        ...
