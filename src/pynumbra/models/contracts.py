# SPDX-License-Identifier: Apache-2.0
"""Framework-independent model, prediction, target, and introspection contracts."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.artifacts.hashing import sha256_array
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import JSONValue, ProcessingStep, SpatialImage
from pynumbra.errors import CapabilityError, ContractViolationError

__all__ = [
    "ActivationSummary",
    "GradientResult",
    "InspectionResult",
    "ModelAdapter",
    "ModelCapability",
    "ModelSpec",
    "ModelTask",
    "PredictionBundle",
    "TargetSpec",
]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
TargetSource = Literal["logits", "probabilities", "continuous_maps"]
TargetReduction = Literal["mean", "sum", "voxel"]
ROISource = Literal["ground_truth", "prediction", "external", "full_volume"]


class ModelCapability(StrEnum):
    """Explicit capabilities exposed by a :class:`ModelAdapter`."""

    PREDICT = "predict"
    LOGITS = "logits"
    PROBABILITIES = "probabilities"
    ACTIVATIONS = "activations"
    GRADIENTS = "gradients"
    INTERVENE = "intervene"
    UNCERTAINTY = "uncertainty"


class ModelTask(StrEnum):
    """Scientific task family associated with a model output."""

    SEGMENTATION = "segmentation"
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    DOSE_PREDICTION = "dose_prediction"
    SURVIVAL = "survival"


def _freeze_array(array: Any) -> NDArray[Any]:
    arr = np.asarray(array)
    view = arr.view()
    view.flags.writeable = False
    return view


def _require_nonempty_unique_strings(name: str, values: Sequence[str]) -> tuple[str, ...]:
    items = tuple(values)
    if not items:
        raise ContractViolationError(f"{name} must contain at least one entry.")
    for item in items:
        if type(item) is not str or not item.strip():
            raise ContractViolationError(f"All entries in {name} must be non-empty strings.")
    if len(set(items)) != len(items):
        raise ContractViolationError(f"{name} must not contain duplicate entries: {items!r}.")
    return items


def _empty_json_dict() -> dict[str, JSONValue]:
    return {}


def _empty_array_dict() -> dict[str, NDArray[Any]]:
    return {}


def _empty_mask_dict() -> dict[str, NDArray[np.bool_]]:
    return {}


def _empty_axes_dict() -> dict[str, tuple[str, ...]]:
    return {}


def _parse_task(value: Any) -> ModelTask:
    if isinstance(value, ModelTask):
        return value
    try:
        return ModelTask(value)
    except ValueError as exc:
        raise ContractViolationError(f"Unsupported ModelTask: {value!r}.") from exc


def _parse_capability(value: Any) -> ModelCapability:
    if isinstance(value, ModelCapability):
        return value
    try:
        return ModelCapability(value)
    except ValueError as exc:
        raise ContractViolationError(f"Unsupported ModelCapability: {value!r}.") from exc


def _normalize_json_value(value: Any) -> JSONValue:
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        return {str(k): _normalize_json_value(v) for k, v in mapping.items()}
    if isinstance(value, list | tuple):
        seq = cast(Sequence[Any], value)
        return [_normalize_json_value(v) for v in seq]
    raise ContractViolationError(
        f"ModelSpec.metadata value of type {type(value).__name__} is not JSON-serializable."
    )


def _to_json_safe(value: Any) -> Any:
    """Recursively unwrap read-only mappings, NumPy scalars, and non-finite floats."""
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _to_json_safe(value.item())
    if isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        return {str(k): _to_json_safe(v) for k, v in mapping.items()}
    if isinstance(value, list | tuple):
        seq = cast(Sequence[Any], value)
        return [_to_json_safe(v) for v in seq]
    return value


@dataclass(frozen=True)
class ModelSpec:
    """Declarative specification and capability manifest for a wrapped model.

    Parameters
    ----------
    name : str
        Human-readable pseudonymous model identifier.
    adapter : str
        Adapter identifier (e.g., ``"callable"``, ``"pytorch"``).
    framework : str
        Underlying runtime name (e.g., ``"python"``, ``"pytorch"``).
    task : ModelTask | str
        Primary task semantics associated with model outputs.
    input_axes : tuple[str, ...]
        Expected input axis names (e.g., ``("batch", "channel", "slice", "row", "column")``).
    output_names : tuple[str, ...]
        Ordered names of exposed model outputs.
    capabilities : frozenset[ModelCapability] | Sequence[ModelCapability]
        Explicitly supported capabilities (must include ``ModelCapability.PREDICT``).
    class_names : tuple[str, ...], optional
        Optional semantic class labels corresponding to output channels.
    checkpoint_sha256 : str | None, optional
        Optional lowercase 64-character SHA-256 hex digest of checkpoint weights.
    metadata : Mapping[str, JSONValue], optional
        Additional JSON-serializable non-sensitive metadata.
    """

    name: str
    adapter: str
    framework: str
    task: ModelTask
    input_axes: tuple[str, ...]
    output_names: tuple[str, ...]
    capabilities: frozenset[ModelCapability]
    class_names: tuple[str, ...] = ()
    checkpoint_sha256: str | None = None
    metadata: Mapping[str, JSONValue] = field(default_factory=_empty_json_dict)

    def __post_init__(self) -> None:
        """Validate model specification fields, capabilities, and metadata."""
        for attr_name, val in (
            ("name", self.name),
            ("adapter", self.adapter),
            ("framework", self.framework),
        ):
            if type(val) is not str or not val.strip():
                raise ContractViolationError(f"ModelSpec.{attr_name} must be a non-empty string.")

        task = _parse_task(self.task)
        object.__setattr__(self, "task", task)

        axes = _require_nonempty_unique_strings("ModelSpec.input_axes", self.input_axes)
        outputs = _require_nonempty_unique_strings("ModelSpec.output_names", self.output_names)
        object.__setattr__(self, "input_axes", axes)
        object.__setattr__(self, "output_names", outputs)

        caps = frozenset(_parse_capability(c) for c in self.capabilities)
        if ModelCapability.PREDICT not in caps:
            raise ContractViolationError(
                "ModelSpec.capabilities must include ModelCapability.PREDICT."
            )
        object.__setattr__(self, "capabilities", caps)

        class_names = tuple(self.class_names)
        for cls_name in class_names:
            if type(cls_name) is not str or not cls_name.strip():
                raise ContractViolationError("ModelSpec.class_names entries must be non-empty.")
        object.__setattr__(self, "class_names", class_names)

        if self.checkpoint_sha256 is not None and (
            type(self.checkpoint_sha256) is not str or not _SHA256_RE.match(self.checkpoint_sha256)
        ):
            raise ContractViolationError(
                "ModelSpec.checkpoint_sha256 must be a lowercase 64-char SHA-256 hex digest."
            )

        normalized_meta = {str(k): _normalize_json_value(v) for k, v in self.metadata.items()}
        object.__setattr__(self, "metadata", MappingProxyType(normalized_meta))

    def supports(self, capability: ModelCapability | str) -> bool:
        """Return ``True`` if the model declares the given capability."""
        cap = _parse_capability(capability)
        return cap in self.capabilities

    def require(self, capability: ModelCapability | str) -> None:
        """Require a capability or raise :class:`~pynumbra.errors.CapabilityError`."""
        cap = _parse_capability(capability)
        if cap not in self.capabilities:
            raise CapabilityError(cap.value, self.adapter)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the specification deterministically to a JSON-safe dictionary."""
        return {
            "name": self.name,
            "adapter": self.adapter,
            "framework": self.framework,
            "task": self.task.value,
            "input_axes": list(self.input_axes),
            "output_names": list(self.output_names),
            "class_names": list(self.class_names),
            "capabilities": sorted(c.value for c in self.capabilities),
            "checkpoint_sha256": self.checkpoint_sha256,
            "metadata": _to_json_safe(self.metadata),
        }


def _freeze_output_map(
    name: str,
    mapping: Mapping[str, NDArray[Any]],
    *,
    require_probability_bounds: bool = False,
    require_bool_mask: bool = False,
) -> Mapping[str, NDArray[Any]]:
    frozen: dict[str, NDArray[Any]] = {}
    for key, raw_arr in mapping.items():
        if type(key) is not str or not key.strip():
            raise ContractViolationError(f"{name} keys must be non-empty strings.")
        view = _freeze_array(raw_arr)
        if require_bool_mask and view.dtype != np.dtype(np.bool_):
            raise ContractViolationError(
                f"PredictionBundle.masks[{key!r}] must have bool dtype, got {view.dtype}."
            )
        if require_probability_bounds:
            if not np.issubdtype(view.dtype, np.number):
                raise ContractViolationError(
                    f"PredictionBundle.probabilities[{key!r}] must be numeric, got {view.dtype}."
                )
            arr64 = np.asarray(view, dtype=np.float64)
            if not np.all(np.isfinite(arr64)):
                raise ContractViolationError(
                    f"PredictionBundle.probabilities[{key!r}] contains non-finite values."
                )
            if arr64.size > 0 and (
                float(np.min(arr64)) < -1e-6 or float(np.max(arr64)) > 1.0 + 1e-6
            ):
                raise ContractViolationError(
                    f"PredictionBundle.probabilities[{key!r}] values must lie in [0, 1]; "
                    f"got [{float(np.min(arr64)):.6g}, {float(np.max(arr64)):.6g}]. "
                    "Do not store unbounded logits in 'probabilities'."
                )
        frozen[key] = view
    return MappingProxyType(frozen)


def _summarize_array_map(mapping: Mapping[str, NDArray[Any]]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for key in sorted(mapping):
        arr = mapping[key]
        entry: dict[str, Any] = {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "sha256": sha256_array(arr),
        }
        if arr.dtype == np.dtype(np.bool_):
            entry["true_count"] = int(np.count_nonzero(arr))
        elif np.issubdtype(arr.dtype, np.number) and arr.size > 0:
            vals = np.asarray(arr, dtype=np.float64)
            entry["min"] = float(np.min(vals))
            entry["max"] = float(np.max(vals))
            entry["mean"] = float(np.mean(vals))
        summary[key] = entry
    return summary


@dataclass(frozen=True, eq=False)
class PredictionBundle:
    """Typed model outputs preserving logits vs. probabilities distinction and geometry.

    Parameters
    ----------
    model_name : str
        Identifier of the model producing the prediction.
    task : ModelTask | str
        Task family of the outputs.
    logits : Mapping[str, ndarray], optional
        Unnormalized model logit arrays keyed by output name.
    probabilities : Mapping[str, ndarray], optional
        Normalized probability arrays bounded in ``[0, 1]`` keyed by output name.
    masks : Mapping[str, ndarray], optional
        Boolean prediction masks keyed by output name.
    continuous_maps : Mapping[str, ndarray], optional
        Continuous regression or dose prediction maps keyed by output name.
    geometry : SpatialGeometry | None, optional
        Physical geometry aligned with the spatial output axes, when available.
    case_ref : CaseRef | None, optional
        Optional pseudonymous case reference.
    warnings : tuple[Finding, ...], optional
        Structured diagnostic warnings attached to the inference call.
    lineage : tuple[ProcessingStep, ...], optional
        Ordered preprocessing and inference steps applied.
    output_axes : Mapping[str, tuple[str, ...]], optional
        Optional explicit per-output axis semantics (for example
        ``{"probabilities": ("channel", "slice", "row", "column")}``)
        disambiguating channel axes on 4D and multi-rank outputs.
    """

    model_name: str
    task: ModelTask
    logits: Mapping[str, NDArray[Any]] = field(default_factory=_empty_array_dict)
    probabilities: Mapping[str, NDArray[Any]] = field(default_factory=_empty_array_dict)
    masks: Mapping[str, NDArray[np.bool_]] = field(default_factory=_empty_mask_dict)
    continuous_maps: Mapping[str, NDArray[Any]] = field(default_factory=_empty_array_dict)
    geometry: SpatialGeometry | None = None
    case_ref: CaseRef | None = None
    warnings: tuple[Finding, ...] = ()
    lineage: tuple[ProcessingStep, ...] = ()
    output_axes: Mapping[str, tuple[str, ...]] = field(default_factory=_empty_axes_dict)

    def __post_init__(self) -> None:
        """Validate output containers, probability bounds, and freeze arrays read-only."""
        if type(self.model_name) is not str or not self.model_name.strip():
            raise ContractViolationError("PredictionBundle.model_name must be a non-empty string.")
        task = _parse_task(self.task)
        object.__setattr__(self, "task", task)

        if self.geometry is not None and not isinstance(cast(Any, self.geometry), SpatialGeometry):
            raise ContractViolationError(
                "PredictionBundle.geometry must be a SpatialGeometry or None."
            )
        if self.case_ref is not None and not isinstance(cast(Any, self.case_ref), CaseRef):
            raise ContractViolationError("PredictionBundle.case_ref must be a CaseRef or None.")

        logits = _freeze_output_map("PredictionBundle.logits", self.logits)
        probabilities = _freeze_output_map(
            "PredictionBundle.probabilities", self.probabilities, require_probability_bounds=True
        )
        masks = _freeze_output_map("PredictionBundle.masks", self.masks, require_bool_mask=True)
        continuous = _freeze_output_map("PredictionBundle.continuous_maps", self.continuous_maps)

        if not (logits or probabilities or masks or continuous):
            raise ContractViolationError(
                "PredictionBundle must contain at least one array in logits, probabilities, "
                "masks, or continuous_maps."
            )

        if not isinstance(cast(Any, self.output_axes), Mapping):
            raise ContractViolationError(
                "PredictionBundle.output_axes must be a Mapping[str, tuple[str, ...]]."
            )
        frozen_axes: dict[str, tuple[str, ...]] = {}
        buckets = (logits, probabilities, masks, continuous)
        for key, raw_axes in self.output_axes.items():
            if type(key) is not str or not key.strip():
                raise ContractViolationError("PredictionBundle.output_axes keys must be non-empty.")
            if isinstance(raw_axes, str | bytes | bytearray):
                raise ContractViolationError(
                    f"PredictionBundle.output_axes[{key!r}] must be a sequence of axis names, "
                    f"got {type(raw_axes).__name__}."
                )
            parsed_axes = _require_nonempty_unique_strings(
                f"PredictionBundle.output_axes[{key!r}]", raw_axes
            )
            matched_any = False
            for bucket in buckets:
                if key in bucket:
                    matched_any = True
                    arr = bucket[key]
                    if arr.ndim != len(parsed_axes):
                        raise ContractViolationError(
                            f"PredictionBundle.output_axes[{key!r}] has {len(parsed_axes)} axes "
                            f"{parsed_axes}, but output array has ndim={arr.ndim} "
                            f"(shape {arr.shape})."
                        )
            if not matched_any:
                raise ContractViolationError(
                    f"PredictionBundle.output_axes key {key!r} does not match any output array."
                )
            frozen_axes[key] = parsed_axes

        object.__setattr__(self, "logits", logits)
        object.__setattr__(self, "probabilities", probabilities)
        object.__setattr__(self, "masks", masks)
        object.__setattr__(self, "continuous_maps", continuous)
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "lineage", tuple(self.lineage))
        object.__setattr__(self, "output_axes", MappingProxyType(frozen_axes))

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize deterministic array summaries and SHA-256 digests without raw arrays."""
        return {
            "model_name": self.model_name,
            "task": self.task.value,
            "case_ref": self.case_ref.to_dict() if self.case_ref is not None else None,
            "geometry": self.geometry.to_dict() if self.geometry is not None else None,
            "logits": _summarize_array_map(self.logits),
            "probabilities": _summarize_array_map(self.probabilities),
            "masks": _summarize_array_map(self.masks),
            "continuous_maps": _summarize_array_map(self.continuous_maps),
            "output_axes": {k: list(v) for k, v in sorted(self.output_axes.items())},
            "warnings": [w.to_dict() for w in self.warnings],
            "lineage": [step.to_dict() for step in self.lineage],
        }

    def to_dict(self) -> dict[str, Any]:
        """Alias for :meth:`to_summary_dict` returning a JSON-safe metadata dictionary."""
        return self.to_summary_dict()


@dataclass(frozen=True, eq=False)
class TargetSpec:
    """Explicit scalar differentiable target specification for attribution and gradients.

    Parameters
    ----------
    output_name : str
        Named output head/tensor to target.
    source : Literal["logits", "probabilities", "continuous_maps"], optional
        Output representation used for the differentiable scalar. Defaults to ``"logits"``.
    class_index : int | None, optional
        Channel/class index along the channel axis when the output has channels.
    reduction : Literal["mean", "sum", "voxel"], optional
        Spatial aggregation applied to produce a scalar target. Defaults to ``"mean"``.
    voxel_index : tuple[int, int, int] | None, optional
        Required ``(slice, row, column)`` index when ``reduction == "voxel"``.
    roi_mask : ndarray | None, optional
        Optional 3D boolean ``(slice, row, column)`` ROI mask restricting ``mean`` or ``sum``.
    roi_source : Literal["ground_truth", "prediction", "external", "full_volume"], optional
        Explicit provenance of the spatial ROI. Defaults to ``"full_volume"``.
    """

    output_name: str
    source: TargetSource = "logits"
    class_index: int | None = None
    reduction: TargetReduction = "mean"
    voxel_index: tuple[int, int, int] | None = None
    roi_mask: NDArray[np.bool_] | None = None
    roi_source: ROISource = "full_volume"

    def __post_init__(self) -> None:
        """Validate target source, channel selection, voxel coordinates, and ROI provenance."""
        if type(self.output_name) is not str or not self.output_name.strip():
            raise ContractViolationError("TargetSpec.output_name must be a non-empty string.")
        if self.source not in ("logits", "probabilities", "continuous_maps"):
            raise ContractViolationError(f"Unsupported TargetSpec.source: {self.source!r}.")
        if self.reduction not in ("mean", "sum", "voxel"):
            raise ContractViolationError(f"Unsupported TargetSpec.reduction: {self.reduction!r}.")
        if self.roi_source not in ("ground_truth", "prediction", "external", "full_volume"):
            raise ContractViolationError(f"Unsupported TargetSpec.roi_source: {self.roi_source!r}.")

        if self.class_index is not None and (
            isinstance(self.class_index, bool)
            or not isinstance(cast(Any, self.class_index), int)
            or self.class_index < 0
        ):
            raise ContractViolationError(
                f"TargetSpec.class_index must be a non-negative integer, got {self.class_index!r}."
            )

        if self.reduction == "voxel":
            if self.voxel_index is None or len(self.voxel_index) != 3:
                raise ContractViolationError(
                    "TargetSpec requires a 3-tuple voxel_index when reduction == 'voxel'."
                )
            for axis_i in self.voxel_index:
                if isinstance(axis_i, bool) or not isinstance(cast(Any, axis_i), int) or axis_i < 0:
                    raise ContractViolationError(
                        "TargetSpec.voxel_index coordinates must be non-negative integers."
                    )
            object.__setattr__(self, "voxel_index", tuple(int(v) for v in self.voxel_index))
            if self.roi_mask is not None:
                raise ContractViolationError(
                    "TargetSpec cannot combine roi_mask with reduction == 'voxel'."
                )
        elif self.voxel_index is not None:
            raise ContractViolationError(
                "TargetSpec.voxel_index is only valid when reduction == 'voxel'."
            )

        if self.roi_mask is not None:
            if self.roi_source == "full_volume":
                raise ContractViolationError(
                    "TargetSpec requires explicit roi_source ('ground_truth', 'prediction', "
                    "or 'external') whenever roi_mask is provided."
                )
            mask = np.asarray(self.roi_mask)
            if mask.dtype != np.dtype(np.bool_):
                raise ContractViolationError(
                    f"TargetSpec.roi_mask must have bool dtype, got {mask.dtype}."
                )
            if mask.ndim != 3:
                raise ContractViolationError(
                    f"TargetSpec.roi_mask must be 3D (slice, row, column), got shape {mask.shape}."
                )
            if int(np.count_nonzero(mask)) == 0:
                raise ContractViolationError(
                    "TargetSpec.roi_mask must contain at least one True voxel."
                )
            object.__setattr__(self, "roi_mask", _freeze_array(mask))
        elif self.reduction != "voxel" and self.roi_source != "full_volume":
            raise ContractViolationError(
                "TargetSpec.roi_source must be 'full_volume' when roi_mask is None."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize target specification deterministically."""
        return {
            "output_name": self.output_name,
            "source": self.source,
            "class_index": self.class_index,
            "reduction": self.reduction,
            "voxel_index": list(self.voxel_index) if self.voxel_index is not None else None,
            "roi_source": self.roi_source,
            "roi_voxel_count": (
                int(np.count_nonzero(self.roi_mask)) if self.roi_mask is not None else None
            ),
            "roi_mask_sha256": (sha256_array(self.roi_mask) if self.roi_mask is not None else None),
        }


@dataclass(frozen=True, eq=False)
class ActivationSummary:
    """Descriptive summary (and optional budgeted tensor) for one executed module call.

    Parameters
    ----------
    layer_name : str
        Hierarchical module name in the wrapped model.
    call_index : int
        Zero-based invocation count during the forward pass (distinguishes reused modules).
    shape : tuple[int, ...]
        Executed tensor shape.
    dtype : str
        Source tensor dtype string.
    nbytes : int
        Byte footprint of the executed tensor in memory.
    mean, std, min, max, l2_norm : float
        Descriptive scalar statistics computed over finite values (0.0 if empty/all non-finite).
    zero_fraction : float
        Fraction of elements equal to zero (helps surface dead ReLU units).
    nonfinite_count : int
        Count of NaN or infinite elements encountered.
    channel_means : tuple[float, ...] | None, optional
        Per-channel means along axis 1 when ``len(shape) >= 2``.
    array : ndarray | None, optional
        Optional ``float32`` CPU copy retained only when explicitly requested within budget.
    """

    layer_name: str
    call_index: int
    shape: tuple[int, ...]
    dtype: str
    nbytes: int
    mean: float
    std: float
    min: float
    max: float
    l2_norm: float
    zero_fraction: float
    nonfinite_count: int
    channel_means: tuple[float, ...] | None = None
    array: NDArray[np.float32] | None = None

    def __post_init__(self) -> None:
        """Freeze retained array view if present."""
        if self.call_index < 0:
            raise ContractViolationError("ActivationSummary.call_index must be >= 0.")
        if self.nbytes < 0:
            raise ContractViolationError("ActivationSummary.nbytes must be >= 0.")
        if self.array is not None:
            f32_view = _freeze_array(np.asarray(self.array, dtype=np.float32))
            object.__setattr__(self, "array", f32_view)

    def to_dict(self) -> dict[str, Any]:
        """Serialize descriptive metadata without embedding raw activation arrays."""
        return {
            "layer_name": self.layer_name,
            "call_index": self.call_index,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "nbytes": self.nbytes,
            "mean": _to_json_safe(self.mean),
            "std": _to_json_safe(self.std),
            "min": _to_json_safe(self.min),
            "max": _to_json_safe(self.max),
            "l2_norm": _to_json_safe(self.l2_norm),
            "zero_fraction": _to_json_safe(self.zero_fraction),
            "nonfinite_count": self.nonfinite_count,
            "channel_means": (
                _to_json_safe(self.channel_means) if self.channel_means is not None else None
            ),
            "array_retained": self.array is not None,
        }


@dataclass(frozen=True, eq=False)
class InspectionResult:
    """Result of an executed forward-pass activation inspection."""

    prediction: PredictionBundle
    activations: tuple[ActivationSummary, ...]
    total_captured_nbytes: int
    total_retained_nbytes: int
    warnings: tuple[Finding, ...] = ()

    def __post_init__(self) -> None:
        """Normalize tuples and validate byte counters."""
        if self.total_captured_nbytes < 0 or self.total_retained_nbytes < 0:
            raise ContractViolationError("InspectionResult byte totals must be non-negative.")
        object.__setattr__(self, "activations", tuple(self.activations))
        object.__setattr__(self, "warnings", tuple(self.warnings))

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction summary, activation summaries, and warnings."""
        return {
            "prediction": self.prediction.to_summary_dict(),
            "total_captured_nbytes": self.total_captured_nbytes,
            "total_retained_nbytes": self.total_retained_nbytes,
            "activations": [act.to_dict() for act in self.activations],
            "warnings": [w.to_dict() for w in self.warnings],
        }

    def to_summary_dict(self) -> dict[str, Any]:
        """Alias for :meth:`to_dict` matching ``PredictionBundle`` and ``AnalysisResult``."""
        return self.to_dict()


@dataclass(frozen=True, eq=False)
class GradientResult:
    """Target-specific input gradient with respect to an explicit :class:`TargetSpec`."""

    prediction: PredictionBundle
    target: TargetSpec
    target_scalar: float
    input_gradient: NDArray[np.float32]
    gradient_l2_norm: float
    gradient_max_abs: float
    warnings: tuple[Finding, ...] = ()

    def __post_init__(self) -> None:
        """Freeze gradient array as read-only float32 view."""
        grad = np.asarray(self.input_gradient, dtype=np.float32)
        object.__setattr__(self, "input_gradient", _freeze_array(grad))
        object.__setattr__(self, "warnings", tuple(self.warnings))

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize gradient summary and SHA-256 fingerprint without dumping raw arrays."""
        return {
            "prediction": self.prediction.to_summary_dict(),
            "target": self.target.to_dict(),
            "target_scalar": self.target_scalar,
            "gradient_shape": list(self.input_gradient.shape),
            "gradient_l2_norm": self.gradient_l2_norm,
            "gradient_max_abs": self.gradient_max_abs,
            "gradient_sha256": sha256_array(self.input_gradient),
            "warnings": [w.to_dict() for w in self.warnings],
        }

    def to_dict(self) -> dict[str, Any]:
        """Alias for :meth:`to_summary_dict` returning a JSON-safe metadata dictionary."""
        return self.to_summary_dict()


class ModelAdapter(Protocol):
    """Protocol implemented by PyNumbra model adapters with explicit capabilities."""

    @property
    def spec(self) -> ModelSpec:
        """Return the immutable model specification and capability declaration."""
        ...

    def capabilities(self) -> frozenset[ModelCapability]:
        """Return declared capabilities supported by this adapter instance."""
        ...

    def predict(
        self,
        image: SpatialImage | NDArray[Any],
        *,
        case_ref: CaseRef | None = None,
    ) -> PredictionBundle:
        """Execute forward prediction on a volumetric image or compatible array."""
        ...

    def inspect(
        self,
        image: SpatialImage | NDArray[Any],
        layers: Sequence[str],
        *,
        case_ref: CaseRef | None = None,
        retain_arrays: bool = False,
        max_retained_bytes: int = 16 * 1024 * 1024,
    ) -> InspectionResult:
        """Inspect selected layer activations or raise :class:`CapabilityError`."""
        ...

    def input_gradient(
        self,
        image: SpatialImage | NDArray[Any],
        target: TargetSpec,
        *,
        case_ref: CaseRef | None = None,
    ) -> GradientResult:
        """Compute input gradients for ``target`` or raise :class:`CapabilityError`."""
        ...
