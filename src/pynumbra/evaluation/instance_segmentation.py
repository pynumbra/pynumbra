# SPDX-License-Identifier: Apache-2.0
"""Size-stratified multi-instance segmentation evaluation with component matching.

Complements aggregate whole-mask metrics with deterministic 1-to-1 component
matching, penalized instance Dice, merged/split diagnostics, per-pair physical
HD95 and Surface Dice, and size-bin stratified sensitivity and precision.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core._metrics import (
    draw_bootstrap_indices,
    point_set_nearest_distances,
    prepare_bootstrap_clusters,
)
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.image import SpatialImage
from pynumbra.core.instances import InstanceRecord, analyze_mask_instances
from pynumbra.errors import ContractViolationError, GeometryError, InputError
from pynumbra.evaluation.segmentation import extract_surface_voxels

__all__ = [
    "CohortInstanceSegmentationResult",
    "InstanceMatchRecord",
    "InstanceSegmentationResult",
    "MatchCriterion",
    "SizeBinInstanceMetrics",
    "SizeMetric",
    "aggregate_cohort_instance_segmentation",
    "evaluate_instance_segmentation",
]

MatchCriterion = Literal["any_overlap", "iou", "dice", "centroid_distance_mm"]
SizeMetric = Literal["max_diameter_mm", "equivalent_spherical_diameter_mm"]

_DEFAULT_SIZE_BINS: tuple[tuple[float, float], ...] = (
    (0.0, 3.0),
    (3.0, 5.0),
    (5.0, 10.0),
    (10.0, math.inf),
)


def _coerce_float(value: Any, name: str, *, allow_positive_inf: bool = False) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise InputError(f"{name} must be a finite number, got {value!r}.")
    raw = cast(int | float | np.integer | np.floating, value)
    result = float(raw.item() if isinstance(raw, np.generic) else raw)
    if math.isnan(result):
        raise InputError(f"{name} must not be NaN.")
    if math.isinf(result) and not (allow_positive_inf and result > 0.0):
        raise InputError(f"{name} must be finite, got {value!r}.")
    return result


def _validate_affine_atol(affine_atol: float) -> float:
    tol = _coerce_float(affine_atol, "affine_atol")
    if tol <= 0.0:
        raise InputError(f"affine_atol must be a positive finite float, got {affine_atol!r}.")
    return tol


def _require_mask_image(image: Any, name: str) -> SpatialImage:
    if not isinstance(image, SpatialImage):
        raise ContractViolationError(f"{name} must be a SpatialImage instance.")
    if image.array.dtype != np.dtype(np.bool_) or image.intensity_unit != "mask":
        raise ContractViolationError(
            f"{name} must be a boolean SpatialImage with intensity_unit='mask'."
        )
    return image


def _require_geometry_alignment(
    prediction: SpatialGeometry,
    reference: SpatialGeometry,
    *,
    affine_atol: float,
) -> None:
    if prediction.shape != reference.shape or prediction.axes != reference.axes:
        raise GeometryError(
            f"prediction geometry {(prediction.shape, prediction.axes)} does not match "
            f"reference {(reference.shape, reference.axes)}."
        )
    if prediction.coordinate_system != reference.coordinate_system:
        raise GeometryError(
            f"prediction coordinate_system ({prediction.coordinate_system}) does not match "
            f"reference ({reference.coordinate_system})."
        )
    if not np.allclose(prediction.affine, reference.affine, atol=affine_atol, rtol=0.0):
        raise GeometryError(
            f"prediction and reference affines do not align within {affine_atol} mm tolerance."
        )


def _normalize_size_bins(
    size_bins_mm: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    raw_bins = tuple(size_bins_mm)
    if not raw_bins:
        raise InputError("size_bins_mm must contain at least one (min_mm, max_mm) interval.")
    bins: list[tuple[float, float]] = []
    for entry in raw_bins:
        try:
            low_raw, high_raw = entry
        except (TypeError, ValueError) as exc:
            raise InputError("Each size_bins_mm entry must be a (min_mm, max_mm) pair.") from exc
        low = _coerce_float(low_raw, "size_bins_mm lower bound")
        high = _coerce_float(high_raw, "size_bins_mm upper bound", allow_positive_inf=True)
        if low < 0.0 or high <= low:
            raise InputError(
                f"size_bins_mm intervals must satisfy 0 <= min_mm < max_mm, got {(low, high)}."
            )
        bins.append((low, high))
    for i in range(len(bins)):
        low_i, high_i = bins[i]
        for j in range(i + 1, len(bins)):
            low_j, high_j = bins[j]
            if low_i < high_j and low_j < high_i:
                raise InputError("size_bins_mm intervals must be half-open and non-overlapping.")
    return tuple(bins)


def _normalize_tolerances(surface_tolerances_mm: Sequence[float]) -> tuple[float, ...]:
    raw = tuple(surface_tolerances_mm)
    if not raw:
        raise InputError("surface_tolerances_mm must contain at least one tolerance in mm.")
    tolerances: list[float] = []
    for entry in raw:
        tol = _coerce_float(entry, "surface_tolerances_mm entry")
        if tol < 0.0:
            raise InputError("surface_tolerances_mm entries must be >= 0.")
        tolerances.append(tol)
    if len(set(tolerances)) != len(tolerances):
        raise InputError("surface_tolerances_mm must not contain duplicate tolerances.")
    return tuple(tolerances)


def _tolerance_key(tol: float) -> str:
    return f"{float(tol):g} mm"


def _bin_label(low: float, high: float) -> str:
    return f"[{low:g}, {high:g}) mm"


def _bin_index(value: float, bins: Sequence[tuple[float, float]]) -> int | None:
    for idx, (low, high) in enumerate(bins):
        if value >= low and value < high:
            return idx
    return None


def _validate_match_options(criterion: Any, threshold: float) -> tuple[MatchCriterion, float]:
    if criterion not in ("any_overlap", "iou", "dice", "centroid_distance_mm"):
        raise InputError(
            "match_criterion must be 'any_overlap', 'iou', 'dice', or 'centroid_distance_mm', "
            f"got {criterion!r}."
        )
    thr = _coerce_float(threshold, "match_threshold")
    if thr < 0.0:
        raise InputError(f"match_threshold must be >= 0, got {threshold!r}.")
    if criterion in ("iou", "dice") and thr > 1.0:
        raise InputError(f"match_threshold must lie in [0, 1] for {criterion!r} matching.")
    return criterion, thr


def _validate_size_metric(size_metric: Any) -> SizeMetric:
    if size_metric not in ("max_diameter_mm", "equivalent_spherical_diameter_mm"):
        raise InputError(
            "size_metric must be 'max_diameter_mm' or 'equivalent_spherical_diameter_mm', "
            f"got {size_metric!r}."
        )
    return size_metric


def _surface_distance_metrics(
    ref_crop: NDArray[np.bool_],
    pred_crop: NDArray[np.bool_],
    spacing_mm: tuple[float, float, float],
    offset_kji: NDArray[np.float64],
    geometry: SpatialGeometry,
    tolerances: Sequence[float],
) -> tuple[float, dict[str, float]]:
    """Compute HD95 (mm) and Surface Dice at each tolerance on tight pair crops."""
    coords_r, areas_r = extract_surface_voxels(ref_crop, spacing_mm)
    coords_p, areas_p = extract_surface_voxels(pred_crop, spacing_mm)
    pts_r = geometry.index_to_world(np.asarray(coords_r, dtype=np.float64) + offset_kji[None, :])
    pts_p = geometry.index_to_world(np.asarray(coords_p, dtype=np.float64) + offset_kji[None, :])
    d_p2r = point_set_nearest_distances(pts_p, pts_r)
    d_r2p = point_set_nearest_distances(pts_r, pts_p)
    all_dists = np.concatenate([d_p2r, d_r2p])
    hd95 = float(np.percentile(all_dists, 95.0))
    total_area = float(np.sum(areas_p) + np.sum(areas_r))
    surface_dice: dict[str, float] = {}
    for tol in tolerances:
        guard = float(tol) + 1e-9
        within = float(np.sum(areas_p[d_p2r <= guard]) + np.sum(areas_r[d_r2p <= guard]))
        surface_dice[_tolerance_key(tol)] = (within / total_area) if total_area > 0.0 else 0.0
    return hd95, surface_dice


def _pair_spatial_metrics(
    ref_label_map: NDArray[np.int32],
    pred_label_map: NDArray[np.int32],
    ref_record: InstanceRecord,
    pred_record: InstanceRecord,
    geometry: SpatialGeometry,
    tolerances: Sequence[float],
) -> tuple[float, dict[str, float]]:
    rb = ref_record.bounding_box
    pb = pred_record.bounding_box
    s0 = min(rb.slice_start, pb.slice_start)
    s1 = max(rb.slice_stop, pb.slice_stop)
    r0 = min(rb.row_start, pb.row_start)
    r1 = max(rb.row_stop, pb.row_stop)
    c0 = min(rb.col_start, pb.col_start)
    c1 = max(rb.col_stop, pb.col_stop)
    ref_crop = np.asarray(
        ref_label_map[s0:s1, r0:r1, c0:c1] == ref_record.instance_id, dtype=np.bool_
    )
    pred_crop = np.asarray(
        pred_label_map[s0:s1, r0:r1, c0:c1] == pred_record.instance_id, dtype=np.bool_
    )
    offset = np.array([float(s0), float(r0), float(c0)], dtype=np.float64)
    return _surface_distance_metrics(
        ref_crop, pred_crop, geometry.spacing, offset, geometry, tolerances
    )


@dataclass(frozen=True, slots=True)
class InstanceMatchRecord:
    """Matched reference-prediction instance pair with overlap and surface metrics.

    All distances are in millimeters (mm) and volumes in cubic centimeters (cc).
    """

    reference_id: int
    prediction_id: int
    intersection_voxels: int
    dice: float
    iou: float
    hd95_mm: float
    surface_dice_mm: Mapping[str, float]
    reference_size_mm: float
    reference_volume_cc: float
    prediction_volume_cc: float

    def __post_init__(self) -> None:
        """Validate identifiers, overlap bounds, surface distances, and freeze mappings."""
        for attr in ("reference_id", "prediction_id"):
            val = getattr(self, attr)
            if isinstance(val, bool) or type(val) is not int or val < 1:
                raise ContractViolationError(
                    f"InstanceMatchRecord.{attr} must be a positive integer."
                )
        if (
            isinstance(self.intersection_voxels, bool)
            or type(self.intersection_voxels) is not int
            or self.intersection_voxels < 0
        ):
            raise ContractViolationError(
                "InstanceMatchRecord.intersection_voxels must be a non-negative integer."
            )
        for attr in ("dice", "iou"):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ContractViolationError(
                    f"InstanceMatchRecord.{attr} must lie in [0, 1], got {val!r}."
                )
            object.__setattr__(self, attr, val)
        hd95 = float(self.hd95_mm)
        if not math.isfinite(hd95) or hd95 < 0.0:
            raise ContractViolationError("InstanceMatchRecord.hd95_mm must be finite and >= 0.")
        object.__setattr__(self, "hd95_mm", hd95)
        frozen: dict[str, float] = {}
        for key, value in self.surface_dice_mm.items():
            if type(key) is not str or not key.strip():
                raise ContractViolationError(
                    "InstanceMatchRecord.surface_dice_mm keys must be non-empty strings."
                )
            sd = float(value)
            if not math.isfinite(sd) or not (0.0 <= sd <= 1.0):
                raise ContractViolationError(
                    "InstanceMatchRecord.surface_dice_mm values must lie in [0, 1]."
                )
            frozen[key] = sd
        object.__setattr__(self, "surface_dice_mm", MappingProxyType(frozen))
        for attr in ("reference_size_mm", "reference_volume_cc", "prediction_volume_cc"):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or val < 0.0:
                raise ContractViolationError(f"InstanceMatchRecord.{attr} must be finite and >= 0.")
            object.__setattr__(self, attr, val)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the match record to a JSON-safe dictionary."""
        return {
            "reference_id": int(self.reference_id),
            "prediction_id": int(self.prediction_id),
            "intersection_voxels": int(self.intersection_voxels),
            "dice": float(self.dice),
            "iou": float(self.iou),
            "hd95_mm": float(self.hd95_mm),
            "surface_dice_mm": {key: float(value) for key, value in self.surface_dice_mm.items()},
            "reference_size_mm": float(self.reference_size_mm),
            "reference_volume_cc": float(self.reference_volume_cc),
            "prediction_volume_cc": float(self.prediction_volume_cc),
        }


@dataclass(frozen=True, slots=True)
class SizeBinInstanceMetrics:
    """Instance detection metrics pooled inside one physical size interval ``[min, max)``."""

    bin_label: str
    min_mm: float
    max_mm: float
    reference_count: int
    true_positives: int
    false_negatives: int
    false_positives: int
    sensitivity: float
    precision: float
    f1_score: float
    mean_matched_dice: float | None

    def __post_init__(self) -> None:
        """Validate size interval bounds, integer counts, and bounded rates."""
        if type(self.bin_label) is not str or not self.bin_label.strip():
            raise ContractViolationError("SizeBinInstanceMetrics.bin_label must be non-empty.")
        low = float(self.min_mm)
        high = float(self.max_mm)
        if not math.isfinite(low) or low < 0.0 or math.isnan(high) or high <= low:
            raise ContractViolationError(
                "SizeBinInstanceMetrics bounds must satisfy 0 <= min_mm < max_mm."
            )
        object.__setattr__(self, "min_mm", low)
        object.__setattr__(self, "max_mm", high)
        for attr in (
            "reference_count",
            "true_positives",
            "false_negatives",
            "false_positives",
        ):
            val = getattr(self, attr)
            if isinstance(val, bool) or type(val) is not int or val < 0:
                raise ContractViolationError(
                    f"SizeBinInstanceMetrics.{attr} must be a non-negative integer."
                )
        if self.reference_count != self.true_positives + self.false_negatives:
            raise ContractViolationError(
                "SizeBinInstanceMetrics.reference_count must equal true_positives + "
                "false_negatives."
            )
        for attr in ("sensitivity", "precision", "f1_score"):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ContractViolationError(
                    f"SizeBinInstanceMetrics.{attr} must lie in [0, 1], got {val!r}."
                )
            object.__setattr__(self, attr, val)
        if self.mean_matched_dice is not None:
            mean_dice = float(self.mean_matched_dice)
            if not math.isfinite(mean_dice) or not (0.0 <= mean_dice <= 1.0):
                raise ContractViolationError(
                    "SizeBinInstanceMetrics.mean_matched_dice must lie in [0, 1] or be None."
                )
            object.__setattr__(self, "mean_matched_dice", mean_dice)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the size-bin metrics to a JSON-safe dictionary."""
        return {
            "bin_label": self.bin_label,
            "min_mm": float(self.min_mm),
            "max_mm": None if math.isinf(self.max_mm) else float(self.max_mm),
            "reference_count": int(self.reference_count),
            "true_positives": int(self.true_positives),
            "false_negatives": int(self.false_negatives),
            "false_positives": int(self.false_positives),
            "sensitivity": float(self.sensitivity),
            "precision": float(self.precision),
            "f1_score": float(self.f1_score),
            "mean_matched_dice": (
                float(self.mean_matched_dice) if self.mean_matched_dice is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class InstanceSegmentationResult:
    """Component-matched and size-stratified multi-instance segmentation result.

    Volumes are in cubic centimeters (cc), distances in millimeters (mm). For
    both-empty cases, overlap metrics are ``1.0``; for one-sided empty cases,
    instance metrics are ``0.0``.
    """

    true_positives: int
    false_positives: int
    false_negatives: int
    reference_count: int
    prediction_count: int
    count_error: int
    abs_count_error: int
    precision: float
    recall: float
    f1_score: float
    mean_matched_dice: float | None
    penalized_instance_dice: float
    mean_matched_hd95_mm: float | None
    mean_matched_surface_dice_mm: Mapping[str, float | None]
    reference_total_volume_cc: float
    prediction_total_volume_cc: float
    total_volume_error_cc: float
    relative_volume_error: float | None
    merged_prediction_count: int
    split_reference_count: int
    matches: tuple[InstanceMatchRecord, ...]
    unmatched_reference_ids: tuple[int, ...]
    unmatched_prediction_ids: tuple[int, ...]
    size_stratified: Mapping[str, SizeBinInstanceMetrics]
    findings: tuple[Finding, ...]

    def __post_init__(self) -> None:
        """Validate count invariants, bounded rates, and freeze mappings and tuples."""
        for attr in (
            "true_positives",
            "false_positives",
            "false_negatives",
            "reference_count",
            "prediction_count",
            "merged_prediction_count",
            "split_reference_count",
        ):
            val = getattr(self, attr)
            if isinstance(val, bool) or type(val) is not int or val < 0:
                raise ContractViolationError(
                    f"InstanceSegmentationResult.{attr} must be a non-negative integer."
                )
        if self.reference_count != self.true_positives + self.false_negatives:
            raise ContractViolationError(
                "InstanceSegmentationResult.reference_count must equal true_positives + "
                "false_negatives."
            )
        if self.prediction_count != self.true_positives + self.false_positives:
            raise ContractViolationError(
                "InstanceSegmentationResult.prediction_count must equal true_positives + "
                "false_positives."
            )
        if self.count_error != self.prediction_count - self.reference_count:
            raise ContractViolationError(
                "InstanceSegmentationResult.count_error must equal prediction_count - "
                "reference_count."
            )
        if self.abs_count_error != abs(self.count_error):
            raise ContractViolationError(
                "InstanceSegmentationResult.abs_count_error must equal abs(count_error)."
            )
        for attr in ("precision", "recall", "f1_score", "penalized_instance_dice"):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ContractViolationError(
                    f"InstanceSegmentationResult.{attr} must lie in [0, 1], got {val!r}."
                )
            object.__setattr__(self, attr, val)
        if self.mean_matched_dice is not None:
            mean_dice = float(self.mean_matched_dice)
            if not math.isfinite(mean_dice) or not (0.0 <= mean_dice <= 1.0):
                raise ContractViolationError(
                    "InstanceSegmentationResult.mean_matched_dice must lie in [0, 1] or be None."
                )
            object.__setattr__(self, "mean_matched_dice", mean_dice)
        if self.mean_matched_hd95_mm is not None:
            hd95 = float(self.mean_matched_hd95_mm)
            if not math.isfinite(hd95) or hd95 < 0.0:
                raise ContractViolationError(
                    "InstanceSegmentationResult.mean_matched_hd95_mm must be finite >= 0 or None."
                )
            object.__setattr__(self, "mean_matched_hd95_mm", hd95)
        surface_means: dict[str, float | None] = {}
        for key, value in self.mean_matched_surface_dice_mm.items():
            if type(key) is not str or not key.strip():
                raise ContractViolationError(
                    "mean_matched_surface_dice_mm keys must be non-empty strings."
                )
            if value is None:
                surface_means[key] = None
            else:
                sd = float(value)
                if not math.isfinite(sd) or not (0.0 <= sd <= 1.0):
                    raise ContractViolationError(
                        "mean_matched_surface_dice_mm values must lie in [0, 1] or be None."
                    )
                surface_means[key] = sd
        object.__setattr__(self, "mean_matched_surface_dice_mm", MappingProxyType(surface_means))
        for attr in (
            "reference_total_volume_cc",
            "prediction_total_volume_cc",
            "total_volume_error_cc",
        ):
            val = float(getattr(self, attr))
            if not math.isfinite(val):
                raise ContractViolationError(f"InstanceSegmentationResult.{attr} must be finite.")
            object.__setattr__(self, attr, val)
        if self.relative_volume_error is not None:
            rel = float(self.relative_volume_error)
            if not math.isfinite(rel):
                raise ContractViolationError(
                    "InstanceSegmentationResult.relative_volume_error must be finite or None."
                )
            object.__setattr__(self, "relative_volume_error", rel)
        object.__setattr__(self, "matches", tuple(self.matches))
        object.__setattr__(self, "unmatched_reference_ids", tuple(self.unmatched_reference_ids))
        object.__setattr__(self, "unmatched_prediction_ids", tuple(self.unmatched_prediction_ids))
        frozen_bins: dict[str, SizeBinInstanceMetrics] = {}
        for key, value in self.size_stratified.items():
            if type(key) is not str or not key.strip():
                raise ContractViolationError("size_stratified keys must be non-empty strings.")
            if not isinstance(cast(Any, value), SizeBinInstanceMetrics):
                raise ContractViolationError(
                    "size_stratified values must be SizeBinInstanceMetrics instances."
                )
            frozen_bins[key] = value
        object.__setattr__(self, "size_stratified", MappingProxyType(frozen_bins))
        object.__setattr__(self, "findings", tuple(self.findings))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full result to a strict JSON-safe dictionary."""
        return {
            "true_positives": int(self.true_positives),
            "false_positives": int(self.false_positives),
            "false_negatives": int(self.false_negatives),
            "reference_count": int(self.reference_count),
            "prediction_count": int(self.prediction_count),
            "count_error": int(self.count_error),
            "abs_count_error": int(self.abs_count_error),
            "precision": float(self.precision),
            "recall": float(self.recall),
            "f1_score": float(self.f1_score),
            "mean_matched_dice": (
                float(self.mean_matched_dice) if self.mean_matched_dice is not None else None
            ),
            "penalized_instance_dice": float(self.penalized_instance_dice),
            "mean_matched_hd95_mm": (
                float(self.mean_matched_hd95_mm) if self.mean_matched_hd95_mm is not None else None
            ),
            "mean_matched_surface_dice_mm": {
                key: (float(value) if value is not None else None)
                for key, value in self.mean_matched_surface_dice_mm.items()
            },
            "reference_total_volume_cc": float(self.reference_total_volume_cc),
            "prediction_total_volume_cc": float(self.prediction_total_volume_cc),
            "total_volume_error_cc": float(self.total_volume_error_cc),
            "relative_volume_error": (
                float(self.relative_volume_error)
                if self.relative_volume_error is not None
                else None
            ),
            "merged_prediction_count": int(self.merged_prediction_count),
            "split_reference_count": int(self.split_reference_count),
            "matches": [match.to_dict() for match in self.matches],
            "unmatched_reference_ids": [int(v) for v in self.unmatched_reference_ids],
            "unmatched_prediction_ids": [int(v) for v in self.unmatched_prediction_ids],
            "size_stratified": {
                key: value.to_dict() for key, value in self.size_stratified.items()
            },
            "findings": [finding.to_dict() for finding in self.findings],
        }


@dataclass(frozen=True, slots=True)
class CohortInstanceSegmentationResult:
    """Micro-pooled cohort summary of size-stratified instance segmentation results.

    Rates are unitless in ``[0, 1]``, count errors are instance counts, and
    volume errors are in cubic centimeters (cc).
    """

    precision: float
    recall: float
    f1_score: float
    mean_false_positives_per_case: float
    mean_abs_count_error: float
    count_bias: float
    total_volume_mae_cc: float
    total_volume_bias_cc: float
    mean_penalized_instance_dice: float
    size_stratified: Mapping[str, SizeBinInstanceMetrics]
    n_cases: int
    findings: tuple[Finding, ...]
    n_patients: int | None = None
    f1_score_ci_low: float | None = None
    f1_score_ci_high: float | None = None
    mean_penalized_instance_dice_ci_low: float | None = None
    mean_penalized_instance_dice_ci_high: float | None = None

    def __post_init__(self) -> None:
        """Validate cohort aggregates and freeze mappings and tuples."""
        if isinstance(self.n_cases, bool) or type(self.n_cases) is not int or self.n_cases < 1:
            raise ContractViolationError("CohortInstanceSegmentationResult.n_cases must be >= 1.")
        if self.n_patients is not None and (
            isinstance(self.n_patients, bool)
            or type(self.n_patients) is not int
            or self.n_patients < 1
        ):
            raise ContractViolationError(
                "CohortInstanceSegmentationResult.n_patients must be >= 1 or None."
            )
        for attr in ("precision", "recall", "f1_score", "mean_penalized_instance_dice"):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ContractViolationError(
                    f"CohortInstanceSegmentationResult.{attr} must lie in [0, 1], got {val!r}."
                )
            object.__setattr__(self, attr, val)
        for attr in (
            "f1_score_ci_low",
            "f1_score_ci_high",
            "mean_penalized_instance_dice_ci_low",
            "mean_penalized_instance_dice_ci_high",
        ):
            opt_val = getattr(self, attr)
            if opt_val is not None:
                fval = float(opt_val)
                if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
                    raise ContractViolationError(
                        f"CohortInstanceSegmentationResult.{attr} must lie in [0, 1] or be None, "
                        f"got {opt_val!r}."
                    )
                object.__setattr__(self, attr, fval)
        for attr in (
            "mean_false_positives_per_case",
            "mean_abs_count_error",
            "count_bias",
            "total_volume_mae_cc",
            "total_volume_bias_cc",
        ):
            val = float(getattr(self, attr))
            if not math.isfinite(val):
                raise ContractViolationError(
                    f"CohortInstanceSegmentationResult.{attr} must be finite."
                )
            object.__setattr__(self, attr, val)
        frozen_bins: dict[str, SizeBinInstanceMetrics] = {}
        for key, value in self.size_stratified.items():
            if type(key) is not str or not key.strip():
                raise ContractViolationError("size_stratified keys must be non-empty strings.")
            if not isinstance(cast(Any, value), SizeBinInstanceMetrics):
                raise ContractViolationError(
                    "size_stratified values must be SizeBinInstanceMetrics instances."
                )
            frozen_bins[key] = value
        object.__setattr__(self, "size_stratified", MappingProxyType(frozen_bins))
        object.__setattr__(self, "findings", tuple(self.findings))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the cohort summary to a strict JSON-safe dictionary."""
        return {
            "precision": float(self.precision),
            "recall": float(self.recall),
            "f1_score": float(self.f1_score),
            "mean_false_positives_per_case": float(self.mean_false_positives_per_case),
            "mean_abs_count_error": float(self.mean_abs_count_error),
            "count_bias": float(self.count_bias),
            "total_volume_mae_cc": float(self.total_volume_mae_cc),
            "total_volume_bias_cc": float(self.total_volume_bias_cc),
            "mean_penalized_instance_dice": float(self.mean_penalized_instance_dice),
            "size_stratified": {
                key: value.to_dict() for key, value in self.size_stratified.items()
            },
            "n_cases": int(self.n_cases),
            "n_patients": int(self.n_patients) if self.n_patients is not None else None,
            "f1_score_ci_low": (
                float(self.f1_score_ci_low) if self.f1_score_ci_low is not None else None
            ),
            "f1_score_ci_high": (
                float(self.f1_score_ci_high) if self.f1_score_ci_high is not None else None
            ),
            "mean_penalized_instance_dice_ci_low": (
                float(self.mean_penalized_instance_dice_ci_low)
                if self.mean_penalized_instance_dice_ci_low is not None
                else None
            ),
            "mean_penalized_instance_dice_ci_high": (
                float(self.mean_penalized_instance_dice_ci_high)
                if self.mean_penalized_instance_dice_ci_high is not None
                else None
            ),
            "findings": [finding.to_dict() for finding in self.findings],
        }


def evaluate_instance_segmentation(
    prediction_mask: SpatialImage,
    reference_mask: SpatialImage,
    *,
    connectivity: Literal[6, 18, 26] = 26,
    min_voxels: int = 1,
    match_criterion: MatchCriterion = "any_overlap",
    match_threshold: float = 0.0,
    size_bins_mm: Sequence[tuple[float, float]] = _DEFAULT_SIZE_BINS,
    size_metric: SizeMetric = "max_diameter_mm",
    surface_tolerances_mm: Sequence[float] = (1.0, 2.0),
    affine_atol: float = 1e-4,
) -> InstanceSegmentationResult:
    """Evaluate component-matched and size-stratified instance segmentation metrics.

    Both masks are decomposed with :func:`pynumbra.core.instances.analyze_mask_instances`.
    Raw voxel-overlap incidence is recorded for merged/split detection before
    deterministic greedy 1-to-1 matching. Matched pairs receive exact physical
    HD95 (mm) and Surface Dice at every tolerance in ``surface_tolerances_mm``.

    Parameters
    ----------
    prediction_mask, reference_mask : SpatialImage
        Aligned boolean 3D masks with ``intensity_unit == "mask"``.
    connectivity : Literal[6, 18, 26], optional
        Connected-component connectivity. Defaults to ``26``.
    min_voxels : int, optional
        Minimum component voxel count to retain. Defaults to ``1``.
    match_criterion : Literal["any_overlap", "iou", "dice", "centroid_distance_mm"], optional
        Candidate edge criterion. Defaults to ``"any_overlap"``.
    match_threshold : float, optional
        Minimum IoU/Dice or maximum physical centroid distance (mm) for matching.
        Defaults to ``0.0``.
    size_bins_mm : Sequence[tuple[float, float]], optional
        Non-overlapping half-open ``[min_mm, max_mm)`` physical size bins.
        Defaults to ``((0.0, 3.0), (3.0, 5.0), (5.0, 10.0), (10.0, inf))``.
    size_metric : Literal["max_diameter_mm", "equivalent_spherical_diameter_mm"], optional
        Instance size metric used for bin assignment. Defaults to ``"max_diameter_mm"``.
    surface_tolerances_mm : Sequence[float], optional
        Unique non-negative Surface Dice tolerances in mm. Defaults to ``(1.0, 2.0)``.
    affine_atol : float, optional
        Positive affine alignment tolerance in mm. Defaults to ``1e-4``.

    Returns
    -------
    InstanceSegmentationResult
        Pooled, matched-pair, size-stratified, and diagnostic metrics.
    """
    pred_img = _require_mask_image(prediction_mask, "prediction_mask")
    ref_img = _require_mask_image(reference_mask, "reference_mask")
    tol = _validate_affine_atol(affine_atol)
    _require_geometry_alignment(pred_img.geometry, ref_img.geometry, affine_atol=tol)
    criterion, threshold = _validate_match_options(match_criterion, match_threshold)
    bins = _normalize_size_bins(size_bins_mm)
    metric_name = _validate_size_metric(size_metric)
    tolerances = _normalize_tolerances(surface_tolerances_mm)

    pred_result = analyze_mask_instances(
        pred_img,
        connectivity=connectivity,
        min_voxels=min_voxels,
        affine_atol=tol,
    )
    ref_result = analyze_mask_instances(
        ref_img,
        connectivity=connectivity,
        min_voxels=min_voxels,
        affine_atol=tol,
    )
    pred_map = pred_result.label_map
    ref_map = ref_result.label_map
    n_ref = ref_result.instance_count
    n_pred = pred_result.instance_count
    refs_by_id = {record.instance_id: record for record in ref_result.instances}
    preds_by_id = {record.instance_id: record for record in pred_result.instances}

    overlaps = np.zeros((n_ref + 1, n_pred + 1), dtype=np.int64)
    if n_ref > 0 and n_pred > 0:
        both = (ref_map > 0) & (pred_map > 0)
        if bool(np.any(both)):
            joint = ref_map[both].astype(np.int64) * (n_pred + 1) + pred_map[both].astype(np.int64)
            counts = np.bincount(joint, minlength=(n_ref + 1) * (n_pred + 1))
            overlaps = np.asarray(counts.reshape(n_ref + 1, n_pred + 1), dtype=np.int64)

    overlap_matrix = overlaps[1:, 1:]
    merged_prediction_count = (
        int(np.count_nonzero(np.sum(overlap_matrix > 0, axis=0) >= 2)) if n_pred > 0 else 0
    )
    split_reference_count = (
        int(np.count_nonzero(np.sum(overlap_matrix > 0, axis=1) >= 2)) if n_ref > 0 else 0
    )

    findings: list[Finding] = []
    if merged_prediction_count > 0:
        findings.append(
            Finding(
                code="merged_predicted_instances",
                severity="warning",
                message=(
                    f"{merged_prediction_count} predicted instance(s) overlap two or more "
                    "reference instances."
                ),
            )
        )
    if split_reference_count > 0:
        findings.append(
            Finding(
                code="split_reference_instances",
                severity="warning",
                message=(
                    f"{split_reference_count} reference instance(s) overlap two or more "
                    "predicted instances."
                ),
            )
        )

    edges: list[tuple[int, int, int, float, float, float]] = []
    for ref_rec in ref_result.instances:
        for pred_rec in pred_result.instances:
            inter = int(overlaps[ref_rec.instance_id, pred_rec.instance_id])
            denom = ref_rec.voxel_count + pred_rec.voxel_count
            dice = (2.0 * inter / denom) if inter > 0 else 0.0
            iou = (inter / (denom - inter)) if inter > 0 else 0.0
            centroid_distance = float(
                math.dist(ref_rec.centroid_world_mm, pred_rec.centroid_world_mm)
            )
            if criterion == "any_overlap":
                keep = inter > 0
            elif criterion == "iou":
                keep = inter > 0 and iou >= threshold
            elif criterion == "dice":
                keep = inter > 0 and dice >= threshold
            else:
                keep = centroid_distance <= threshold
            if keep:
                edges.append(
                    (
                        ref_rec.instance_id,
                        pred_rec.instance_id,
                        inter,
                        dice,
                        iou,
                        centroid_distance,
                    )
                )
    if criterion == "centroid_distance_mm":
        edges.sort(key=lambda edge: (edge[5], edge[0], edge[1]))
    else:
        edges.sort(key=lambda edge: (-edge[3], -edge[4], -edge[2], edge[0], edge[1]))

    used_ref: set[int] = set()
    used_pred: set[int] = set()
    accepted: list[tuple[int, int, int, float, float]] = []
    for ref_id, pred_id, inter, dice, iou, _distance in edges:
        if ref_id in used_ref or pred_id in used_pred:
            continue
        used_ref.add(ref_id)
        used_pred.add(pred_id)
        accepted.append((ref_id, pred_id, inter, dice, iou))

    match_records: list[InstanceMatchRecord] = []
    for ref_id, pred_id, inter, dice, iou in accepted:
        ref_rec = refs_by_id[ref_id]
        pred_rec = preds_by_id[pred_id]
        hd95, surface_dice = _pair_spatial_metrics(
            ref_map,
            pred_map,
            ref_rec,
            pred_rec,
            ref_img.geometry,
            tolerances,
        )
        match_records.append(
            InstanceMatchRecord(
                reference_id=ref_id,
                prediction_id=pred_id,
                intersection_voxels=inter,
                dice=dice,
                iou=iou,
                hd95_mm=hd95,
                surface_dice_mm=MappingProxyType(surface_dice),
                reference_size_mm=float(getattr(ref_rec, metric_name)),
                reference_volume_cc=ref_rec.volume_cc,
                prediction_volume_cc=pred_rec.volume_cc,
            )
        )
    matches = tuple(sorted(match_records, key=lambda m: (m.reference_id, m.prediction_id)))
    matched_ref_ids = {m.reference_id for m in matches}
    matched_pred_ids = {m.prediction_id for m in matches}
    unmatched_reference_ids = tuple(
        rec.instance_id for rec in ref_result.instances if rec.instance_id not in matched_ref_ids
    )
    unmatched_prediction_ids = tuple(
        rec.instance_id for rec in pred_result.instances if rec.instance_id not in matched_pred_ids
    )

    n_bins = len(bins)
    bin_tp = [0] * n_bins
    bin_fn = [0] * n_bins
    bin_fp = [0] * n_bins
    bin_dices: list[list[float]] = [[] for _ in range(n_bins)]
    matched_by_ref = {match.reference_id: match for match in matches}
    for ref_rec in ref_result.instances:
        bin_idx = _bin_index(float(getattr(ref_rec, metric_name)), bins)
        if bin_idx is None:
            continue
        match = matched_by_ref.get(ref_rec.instance_id)
        if match is not None:
            bin_tp[bin_idx] += 1
            bin_dices[bin_idx].append(match.dice)
        else:
            bin_fn[bin_idx] += 1
    for pred_rec in pred_result.instances:
        if pred_rec.instance_id in matched_pred_ids:
            continue
        bin_idx = _bin_index(float(getattr(pred_rec, metric_name)), bins)
        if bin_idx is None:
            continue
        bin_fp[bin_idx] += 1

    size_stratified: dict[str, SizeBinInstanceMetrics] = {}
    for idx, (low, high) in enumerate(bins):
        label = _bin_label(low, high)
        tp_bin = bin_tp[idx]
        fn_bin = bin_fn[idx]
        fp_bin = bin_fp[idx]
        ref_bin_count = tp_bin + fn_bin
        sensitivity = (tp_bin / ref_bin_count) if ref_bin_count > 0 else 0.0
        pred_bin_count = tp_bin + fp_bin
        precision_bin = (tp_bin / pred_bin_count) if pred_bin_count > 0 else 0.0
        f1_denom = 2 * tp_bin + fp_bin + fn_bin
        f1_bin = (2 * tp_bin / f1_denom) if f1_denom > 0 else 0.0
        mean_dice = float(np.mean(bin_dices[idx])) if bin_dices[idx] else None
        size_stratified[label] = SizeBinInstanceMetrics(
            bin_label=label,
            min_mm=low,
            max_mm=high,
            reference_count=ref_bin_count,
            true_positives=tp_bin,
            false_negatives=fn_bin,
            false_positives=fp_bin,
            sensitivity=float(sensitivity),
            precision=float(precision_bin),
            f1_score=float(f1_bin),
            mean_matched_dice=mean_dice,
        )

    tp_total = len(matches)
    fp_total = n_pred - tp_total
    fn_total = n_ref - tp_total
    count_error = n_pred - n_ref

    mean_matched_dice: float | None = None
    mean_matched_hd95: float | None = None
    surface_mean_map: dict[str, float | None] = {
        _tolerance_key(tol_value): None for tol_value in tolerances
    }
    if matches:
        mean_matched_dice = float(np.mean([m.dice for m in matches]))
        mean_matched_hd95 = float(np.mean([m.hd95_mm for m in matches]))
        for tol_value in tolerances:
            key = _tolerance_key(tol_value)
            surface_mean_map[key] = float(np.mean([m.surface_dice_mm[key] for m in matches]))

    penalized_sum = float(sum(m.dice for m in matches))
    both_empty = n_ref == 0 and n_pred == 0
    ref_only_empty = n_ref == 0 and n_pred > 0
    pred_only_empty = n_pred == 0 and n_ref > 0

    if both_empty:
        precision = 1.0
        recall = 1.0
        f1_score = 1.0
        penalized = 1.0
        findings.append(
            Finding(
                code="both_masks_empty",
                severity="info",
                message=(
                    "Both prediction and reference instance masks are empty; instance "
                    "metrics set to 1.0."
                ),
            )
        )
    elif ref_only_empty or pred_only_empty:
        precision = 0.0
        recall = 0.0
        f1_score = 0.0
        penalized = 0.0
        if ref_only_empty:
            findings.append(
                Finding(
                    code="reference_mask_empty",
                    severity="warning",
                    message=(
                        "Reference instance mask is empty while the prediction is non-empty; "
                        "instance metrics set to 0.0."
                    ),
                )
            )
        else:
            findings.append(
                Finding(
                    code="prediction_mask_empty",
                    severity="warning",
                    message=(
                        "Prediction instance mask is empty while the reference is non-empty; "
                        "instance metrics set to 0.0."
                    ),
                )
            )
    else:
        denom_prec = tp_total + fp_total
        denom_rec = tp_total + fn_total
        denom_f1 = 2 * tp_total + fp_total + fn_total
        match_denom = tp_total + fp_total + fn_total
        precision = (tp_total / denom_prec) if denom_prec > 0 else 0.0
        recall = (tp_total / denom_rec) if denom_rec > 0 else 0.0
        f1_score = (2 * tp_total / denom_f1) if denom_f1 > 0 else 0.0
        penalized = (penalized_sum / match_denom) if match_denom > 0 else 0.0

    ref_total_cc = float(ref_result.total_volume_cc)
    pred_total_cc = float(pred_result.total_volume_cc)
    volume_error_cc = pred_total_cc - ref_total_cc
    if ref_total_cc > 0.0:
        relative_volume_error: float | None = volume_error_cc / ref_total_cc
    elif pred_total_cc == 0.0:
        relative_volume_error = 0.0
    else:
        relative_volume_error = None

    return InstanceSegmentationResult(
        true_positives=tp_total,
        false_positives=fp_total,
        false_negatives=fn_total,
        reference_count=n_ref,
        prediction_count=n_pred,
        count_error=count_error,
        abs_count_error=abs(count_error),
        precision=float(precision),
        recall=float(recall),
        f1_score=float(f1_score),
        mean_matched_dice=mean_matched_dice,
        penalized_instance_dice=float(penalized),
        mean_matched_hd95_mm=mean_matched_hd95,
        mean_matched_surface_dice_mm=MappingProxyType(surface_mean_map),
        reference_total_volume_cc=ref_total_cc,
        prediction_total_volume_cc=pred_total_cc,
        total_volume_error_cc=float(volume_error_cc),
        relative_volume_error=relative_volume_error,
        merged_prediction_count=merged_prediction_count,
        split_reference_count=split_reference_count,
        matches=matches,
        unmatched_reference_ids=unmatched_reference_ids,
        unmatched_prediction_ids=unmatched_prediction_ids,
        size_stratified=MappingProxyType(size_stratified),
        findings=tuple(findings),
    )


def aggregate_cohort_instance_segmentation(
    case_results: Sequence[tuple[str, InstanceSegmentationResult]],
    *,
    patient_ids: Mapping[str, str] | Sequence[str] | None = None,
    n_bootstrap: int | None = None,
    ci_level: float = 0.95,
    seed: int = 0,
) -> CohortInstanceSegmentationResult:
    """Pool per-case instance segmentation results into micro cohort summaries.

    Optionally computes deterministic (patient-clustered when ``patient_ids`` is
    supplied) bootstrap percentile confidence intervals for micro-pooled
    ``f1_score`` and ``mean_penalized_instance_dice``.

    Parameters
    ----------
    case_results : Sequence[tuple[str, InstanceSegmentationResult]]
        Non-empty sequence of ``(case_id, result)`` pairs sharing identical
        ``size_bins_mm`` structure.
    patient_ids : Mapping[str, str] | Sequence[str] | None, optional
        Optional patient identifiers either as a mapping ``case_id -> patient_id``
        or as a sequence aligned with ``case_results``. When provided, reports
        ``n_patients`` and clusters bootstrap resampling by patient.
    n_bootstrap : int | None, optional
        Number of bootstrap replicates (``>= 10`` when specified). When ``None``,
        skips bootstrap if ``patient_ids`` is ``None`` (backward-compatible), or
        defaults to ``200`` patient-clustered replicates when ``patient_ids`` is
        provided.
    ci_level : float, optional
        Two-sided bootstrap confidence level strictly in ``(0, 1)``.
        Defaults to ``0.95``.
    seed : int, optional
        Non-negative deterministic PRNG seed for bootstrap resampling.
        Defaults to ``0``.

    Returns
    -------
    CohortInstanceSegmentationResult
        Micro-pooled precision/recall/F1, error summaries, pooled size bins,
        optional patient counts and bootstrap CIs, and findings.
    """
    n_boot_eff: int | None = None
    if n_bootstrap is not None:
        if (
            isinstance(n_bootstrap, bool | np.bool_)
            or type(n_bootstrap) is not int
            or n_bootstrap < 10
        ):
            raise ContractViolationError(
                f"n_bootstrap must be an integer >= 10, got {n_bootstrap!r}."
            )
        n_boot_eff = n_bootstrap
    if isinstance(seed, bool | np.bool_) or type(seed) is not int or seed < 0:
        raise ContractViolationError(f"seed must be a non-negative integer, got {seed!r}.")
    ci_val = _coerce_float(ci_level, "ci_level")
    if not (0.0 < ci_val < 1.0):
        raise ContractViolationError(f"ci_level must lie strictly in (0, 1), got {ci_level!r}.")

    items = list(case_results)
    if not items:
        raise InputError("case_results must contain at least one (case_id, result) pair.")

    parsed: list[tuple[str, InstanceSegmentationResult]] = []
    for entry in items:
        try:
            case_id, result = entry
        except (TypeError, ValueError) as exc:
            raise ContractViolationError(
                "Each case_results entry must be a (case_id, InstanceSegmentationResult) pair."
            ) from exc
        if type(case_id) is not str or not case_id.strip():
            raise ContractViolationError("case_results case_id must be a non-empty string.")
        if not isinstance(cast(Any, result), InstanceSegmentationResult):
            raise ContractViolationError(
                "case_results entries must contain InstanceSegmentationResult values."
            )
        parsed.append((case_id, result))

    n_cases = len(parsed)
    resolved_pids: list[str] | None = None
    n_patients: int | None = None
    if patient_ids is not None:
        if isinstance(patient_ids, Mapping):
            resolved_pids = []
            for case_id, _result in parsed:
                if case_id not in patient_ids:
                    raise InputError(f"patient_ids mapping is missing entry for case {case_id!r}.")
                pid = patient_ids[case_id]
                if type(pid) is not str or not pid.strip():
                    raise InputError(
                        f"patient_ids[{case_id!r}] must be a non-empty string, got {pid!r}."
                    )
                resolved_pids.append(pid.strip())
        elif isinstance(patient_ids, str | bytes | bytearray):
            raise InputError(
                "patient_ids must be a mapping or sequence of strings, not a scalar string/bytes."
            )
        elif isinstance(cast(Any, patient_ids), Sequence | np.ndarray):
            pid_seq = patient_ids.tolist() if isinstance(patient_ids, np.ndarray) else patient_ids
            if len(pid_seq) != n_cases:
                raise InputError(
                    f"patient_ids length ({len(pid_seq)}) must match case_results ({n_cases})."
                )
            resolved_pids = []
            for idx, pid in enumerate(pid_seq):
                if type(pid) is not str or not pid.strip():
                    raise InputError(f"patient_ids[{idx}] must be a non-empty string, got {pid!r}.")
                resolved_pids.append(pid.strip())
        else:
            raise InputError("patient_ids must be a Mapping[str, str], Sequence[str], or None.")
        n_patients = len(set(resolved_pids))
        if n_boot_eff is None:
            n_boot_eff = 200

    first_bins = tuple(parsed[0][1].size_stratified.items())
    bin_structure = [(label, metrics.min_mm, metrics.max_mm) for label, metrics in first_bins]
    for _case_id, result in parsed[1:]:
        other_structure = [
            (label, metrics.min_mm, metrics.max_mm)
            for label, metrics in result.size_stratified.items()
        ]
        if other_structure != bin_structure:
            raise InputError(
                "All case results must share identical size_bins_mm structure for pooling."
            )

    total_tp = sum(result.true_positives for _case_id, result in parsed)
    total_fp = sum(result.false_positives for _case_id, result in parsed)
    total_fn = sum(result.false_negatives for _case_id, result in parsed)
    all_empty = (total_tp + total_fp + total_fn) == 0
    if all_empty:
        precision = 1.0
        recall = 1.0
        f1_score = 1.0
    else:
        denom_prec = total_tp + total_fp
        denom_rec = total_tp + total_fn
        precision = (total_tp / denom_prec) if denom_prec > 0 else 0.0
        recall = (total_tp / denom_rec) if denom_rec > 0 else 0.0
        f1_score = 2 * total_tp / (2 * total_tp + total_fp + total_fn)

    pooled_bins: dict[str, SizeBinInstanceMetrics] = {}
    for label, template in first_bins:
        tp_bin = sum(result.size_stratified[label].true_positives for _c, result in parsed)
        fn_bin = sum(result.size_stratified[label].false_negatives for _c, result in parsed)
        fp_bin = sum(result.size_stratified[label].false_positives for _c, result in parsed)
        ref_bin_count = tp_bin + fn_bin
        sensitivity = (tp_bin / ref_bin_count) if ref_bin_count > 0 else 0.0
        pred_bin_count = tp_bin + fp_bin
        precision_bin = (tp_bin / pred_bin_count) if pred_bin_count > 0 else 0.0
        f1_denom = 2 * tp_bin + fp_bin + fn_bin
        f1_bin = (2 * tp_bin / f1_denom) if f1_denom > 0 else 0.0
        dice_sum = 0.0
        dice_n = 0
        for _case_id, result in parsed:
            bin_metrics = result.size_stratified[label]
            if bin_metrics.mean_matched_dice is not None and bin_metrics.true_positives > 0:
                dice_sum += bin_metrics.mean_matched_dice * bin_metrics.true_positives
                dice_n += bin_metrics.true_positives
        pooled_bins[label] = SizeBinInstanceMetrics(
            bin_label=label,
            min_mm=template.min_mm,
            max_mm=template.max_mm,
            reference_count=ref_bin_count,
            true_positives=tp_bin,
            false_negatives=fn_bin,
            false_positives=fp_bin,
            sensitivity=float(sensitivity),
            precision=float(precision_bin),
            f1_score=float(f1_bin),
            mean_matched_dice=(dice_sum / dice_n) if dice_n > 0 else None,
        )

    findings: list[Finding] = []
    total_ref = sum(result.reference_count for _case_id, result in parsed)
    total_pred = sum(result.prediction_count for _case_id, result in parsed)
    if total_ref == 0 and total_pred > 0:
        findings.append(
            Finding(
                code="cohort_reference_empty",
                severity="warning",
                message="Cohort reference instance total is zero while predictions are non-empty.",
            )
        )
    elif total_pred == 0 and total_ref > 0:
        findings.append(
            Finding(
                code="cohort_prediction_empty",
                severity="warning",
                message="Cohort prediction instance total is zero while references are non-empty.",
            )
        )

    f1_ci_low: float | None = None
    f1_ci_high: float | None = None
    dice_ci_low: float | None = None
    dice_ci_high: float | None = None
    if n_boot_eff is not None:
        cluster_indices, n_clusters, clustered = prepare_bootstrap_clusters(n_cases, resolved_pids)
        if n_clusters >= 2:
            tp_arr = np.array([r.true_positives for _c, r in parsed], dtype=np.float64)
            fp_arr = np.array([r.false_positives for _c, r in parsed], dtype=np.float64)
            fn_arr = np.array([r.false_negatives for _c, r in parsed], dtype=np.float64)
            pdice_arr = np.array([r.penalized_instance_dice for _c, r in parsed], dtype=np.float64)
            rng = np.random.default_rng(seed)
            boot_f1 = np.empty(n_boot_eff, dtype=np.float64)
            boot_pdice = np.empty(n_boot_eff, dtype=np.float64)
            for b_idx in range(n_boot_eff):
                idx = draw_bootstrap_indices(rng, cluster_indices, n_clusters, clustered)
                b_tp = float(np.sum(tp_arr[idx]))
                b_fp = float(np.sum(fp_arr[idx]))
                b_fn = float(np.sum(fn_arr[idx]))
                b_denom = 2.0 * b_tp + b_fp + b_fn
                boot_f1[b_idx] = 1.0 if b_denom == 0.0 else (2.0 * b_tp / b_denom)
                boot_pdice[b_idx] = float(np.mean(pdice_arr[idx]))
            alpha = 1.0 - ci_val
            low_pct = 100.0 * (alpha / 2.0)
            high_pct = 100.0 * (1.0 - alpha / 2.0)
            f1_ci_low = float(np.clip(np.percentile(boot_f1, low_pct), 0.0, 1.0))
            f1_ci_high = float(np.clip(np.percentile(boot_f1, high_pct), 0.0, 1.0))
            dice_ci_low = float(np.clip(np.percentile(boot_pdice, low_pct), 0.0, 1.0))
            dice_ci_high = float(np.clip(np.percentile(boot_pdice, high_pct), 0.0, 1.0))

    return CohortInstanceSegmentationResult(
        precision=float(precision),
        recall=float(recall),
        f1_score=float(f1_score),
        mean_false_positives_per_case=float(
            sum(result.false_positives for _c, result in parsed) / n_cases
        ),
        mean_abs_count_error=float(sum(abs(result.count_error) for _c, result in parsed) / n_cases),
        count_bias=float(sum(result.count_error for _c, result in parsed) / n_cases),
        total_volume_mae_cc=float(
            sum(abs(result.total_volume_error_cc) for _c, result in parsed) / n_cases
        ),
        total_volume_bias_cc=float(
            sum(result.total_volume_error_cc for _c, result in parsed) / n_cases
        ),
        mean_penalized_instance_dice=float(
            sum(result.penalized_instance_dice for _c, result in parsed) / n_cases
        ),
        size_stratified=MappingProxyType(pooled_bins),
        n_cases=n_cases,
        findings=tuple(findings),
        n_patients=n_patients,
        f1_score_ci_low=f1_ci_low,
        f1_score_ci_high=f1_ci_high,
        mean_penalized_instance_dice_ci_low=dice_ci_low,
        mean_penalized_instance_dice_ci_high=dice_ci_high,
    )
