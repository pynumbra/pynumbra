# SPDX-License-Identifier: Apache-2.0
"""Serializable PyNumbra Studio session state consuming core engine artifacts."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.analysis.ablation import ModalityAblationResult, run_modality_ablation
from pynumbra.analysis.channels import (
    ChannelAblationResult,
    ChannelDiagnosticsReport,
    diagnose_layer_channels,
    run_channel_ablation,
)
from pynumbra.analysis.comparison import CheckpointComparisonResult, compare_model_adapters
from pynumbra.analysis.contracts import AnalysisRequest, AnalysisResult
from pynumbra.analysis.discovery import FailureDiscoveryResult, discover_failure_modes
from pynumbra.analysis.representation import fit_reference_pca
from pynumbra.analysis.uncertainty import (
    CalibrationResult,
    RiskCoverageResult,
    calibration_metrics,
    risk_coverage_curve,
)
from pynumbra.artifacts.manifest import CaseManifest, write_json_atomic
from pynumbra.artifacts.run_manifest import RunManifest, build_run_manifest
from pynumbra.core.dvh import DVHResult, compute_dvh
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef, validate_identifier
from pynumbra.core.image import SpatialImage
from pynumbra.core.tabular import FeatureTable, MultimodalCase
from pynumbra.core.text import ClinicalDocument, EvidenceSpan, ExtractedClaim, ExtractionRecord
from pynumbra.errors import ContractViolationError, InputError, UnsupportedInputError
from pynumbra.evaluation.classification import (
    ClassificationCI,
    ClassificationCurves,
    ClassificationMetrics,
    bootstrap_classification_ci,
    compute_classification_curves,
    evaluate_classification,
)
from pynumbra.evaluation.cohort import CaseMetricRecord, CohortResult, aggregate_cohort_metrics
from pynumbra.evaluation.decision import DecisionCurveResult, decision_curve_analysis
from pynumbra.evaluation.dose import DoseEvaluationResult, evaluate_dose_prediction
from pynumbra.evaluation.external import ExternalValidationReport, evaluate_external_validation
from pynumbra.evaluation.extraction import ExtractionAuditResult, evaluate_structured_extraction
from pynumbra.evaluation.segmentation import build_error_map, evaluate_segmentation
from pynumbra.evaluation.survival import (
    CompetingRisksResult,
    KaplanMeierResult,
    SurvivalMetrics,
    compute_kaplan_meier,
    evaluate_competing_risks,
    evaluate_survival,
)
from pynumbra.models.callable import CallableModelAdapter
from pynumbra.models.contracts import ModelSpec, ModelTask, TargetSpec
from pynumbra.models.graph import ExecutedGraph, trace_executed_graph

__all__ = [
    "StudioCaseBundle",
    "StudioOverlay",
    "StudioSession",
    "build_demo_session",
]

PlaneName = Literal["axial", "coronal", "sagittal"]
OverlayKind = Literal["attribution", "uncertainty", "dose", "dose_diff", "generic"]
OverlayColormap = Literal["inferno", "viridis", "rdbu", "turbo"]

_VALID_OVERLAY_KINDS: frozenset[str] = frozenset(
    {"attribution", "uncertainty", "dose", "dose_diff", "generic"}
)
_VALID_COLORMAPS: frozenset[str] = frozenset({"inferno", "viridis", "rdbu", "turbo"})
_REF_MASK_KEY_RE = re.compile(r"^ref_mask__\d+$")
_DVH_TARGET_TOKENS: frozenset[str] = frozenset({"ptv", "gtv", "ctv", "itv", "target"})
_DVH_OAR_TOKENS: frozenset[str] = frozenset(
    {
        "oar",
        "cord",
        "spinal",
        "spinalcord",
        "brainstem",
        "parotid",
        "lung",
        "heart",
        "esophagus",
        "chiasm",
        "optic",
        "cochlea",
        "lens",
        "retina",
    }
)


def _select_dvh_reference_roi(dvh_keys: list[str] | tuple[str, ...]) -> str | None:
    """Return a single unambiguous target ROI key for DVH D95 annotation, or ``None``.

    Inspects the ROI portion after any ``<case_id>:`` prefix, excludes any ROI
    containing organ-at-risk tokens, and requires exactly one target match.
    """
    candidates: list[str] = []
    for key in sorted(dvh_keys):
        roi_part = key.split(":", 1)[1] if ":" in key else key
        raw_lower = roi_part.lower()
        tokens = {tok for tok in re.split(r"[^a-z0-9]+", raw_lower) if tok}
        if tokens & _DVH_OAR_TOKENS or any(
            sub in raw_lower for sub in ("spinalcord", "brainstem", "esophagus", "parotid")
        ):
            continue
        if tokens & _DVH_TARGET_TOKENS:
            candidates.append(key)
    return candidates[0] if len(candidates) == 1 else None


def _summarize_km_at_risk(
    km_payload: Mapping[str, Any] | None,
    *,
    max_exact_rows: int = 24,
    max_bins: int = 12,
) -> list[dict[str, Any]] | None:
    """Build display-ready KM at-risk rows that never drop events or censorings.

    Returns exact timepoint rows when ``len(at_risk_table) <= max_exact_rows``.
    For larger tables, aggregates contiguous non-overlapping intervals strictly
    in Python so summed ``n_events`` and ``n_censored`` reconcile exactly with
    the cohort totals.
    """
    if not isinstance(km_payload, Mapping):
        return None
    raw_rows = km_payload.get("at_risk_table")
    if not isinstance(raw_rows, list) or not raw_rows:
        return None
    rows = cast(list[dict[str, Any]], raw_rows)
    if len(rows) <= max_exact_rows:
        return [
            {
                "time": float(r["time"]),
                "time_end": float(r["time"]),
                "n_at_risk": int(r["n_at_risk"]),
                "n_events": int(r["n_events"]),
                "n_censored": int(r["n_censored"]),
                "is_binned": False,
            }
            for r in rows
        ]
    n_bins = min(max_bins, len(rows))
    out: list[dict[str, Any]] = []
    for b_idx in range(n_bins):
        start = (b_idx * len(rows)) // n_bins
        end = ((b_idx + 1) * len(rows)) // n_bins
        chunk = rows[start:end]
        out.append(
            {
                "time": float(chunk[0]["time"]),
                "time_end": float(chunk[-1]["time"]),
                "n_at_risk": int(chunk[0]["n_at_risk"]),
                "n_events": sum(int(r["n_events"]) for r in chunk),
                "n_censored": sum(int(r["n_censored"]) for r in chunk),
                "is_binned": True,
            }
        )
    return out


def _enrich_survival_endpoints(raw_endpoints: Any) -> dict[str, Any]:
    """Ensure each survival endpoint carries a non-truncating KM at-risk summary."""
    if not isinstance(raw_endpoints, Mapping):
        return {}
    enriched: dict[str, Any] = {}
    for ep_key, ep_val in cast(Mapping[str, Any], raw_endpoints).items():
        if isinstance(ep_val, Mapping):
            ep_copy = dict(cast(Mapping[str, Any], ep_val))
            if not ep_copy.get("kaplan_meier_at_risk_summary") and isinstance(
                ep_copy.get("kaplan_meier"), Mapping
            ):
                ep_copy["kaplan_meier_at_risk_summary"] = _summarize_km_at_risk(
                    cast(Mapping[str, Any], ep_copy["kaplan_meier"])
                )
            enriched[str(ep_key)] = ep_copy
        else:
            enriched[str(ep_key)] = ep_val
    return enriched


def _resolve_reference_mask(
    bundle: StudioCaseBundle,
    case_id: str,
    mask_key: str | None,
) -> tuple[str | None, SpatialImage | None]:
    """Resolve an optional reference mask selector against ``bundle``."""
    if mask_key is None or mask_key == "":
        return bundle.reference_mask_key, bundle.reference_mask
    if mask_key in bundle.reference_masks:
        return mask_key, bundle.reference_masks[mask_key]
    raise InputError(f"Unknown mask_key {mask_key!r} for case {case_id!r}.")


def _resolve_session_array_path(base_dir: Path, raw_array_file: Any) -> Path:
    """Validate and resolve a relative case array path strictly inside ``base_dir``."""
    if not isinstance(raw_array_file, str) or not raw_array_file.strip():
        raise ContractViolationError(
            "Studio session case entry 'array_file' must be a non-empty relative path string."
        )
    if "\x00" in raw_array_file:
        raise ContractViolationError(
            "Studio session case entry 'array_file' must not contain null bytes."
        )
    candidate_rel = Path(raw_array_file)
    if candidate_rel.is_absolute() or raw_array_file.startswith(("/", "\\")):
        raise InputError(
            f"Studio session 'array_file' must be relative, got absolute path {raw_array_file!r}."
        )
    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / candidate_rel).resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise InputError(
            f"Studio session 'array_file' escapes session directory: {raw_array_file!r}."
        )
    if not resolved_target.is_file():
        raise InputError(
            f"Studio session 'array_file' does not reference an existing file: {raw_array_file!r}."
        )
    return resolved_target


def _compute_initial_crosshair(
    image: SpatialImage,
    reference_mask: SpatialImage | None,
) -> dict[str, Any]:
    """Compute a deterministic initial (s, r, c) crosshair avoiding empty air padding."""
    arr = np.asarray(image.array)
    n_s, n_r, n_c = arr.shape
    unit = image.intensity_unit.strip().upper()
    # Count foreground slices using a strided 2D view for large CT/MR stacks.
    step_r = max(1, n_r // 64)
    step_c = max(1, n_c // 64)
    sub = np.asarray(arr[:, ::step_r, ::step_c], dtype=np.float64)
    finite_sub = np.isfinite(sub)
    n_sub_px = max(1, sub.shape[1] * sub.shape[2])
    min_fg_px = max(2, int(0.005 * n_sub_px))
    if unit == "HU":
        fg_sub = finite_sub & (sub > -900.0)
        fg_counts = np.count_nonzero(fg_sub, axis=(1, 2))
        fg_slices = np.flatnonzero(fg_counts >= min_fg_px)
        if fg_slices.size == 0:
            fg_slices = np.flatnonzero(fg_counts > 0)
        air_padded = int(n_s - fg_slices.size) if fg_slices.size > 0 else n_s
    else:
        valid = sub[finite_sub]
        if valid.size > 0:
            lo = float(np.percentile(valid, 5.0))
            hi = float(np.max(valid))
            thr = lo + 0.05 * (hi - lo) if hi > lo else lo
            fg_sub = finite_sub & (sub > thr) if hi > lo else finite_sub
            fg_counts = np.count_nonzero(fg_sub, axis=(1, 2))
            fg_slices = np.flatnonzero(fg_counts >= min_fg_px)
            if fg_slices.size == 0:
                fg_slices = np.flatnonzero(fg_counts > 0)
        else:
            fg_slices = np.empty(0, dtype=np.int64)
        # Count strictly constant/near-constant empty slices for non-HU padding note.
        s_ptp = np.ptp(np.where(finite_sub, sub, 0.0), axis=(1, 2))
        air_padded = int(np.count_nonzero(s_ptp <= 1e-6))

    if reference_mask is not None:
        m_arr = np.asarray(reference_mask.array, dtype=np.bool_)
        pts = np.argwhere(m_arr)
        if pts.size > 0:
            cs, cr, cc = np.mean(pts, axis=0)
            return {
                "s": int(np.clip(round(float(cs)), 0, n_s - 1)),
                "r": int(np.clip(round(float(cr)), 0, n_r - 1)),
                "c": int(np.clip(round(float(cc)), 0, n_c - 1)),
                "reason": "reference_mask_centroid",
                "air_padded_slices": max(0, air_padded),
            }

    if fg_slices.size > 0:
        med_s = int(fg_slices[fg_slices.size // 2])
        sl_2d = np.asarray(arr[med_s], dtype=np.float64)
        if unit == "HU":
            sl_fg = np.isfinite(sl_2d) & (sl_2d > -900.0)
        else:
            sl_fin = sl_2d[np.isfinite(sl_2d)]
            if sl_fin.size > 0:
                s_lo = float(np.percentile(sl_fin, 5.0))
                s_hi = float(np.max(sl_fin))
                s_thr = s_lo + 0.05 * (s_hi - s_lo) if s_hi > s_lo else s_lo
                sl_fg = np.isfinite(sl_2d) & (sl_2d > s_thr)
            else:
                sl_fg = np.zeros_like(sl_2d, dtype=np.bool_)
        sl_pts = np.argwhere(sl_fg)
        if sl_pts.size > 0:
            cr = int(np.clip(round(float(np.mean(sl_pts[:, 0]))), 0, n_r - 1))
            cc = int(np.clip(round(float(np.mean(sl_pts[:, 1]))), 0, n_c - 1))
        else:
            cr, cc = n_r // 2, n_c // 2
        return {
            "s": med_s,
            "r": cr,
            "c": cc,
            "reason": "foreground_midpoint",
            "air_padded_slices": max(0, air_padded),
        }

    return {
        "s": n_s // 2,
        "r": n_r // 2,
        "c": n_c // 2,
        "reason": "volume_center",
        "air_padded_slices": max(0, air_padded),
    }


def _downsample_2d(arr: np.ndarray, *, max_dim: int = 256) -> tuple[np.ndarray, int, int]:
    """Downsample each 2D axis independently so thin-slice MPR planes keep resolution."""
    stride_r = 1
    while arr.shape[0] // stride_r > max_dim:
        stride_r *= 2
    stride_c = 1
    while arr.shape[1] // stride_c > max_dim:
        stride_c *= 2
    if stride_r > 1 or stride_c > 1:
        return arr[::stride_r, ::stride_c], stride_r, stride_c
    return arr, 1, 1


def _extract_plane(arr3d: np.ndarray, plane: PlaneName, index: int) -> np.ndarray:
    if plane == "axial":
        return arr3d[index, :, :]
    if plane == "coronal":
        return arr3d[:, index, :]
    if plane == "sagittal":
        return arr3d[:, :, index]
    raise ContractViolationError(f"Unsupported slice plane {plane!r}.")


def _serialize_dvh(dvh: DVHResult, *, max_points: int = 120) -> dict[str, Any]:
    doses = np.asarray(dvh.dose_bins_gy, dtype=np.float64)
    vols = np.asarray(dvh.volume_fraction, dtype=np.float64) * 100.0
    if doses.size > max_points:
        idx = np.linspace(0, doses.size - 1, max_points, dtype=np.int64)
        doses = doses[idx]
        vols = vols[idx]
    out = dvh.to_dict()
    out["curve_dose_gy"] = np.round(doses, 4).tolist()
    out["curve_volume_pct"] = np.round(vols, 4).tolist()
    return out


@dataclass(frozen=True)
class StudioOverlay:
    """Named 3D scalar overlay paired with display colormap, unit, and provenance notes."""

    label: str
    image: SpatialImage
    kind: OverlayKind = "generic"
    colormap: OverlayColormap = "inferno"
    baseline_description: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        """Validate overlay label, kind, and colormap choices."""
        if not self.label.strip():
            raise ContractViolationError("StudioOverlay.label must be non-empty.")
        if self.kind not in _VALID_OVERLAY_KINDS:
            raise ContractViolationError(f"Unsupported StudioOverlay.kind {self.kind!r}.")
        if self.colormap not in _VALID_COLORMAPS:
            raise ContractViolationError(f"Unsupported StudioOverlay.colormap {self.colormap!r}.")

    def to_meta_dict(
        self,
        *,
        min_val: float | None = None,
        max_val: float | None = None,
    ) -> dict[str, Any]:
        """Serialize non-array metadata and min/max intensity range for Studio UI legends."""
        if min_val is None or max_val is None:
            arr = np.asarray(self.image.array)
            resolved_min = float(np.min(arr)) if min_val is None else float(min_val)
            resolved_max = float(np.max(arr)) if max_val is None else float(max_val)
        else:
            resolved_min = float(min_val)
            resolved_max = float(max_val)
        return {
            "label": self.label,
            "kind": self.kind,
            "colormap": self.colormap,
            "intensity_unit": self.image.intensity_unit,
            "min": resolved_min,
            "max": resolved_max,
            "baseline_description": self.baseline_description,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class StudioCaseBundle:
    """Single pseudonymous case payload displayed in PyNumbra Studio."""

    case_id: str
    image: SpatialImage
    reference_mask: SpatialImage | None = None
    prediction_mask: SpatialImage | None = None
    error_map: SpatialImage | None = None
    overlay_map: SpatialImage | None = None
    overlay_label: str = ""
    subgroup: str | None = None
    metrics: Mapping[str, float | None] = field(default_factory=lambda: MappingProxyType({}))
    overlays: Mapping[str, StudioOverlay] = field(default_factory=lambda: MappingProxyType({}))
    modalities_present: Mapping[str, bool] = field(default_factory=lambda: MappingProxyType({}))
    timepoint: str | None = None
    notes: str = ""
    reference_masks: Mapping[str, SpatialImage] = field(
        default_factory=lambda: MappingProxyType({})
    )
    reference_mask_key: str | None = None
    rtplan_summary: Mapping[str, Any] | None = None
    split: str | None = None
    patient_id: str | None = None

    def __post_init__(self) -> None:
        """Validate identifiers, geometry shapes, and freeze immutable containers."""
        validate_identifier("case_id", self.case_id)
        if self.patient_id is not None:
            if type(self.patient_id) is not str:
                raise ContractViolationError(
                    "StudioCaseBundle.patient_id must be a string or None."
                )
            validate_identifier("patient_id", self.patient_id)
        ref_shape = self.image.geometry.shape
        for label, extra in (
            ("reference_mask", self.reference_mask),
            ("prediction_mask", self.prediction_mask),
            ("error_map", self.error_map),
            ("overlay_map", self.overlay_map),
        ):
            if extra is not None and extra.geometry.shape != ref_shape:
                raise ContractViolationError(
                    f"StudioCaseBundle {label} shape {extra.geometry.shape} != image {ref_shape}."
                )

        ref_masks_map = dict(self.reference_masks)
        for m_key, m_img in ref_masks_map.items():
            if not m_key.strip():
                raise ContractViolationError(
                    "StudioCaseBundle reference_masks key must be a non-empty string."
                )
            if m_img.geometry.shape != ref_shape:
                raise ContractViolationError(
                    f"StudioCaseBundle reference_masks[{m_key!r}] shape "
                    f"{m_img.geometry.shape} != image {ref_shape}."
                )
        resolved_ref_mask = self.reference_mask
        resolved_ref_key = self.reference_mask_key
        if resolved_ref_mask is not None and not ref_masks_map:
            ref_masks_map["primary"] = resolved_ref_mask
            resolved_ref_key = "primary"
        elif resolved_ref_key is not None:
            if resolved_ref_key not in ref_masks_map:
                raise ContractViolationError(
                    f"StudioCaseBundle reference_mask_key {resolved_ref_key!r} is not present "
                    "in reference_masks."
                )
            if resolved_ref_mask is None:
                resolved_ref_mask = ref_masks_map[resolved_ref_key]
        elif ref_masks_map:
            if resolved_ref_mask is None:
                resolved_ref_key = sorted(ref_masks_map)[0]
                resolved_ref_mask = ref_masks_map[resolved_ref_key]
            else:
                for m_key in sorted(ref_masks_map):
                    if ref_masks_map[m_key] is resolved_ref_mask:
                        resolved_ref_key = m_key
                        break
                if resolved_ref_key is None:
                    for m_key in sorted(ref_masks_map):
                        if np.array_equal(ref_masks_map[m_key].array, resolved_ref_mask.array):
                            resolved_ref_key = m_key
                            break

        ov_map = dict(self.overlays)
        for key, ov in ov_map.items():
            if not key.strip():
                raise ContractViolationError("StudioCaseBundle overlay key must be non-empty.")
            if ov.image.geometry.shape != ref_shape:
                raise ContractViolationError(
                    f"StudioCaseBundle overlay {key!r} shape {ov.image.geometry.shape} "
                    f"!= image {ref_shape}."
                )
        if self.overlay_map is not None and not ov_map:
            ov_map["primary"] = StudioOverlay(
                label=self.overlay_label or self.overlay_map.intensity_unit or "Overlay",
                image=self.overlay_map,
            )

        object.__setattr__(self, "reference_mask", resolved_ref_mask)
        object.__setattr__(self, "reference_masks", MappingProxyType(ref_masks_map))
        object.__setattr__(self, "reference_mask_key", resolved_ref_key)
        object.__setattr__(self, "overlays", MappingProxyType(ov_map))
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))
        object.__setattr__(
            self,
            "modalities_present",
            MappingProxyType({str(k): bool(v) for k, v in self.modalities_present.items()}),
        )
        if self.rtplan_summary is not None:
            object.__setattr__(self, "rtplan_summary", MappingProxyType(dict(self.rtplan_summary)))

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize non-array case metadata and metrics for overview responses."""
        return {
            "case_id": self.case_id,
            "shape": list(self.image.geometry.shape),
            "spacing_mm": [float(x) for x in self.image.geometry.spacing],
            "coordinate_system": self.image.geometry.coordinate_system,
            "intensity_unit": self.image.intensity_unit,
            "subgroup": self.subgroup,
            "split": self.split,
            "patient_id": self.patient_id,
            "timepoint": self.timepoint,
            "notes": self.notes,
            "metrics": dict(self.metrics),
            "modalities_present": {k: bool(v) for k, v in sorted(self.modalities_present.items())},
            "has_reference_mask": self.reference_mask is not None,
            "available_reference_masks": sorted(self.reference_masks),
            "default_reference_mask_key": self.reference_mask_key,
            "has_prediction_mask": self.prediction_mask is not None,
            "has_error_map": self.error_map is not None,
            "has_overlay_map": bool(self.overlays) or self.overlay_map is not None,
            "overlay_label": self.overlay_label,
            "available_overlays": {k: ov.to_meta_dict() for k, ov in sorted(self.overlays.items())},
            "rtplan_summary": dict(self.rtplan_summary)
            if self.rtplan_summary is not None
            else None,
            "initial_crosshair": _compute_initial_crosshair(self.image, self.reference_mask),
        }


def _empty_bounds_cache() -> dict[tuple[str, str], tuple[float, float]]:
    return {}


@dataclass(frozen=True)
class StudioSession:
    """Read-only workspace bundle powering PyNumbra Studio HTTP endpoints and offline saves."""

    title: str
    cases: Mapping[str, StudioCaseBundle]
    cohort: CohortResult | None = None
    model_spec: ModelSpec | None = None
    executed_graph: ExecutedGraph | None = None
    channel_diagnostics: ChannelDiagnosticsReport | None = None
    channel_ablation: ChannelAblationResult | None = None
    checkpoint_comparison: CheckpointComparisonResult | None = None
    manifests: tuple[RunManifest, ...] = ()
    calibration: CalibrationResult | None = None
    risk_coverage: RiskCoverageResult | None = None
    dvh_curves: Mapping[str, DVHResult] = field(default_factory=lambda: MappingProxyType({}))
    dose_evaluation: DoseEvaluationResult | None = None
    classification: ClassificationMetrics | None = None
    classification_curves: ClassificationCurves | None = None
    classification_ci: ClassificationCI | None = None
    survival: SurvivalMetrics | None = None
    kaplan_meier: KaplanMeierResult | None = None
    competing_risks: CompetingRisksResult | None = None
    decision_curve: DecisionCurveResult | None = None
    external_validation: ExternalValidationReport | None = None
    occlusion_result: AnalysisResult | None = None
    attribution_result: AnalysisResult | None = None
    modality_ablation: ModalityAblationResult | None = None
    failure_discovery: FailureDiscoveryResult | None = None
    representation_points: tuple[Mapping[str, Any], ...] = ()
    extraction_audit: ExtractionAuditResult | None = None
    case_manifests: tuple[CaseManifest, ...] = ()
    is_synthetic_demo: bool = False
    modality_ablation_meta: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    tabular_cohort: Mapping[str, Any] | None = None
    stratified_km: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    survival_endpoints: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    site_survival: Mapping[str, Any] | None = None
    survival_dca: Mapping[str, Any] | None = None
    survival_recalibration: Mapping[str, Any] | None = None
    _cached_sections: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}), repr=False
    )
    _bounds_cache: dict[tuple[str, str], tuple[float, float]] = field(
        default_factory=_empty_bounds_cache, init=False, repr=False, compare=False
    )

    def _array_bounds(self, key: tuple[str, str], arr: NDArray[Any]) -> tuple[float, float]:
        cached = self._bounds_cache.get(key)
        if cached is not None:
            return cached
        bounds = (float(np.min(arr)), float(np.max(arr)))
        self._bounds_cache[key] = bounds
        return bounds

    def __post_init__(self) -> None:
        """Freeze session mappings and verify non-empty cases or tabular cohort data."""
        if not self.title.strip():
            raise ContractViolationError("StudioSession.title must be non-empty.")
        normalized_tabular: Mapping[str, Any] | None = None
        if self.tabular_cohort is not None:
            if not isinstance(cast(Any, self.tabular_cohort), Mapping):
                raise ContractViolationError(
                    "StudioSession.tabular_cohort must be a mapping or None."
                )
            normalized_tabular = MappingProxyType(dict(self.tabular_cohort))
        cached_tab = self._cached_sections.get("tabular_cohort")
        has_tabular = bool(normalized_tabular) or (
            isinstance(cached_tab, Mapping) and bool(cast(Mapping[str, Any], cached_tab))
        )
        if not self.cases and not has_tabular:
            raise InputError(
                "StudioSession must contain at least one StudioCaseBundle or a non-empty "
                "tabular_cohort payload."
            )
        object.__setattr__(self, "cases", MappingProxyType(dict(self.cases)))
        object.__setattr__(self, "dvh_curves", MappingProxyType(dict(self.dvh_curves)))
        object.__setattr__(
            self,
            "representation_points",
            tuple(dict(p) for p in self.representation_points),
        )
        object.__setattr__(self, "is_synthetic_demo", bool(self.is_synthetic_demo))
        object.__setattr__(
            self,
            "modality_ablation_meta",
            MappingProxyType(dict(self.modality_ablation_meta)),
        )
        object.__setattr__(self, "tabular_cohort", normalized_tabular)
        object.__setattr__(
            self,
            "stratified_km",
            MappingProxyType(dict(self.stratified_km)),
        )
        object.__setattr__(
            self,
            "survival_endpoints",
            MappingProxyType(dict(self.survival_endpoints)),
        )
        for field_name in ("site_survival", "survival_dca", "survival_recalibration"):
            raw_field = getattr(self, field_name)
            if raw_field is not None:
                if not isinstance(raw_field, Mapping):
                    raise ContractViolationError(
                        f"StudioSession.{field_name} must be a mapping or None."
                    )
                object.__setattr__(
                    self,
                    field_name,
                    MappingProxyType(dict(cast(Mapping[str, Any], raw_field))),
                )
        object.__setattr__(self, "_cached_sections", MappingProxyType(dict(self._cached_sections)))

    def tabular_payload(self) -> dict[str, Any] | None:
        """Return serialized tabular or multi-omic cohort payload, if present."""
        if self.tabular_cohort is not None:
            return dict(self.tabular_cohort)
        cached = self._cached_sections.get("tabular_cohort")
        return dict(cast(Mapping[str, Any], cached)) if isinstance(cached, Mapping) else None

    def cohort_payload(self) -> dict[str, Any] | None:
        """Return serialized cohort evaluation payload, if present."""
        if self.cohort is not None:
            return self.cohort.to_dict()
        return self._cached_sections.get("cohort")

    def model_spec_payload(self) -> dict[str, Any] | None:
        """Return serialized model contract metadata, if present."""
        if self.model_spec is not None:
            return self.model_spec.to_dict()
        return self._cached_sections.get("model_spec")

    def graph_payload(self) -> dict[str, Any] | None:
        """Return serialized executed graph payload with Mermaid text, if present."""
        if self.executed_graph is not None:
            out = self.executed_graph.to_dict()
            out["mermaid"] = self.executed_graph.to_mermaid()
            return out
        return self._cached_sections.get("executed_graph")

    def channels_payload(self) -> dict[str, Any]:
        """Return serialized channel diagnostics and ablation payloads."""
        diag = (
            self.channel_diagnostics.to_dict()
            if self.channel_diagnostics is not None
            else self._cached_sections.get("channel_diagnostics")
        )
        abl = (
            self.channel_ablation.to_dict()
            if self.channel_ablation is not None
            else self._cached_sections.get("channel_ablation")
        )
        return {"diagnostics": diag, "ablation": abl}

    def comparison_payload(self) -> dict[str, Any] | None:
        """Return serialized checkpoint comparison payload, if present."""
        if self.checkpoint_comparison is not None:
            return self.checkpoint_comparison.to_dict()
        return self._cached_sections.get("checkpoint_comparison")

    def analytics_payload(self) -> dict[str, Any]:
        """Return serialized calibration, risk-coverage, DVH, dose, classification & survival."""
        cached = self._cached_sections.get("analytics")
        cached_map = dict(cast(dict[str, Any], cached)) if isinstance(cached, dict) else {}
        raw_dvh_payload = (
            {k: _serialize_dvh(v) for k, v in sorted(self.dvh_curves.items())}
            if self.dvh_curves
            else cached_map.get("dvh_curves", {})
        )
        dvh_payload: dict[str, Any] = (
            cast(dict[str, Any], raw_dvh_payload) if isinstance(raw_dvh_payload, dict) else {}
        )
        dvh_ref_roi = _select_dvh_reference_roi(sorted(dvh_payload)) if dvh_payload else None
        km_payload = (
            self.kaplan_meier.to_dict()
            if self.kaplan_meier is not None
            else cached_map.get("kaplan_meier")
        )
        return {
            "calibration": (
                self.calibration.to_dict()
                if self.calibration is not None
                else cached_map.get("calibration")
            ),
            "risk_coverage": (
                self.risk_coverage.to_dict()
                if self.risk_coverage is not None
                else cached_map.get("risk_coverage")
            ),
            "dvh_curves": dvh_payload,
            "dvh_reference_roi": dvh_ref_roi,
            "dose_evaluation": (
                self.dose_evaluation.to_dict()
                if self.dose_evaluation is not None
                else cached_map.get("dose_evaluation")
            ),
            "classification": (
                self.classification.to_dict()
                if self.classification is not None
                else cached_map.get("classification")
            ),
            "classification_curves": (
                self.classification_curves.to_dict()
                if self.classification_curves is not None
                else cached_map.get("classification_curves")
            ),
            "classification_ci": (
                self.classification_ci.to_dict()
                if self.classification_ci is not None
                else cached_map.get("classification_ci")
            ),
            "survival": (
                self.survival.to_dict() if self.survival is not None else cached_map.get("survival")
            ),
            "kaplan_meier": km_payload,
            "kaplan_meier_at_risk_summary": _summarize_km_at_risk(km_payload),
            "stratified_km": (
                dict(self.stratified_km)
                if self.stratified_km
                else cached_map.get("stratified_km", {})
            ),
            "survival_endpoints": _enrich_survival_endpoints(
                self.survival_endpoints
                if self.survival_endpoints
                else cached_map.get("survival_endpoints", {})
            ),
            "site_survival": (
                dict(self.site_survival)
                if self.site_survival is not None
                else cached_map.get("site_survival")
            ),
            "survival_dca": (
                dict(self.survival_dca)
                if self.survival_dca is not None
                else cached_map.get("survival_dca")
            ),
            "survival_recalibration": (
                dict(self.survival_recalibration)
                if self.survival_recalibration is not None
                else cached_map.get("survival_recalibration")
            ),
            "competing_risks": (
                self.competing_risks.to_dict()
                if self.competing_risks is not None
                else cached_map.get("competing_risks")
            ),
            "decision_curve": (
                self.decision_curve.to_dict()
                if self.decision_curve is not None
                else cached_map.get("decision_curve")
            ),
            "external_validation": (
                self.external_validation.to_dict()
                if self.external_validation is not None
                else cached_map.get("external_validation")
            ),
        }

    def interventions_payload(self) -> dict[str, Any]:
        """Return serialized attribution, occlusion, and multi-modal ablation payloads."""
        cached = self._cached_sections.get("interventions")
        cached_map = dict(cast(dict[str, Any], cached)) if isinstance(cached, dict) else {}
        mod_meta = (
            dict(self.modality_ablation_meta)
            if self.modality_ablation_meta
            else cached_map.get("modality_ablation_meta")
        )
        return {
            "occlusion": (
                self.occlusion_result.to_summary_dict()
                if self.occlusion_result is not None
                else cached_map.get("occlusion")
            ),
            "attribution": (
                self.attribution_result.to_summary_dict()
                if self.attribution_result is not None
                else cached_map.get("attribution")
            ),
            "modality_ablation": (
                self.modality_ablation.to_dict()
                if self.modality_ablation is not None
                else cached_map.get("modality_ablation")
            ),
            "modality_ablation_meta": mod_meta,
        }

    def discovery_payload(self) -> dict[str, Any]:
        """Return failure discovery, PCA representation points, and modality coverage matrix."""
        cached = self._cached_sections.get("discovery")
        cached_map = dict(cast(dict[str, Any], cached)) if isinstance(cached, dict) else {}
        mod_keys = sorted({m for bundle in self.cases.values() for m in bundle.modalities_present})
        mod_matrix = [
            {
                "case_id": cid,
                "subgroup": self.cases[cid].subgroup,
                "modalities": {
                    m: self.cases[cid].modalities_present.get(m, False) for m in mod_keys
                },
            }
            for cid in sorted(self.cases)
        ]
        return {
            "failure_discovery": (
                self.failure_discovery.to_dict()
                if self.failure_discovery is not None
                else cached_map.get("failure_discovery")
            ),
            "representation_points": (
                list(self.representation_points)
                if self.representation_points
                else cached_map.get("representation_points", [])
            ),
            "modality_columns": mod_keys,
            "modality_matrix": mod_matrix,
        }

    def nlp_payload(self) -> dict[str, Any] | None:
        """Return clinical NLP extraction audit summary without emitting raw patient text."""
        if self.extraction_audit is not None:
            return self.extraction_audit.to_dict()
        return self._cached_sections.get("extraction_audit")

    def manifests_payload(self) -> list[dict[str, Any]]:
        """Return serialized reproducible run manifests."""
        if self.manifests:
            return [m.to_dict() for m in self.manifests]
        cached = self._cached_sections.get("manifests")
        return list(cast(list[dict[str, Any]], cached)) if isinstance(cached, list) else []

    def case_manifests_payload(self) -> list[dict[str, Any]]:
        """Return serialized identifier-free case manifests."""
        if self.case_manifests:
            return [m.to_dict() for m in self.case_manifests]
        cached = self._cached_sections.get("case_manifests")
        return list(cast(list[dict[str, Any]], cached)) if isinstance(cached, list) else []

    def full_export_dict(self) -> dict[str, Any]:
        """Return complete non-array JSON bundle suitable for reproducible archival export."""
        return {
            "schema": "pynumbra.studio_export",
            "schema_version": "2.0",
            "overview": self.overview_dict(),
            "cohort": self.cohort_payload(),
            "executed_graph": self.graph_payload(),
            "channels": self.channels_payload(),
            "checkpoint_comparison": self.comparison_payload(),
            "analytics": self.analytics_payload(),
            "interventions": self.interventions_payload(),
            "discovery": self.discovery_payload(),
            "extraction_audit": self.nlp_payload(),
            "tabular_cohort": self.tabular_payload(),
            "run_manifests": self.manifests_payload(),
            "case_manifests": self.case_manifests_payload(),
        }

    def overview_dict(self) -> dict[str, Any]:
        """Return workspace summary consumed by the Studio navigation header and tabs."""
        analytics = self.analytics_payload()
        interventions = self.interventions_payload()
        discovery = self.discovery_payload()
        tabular = self.tabular_payload()
        has_imaging = bool(self.cases)
        has_tabular = tabular is not None
        if has_imaging and has_tabular:
            session_mode = "imaging_tabular"
        elif has_imaging:
            session_mode = "imaging"
        elif has_tabular:
            session_mode = "tabular"
        else:
            session_mode = "empty"
        raw_tab_n: Any = tabular.get("n_samples", 0) if isinstance(tabular, Mapping) else 0
        n_tabular_samples = (
            int(raw_tab_n) if isinstance(raw_tab_n, int) and not isinstance(raw_tab_n, bool) else 0
        )
        return {
            "title": self.title,
            "is_synthetic_demo": bool(self.is_synthetic_demo),
            "session_mode": session_mode,
            "has_imaging": has_imaging,
            "n_cases": len(self.cases),
            "has_tabular": has_tabular,
            "n_tabular_samples": n_tabular_samples,
            "cases": [self.cases[cid].to_summary_dict() for cid in sorted(self.cases)],
            "model_spec": self.model_spec_payload(),
            "has_cohort": self.cohort_payload() is not None,
            "has_graph": self.graph_payload() is not None,
            "has_channels": any(v is not None for v in self.channels_payload().values()),
            "has_comparison": self.comparison_payload() is not None,
            "has_analytics": any(bool(v) for v in analytics.values()),
            "has_interventions": any(
                interventions.get(k) is not None
                for k in ("occlusion", "attribution", "modality_ablation")
            ),
            "has_discovery": (
                discovery.get("failure_discovery") is not None
                or bool(discovery.get("representation_points"))
                or bool(discovery.get("modality_columns"))
            ),
            "has_nlp": self.nlp_payload() is not None,
            "n_manifests": len(self.manifests_payload()),
            "n_case_manifests": len(self.case_manifests_payload()),
        }

    def slice_payload(
        self,
        case_id: str,
        *,
        plane: PlaneName = "axial",
        index: int | None = None,
        overlay_key: str | None = None,
        mask_key: str | None = None,
    ) -> dict[str, Any]:
        """Extract one 2D orthogonal slice with aligned contours, error map, and overlay."""
        if case_id not in self.cases:
            raise InputError(f"Unknown case_id {case_id!r}.")
        bundle = self.cases[case_id]
        selected_mask_key, selected_mask = _resolve_reference_mask(bundle, case_id, mask_key)
        axis_map = {"axial": 0, "coronal": 1, "sagittal": 2}
        if plane not in axis_map:
            raise InputError(f"Unsupported plane {plane!r}; choose axial, coronal, or sagittal.")
        axis = axis_map[plane]
        dim_size = bundle.image.geometry.shape[axis]
        k = dim_size // 2 if index is None else index
        if not (0 <= k < dim_size):
            raise InputError(f"Slice index {k} out of bounds [0, {dim_size}) for plane {plane!r}.")

        raw_2d = _extract_plane(bundle.image.array, plane, k)
        img_2d, stride_r, stride_c = _downsample_2d(raw_2d)
        img_rounded = np.round(img_2d.astype(np.float64), 3).tolist()
        v_min, v_max = self._array_bounds((case_id, "__image__"), bundle.image.array)

        def _opt_2d(sp: SpatialImage | None, *, integer: bool = False) -> list[list[Any]] | None:
            if sp is None:
                return None
            sl = _extract_plane(sp.array, plane, k)
            if stride_r > 1 or stride_c > 1:
                sl = sl[::stride_r, ::stride_c]
            if integer:
                return sl.astype(np.int64).tolist()
            return np.round(sl.astype(np.float64), 4).tolist()

        sp_3 = bundle.image.geometry.spacing
        if plane == "axial":
            row_mm, col_mm = float(sp_3[1]), float(sp_3[2])
        elif plane == "coronal":
            row_mm, col_mm = float(sp_3[0]), float(sp_3[2])
        else:
            row_mm, col_mm = float(sp_3[0]), float(sp_3[1])

        eff_row_mm = row_mm * stride_r
        eff_col_mm = col_mm * stride_c
        px_aspect = float(eff_row_mm / eff_col_mm)
        physical_height_mm = float(raw_2d.shape[0] * row_mm)
        physical_width_mm = float(raw_2d.shape[1] * col_mm)
        flip_vertical = bool(
            plane in {"coronal", "sagittal"} and float(bundle.image.geometry.affine[2, 0]) > 0.0
        )

        selected_key: str | None = None
        selected_overlay: StudioOverlay | None = None
        ov_img: SpatialImage | None = None
        if overlay_key != "none":
            if overlay_key is not None and overlay_key != "":
                if overlay_key in bundle.overlays:
                    selected_key = overlay_key
                    selected_overlay = bundle.overlays[overlay_key]
                elif overlay_key == "primary" and bundle.overlay_map is not None:
                    selected_key = "primary"
                    selected_overlay = StudioOverlay(
                        label=bundle.overlay_label
                        or bundle.overlay_map.intensity_unit
                        or "Overlay",
                        image=bundle.overlay_map,
                    )
                else:
                    raise InputError(f"Unknown overlay_key {overlay_key!r} for case {case_id!r}.")
            elif bundle.overlays:
                selected_key = sorted(bundle.overlays)[0]
                selected_overlay = bundle.overlays[selected_key]

            ov_img = selected_overlay.image if selected_overlay is not None else bundle.overlay_map

        if ov_img is not None:
            ov_min, ov_max = self._array_bounds(
                (case_id, f"ov:{selected_key or '__primary__'}"),
                ov_img.array,
            )
        else:
            ov_min, ov_max = None, None
        ov_meta = (
            selected_overlay.to_meta_dict(min_val=ov_min, max_val=ov_max)
            if selected_overlay is not None
            else None
        )
        overlay_2d = _opt_2d(ov_img)
        ov_label = (
            selected_overlay.label if selected_overlay is not None else (bundle.overlay_label or "")
        )

        return {
            "case_id": case_id,
            "plane": plane,
            "index": k,
            "max_index": dim_size - 1,
            "stride": stride_r,
            "stride_r": stride_r,
            "stride_c": stride_c,
            "shape_3d": list(bundle.image.geometry.shape),
            "spacing_mm": [float(x) for x in sp_3],
            "height": int(img_2d.shape[0]),
            "width": int(img_2d.shape[1]),
            "pixel_aspect": px_aspect,
            "physical_height_mm": round(physical_height_mm, 1),
            "physical_width_mm": round(physical_width_mm, 1),
            "flip_vertical": flip_vertical,
            "intensity_unit": bundle.image.intensity_unit,
            "volume_min": v_min,
            "volume_max": v_max,
            "image": img_rounded,
            "reference_mask": _opt_2d(selected_mask, integer=True),
            "reference_mask_key": selected_mask_key,
            "prediction_mask": _opt_2d(bundle.prediction_mask, integer=True),
            "error_map": _opt_2d(bundle.error_map, integer=True),
            "overlay_key": selected_key,
            "overlay_meta": ov_meta,
            "overlay_map": overlay_2d,
            "overlay_label": ov_label,
            "overlay_min": ov_min,
            "overlay_max": ov_max,
        }

    def voxel_payload(
        self,
        case_id: str,
        *,
        s: int,
        r: int,
        c: int,
        mask_key: str | None = None,
    ) -> dict[str, Any]:
        """Return exact physical LPS coordinates, CT value, masks, and overlays at ``(s, r, c)``."""
        if case_id not in self.cases:
            raise InputError(f"Unknown case_id {case_id!r}.")
        bundle = self.cases[case_id]
        selected_mask_key, selected_mask = _resolve_reference_mask(bundle, case_id, mask_key)
        shape = bundle.image.geometry.shape
        if not (0 <= s < shape[0] and 0 <= r < shape[1] and 0 <= c < shape[2]):
            raise InputError(f"Voxel index ({s}, {r}, {c}) out of bounds for shape {shape}.")
        lps = bundle.image.geometry.index_to_world([s, r, c])
        overlays_at_voxel = {
            key: {
                "value": float(ov.image.array[s, r, c]),
                "unit": ov.image.intensity_unit,
                "label": ov.label,
            }
            for key, ov in sorted(bundle.overlays.items())
        }
        return {
            "case_id": case_id,
            "voxel_index": [int(s), int(r), int(c)],
            "lps_mm": [round(float(x), 3) for x in lps],
            "coordinate_system": bundle.image.geometry.coordinate_system,
            "intensity": float(bundle.image.array[s, r, c]),
            "intensity_unit": bundle.image.intensity_unit,
            "reference_mask_key": selected_mask_key,
            "in_reference_mask": (
                bool(selected_mask.array[s, r, c]) if selected_mask is not None else None
            ),
            "in_prediction_mask": (
                bool(bundle.prediction_mask.array[s, r, c])
                if bundle.prediction_mask is not None
                else None
            ),
            "error_code": (
                int(bundle.error_map.array[s, r, c]) if bundle.error_map is not None else None
            ),
            "overlays": overlays_at_voxel,
        }

    def save(self, directory: str | Path) -> Path:
        """Persist session metadata and compressed numeric case arrays cleanly to disk."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.cases:
            arrays_dir = out_dir / "cases"
            arrays_dir.mkdir(exist_ok=True)

        case_entries: list[dict[str, Any]] = []
        for cid in sorted(self.cases):
            b = self.cases[cid]
            arr_file = f"cases/{cid}.npz"
            npz_kwargs: dict[str, Any] = {"image": np.asarray(b.image.array, dtype=np.float32)}
            if b.reference_mask is not None:
                npz_kwargs["reference_mask"] = np.asarray(b.reference_mask.array, dtype=np.uint8)
            if b.prediction_mask is not None:
                npz_kwargs["prediction_mask"] = np.asarray(b.prediction_mask.array, dtype=np.uint8)
            if b.error_map is not None:
                npz_kwargs["error_map"] = np.asarray(b.error_map.array, dtype=np.uint8)
            if b.overlay_map is not None:
                npz_kwargs["overlay_map"] = np.asarray(b.overlay_map.array, dtype=np.float32)

            ov_meta_entries: dict[str, dict[str, Any]] = {}
            for ov_key, ov in sorted(b.overlays.items()):
                npz_kwargs[f"overlay__{ov_key}"] = np.asarray(ov.image.array, dtype=np.float32)
                ov_meta_entries[ov_key] = ov.to_meta_dict()

            ref_masks_meta: list[dict[str, str]] = []
            for m_idx, (mask_name, mask_img) in enumerate(sorted(b.reference_masks.items())):
                mask_arr_key = f"ref_mask__{m_idx}"
                npz_kwargs[mask_arr_key] = np.asarray(mask_img.array, dtype=np.uint8)
                ref_masks_meta.append(
                    {
                        "name": mask_name,
                        "array_key": mask_arr_key,
                        "intensity_unit": mask_img.intensity_unit,
                    }
                )

            target_npz = out_dir / arr_file
            tmp_npz: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=target_npz.parent,
                    prefix=f".{target_npz.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    tmp_npz = Path(handle.name)
                    np.savez_compressed(handle, **npz_kwargs)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_npz, target_npz)
            except Exception:
                if tmp_npz is not None and tmp_npz.exists():
                    tmp_npz.unlink(missing_ok=True)
                raise
            case_entries.append(
                {
                    **b.to_summary_dict(),
                    "axes": list(b.image.geometry.axes),
                    "affine": b.image.geometry.affine.tolist(),
                    "overlay_unit": b.overlay_map.intensity_unit
                    if b.overlay_map
                    else "attribution",
                    "overlays_meta": ov_meta_entries,
                    "reference_masks_meta": ref_masks_meta,
                    "array_file": arr_file,
                }
            )

        payload = {
            "schema": "pynumbra.studio_session",
            "schema_version": "2.0",
            "title": self.title,
            "cases": case_entries,
            "cohort": self.cohort_payload(),
            "model_spec": self.model_spec_payload(),
            "executed_graph": self.graph_payload(),
            "channel_diagnostics": self.channels_payload()["diagnostics"],
            "channel_ablation": self.channels_payload()["ablation"],
            "checkpoint_comparison": self.comparison_payload(),
            "analytics": self.analytics_payload(),
            "interventions": self.interventions_payload(),
            "discovery": self.discovery_payload(),
            "extraction_audit": self.nlp_payload(),
            "tabular_cohort": self.tabular_payload(),
            "manifests": self.manifests_payload(),
            "case_manifests": self.case_manifests_payload(),
            "is_synthetic_demo": bool(self.is_synthetic_demo),
            "modality_ablation_meta": (
                dict(self.modality_ablation_meta)
                if self.modality_ablation_meta
                else self.interventions_payload().get("modality_ablation_meta")
            ),
        }
        session_path = out_dir / "session.json"
        write_json_atomic(
            json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
            + "\n",
            session_path,
            overwrite=True,
        )
        return session_path

    @classmethod
    def load(cls, directory: str | Path) -> StudioSession:
        """Reload a persisted PyNumbra Studio bundle from ``directory``."""
        root = Path(directory)
        session_file = root / "session.json" if root.is_dir() else root
        base_dir = session_file.parent
        raw_obj: Any = json.loads(session_file.read_text(encoding="utf-8"))
        if not isinstance(raw_obj, dict):
            raise ContractViolationError("Studio session JSON root must be an object.")
        raw: dict[str, Any] = cast(dict[str, Any], raw_obj)
        raw_schema = raw.get("schema")
        if raw_schema != "pynumbra.studio_session":
            raise ContractViolationError(
                f"Unexpected Studio session schema {raw_schema!r}; "
                "expected 'pynumbra.studio_session'."
            )
        raw_version = raw.get("schema_version")
        if raw_version not in {"1.0", "2.0"}:
            raise UnsupportedInputError(
                f"Unsupported Studio session schema_version {raw_version!r}; "
                "supported versions are '1.0' and '2.0'."
            )

        cases: dict[str, StudioCaseBundle] = {}
        for item in raw["cases"]:
            shape_list = [int(x) for x in item["shape"]]
            if len(shape_list) != 3:
                raise ContractViolationError(
                    f"Expected 3D shape in Studio session, got {shape_list}."
                )
            raw_axes: Any = item.get("axes")
            if raw_axes is None:
                axes_tuple: tuple[str, str, str] = ("slice", "row", "column")
            elif isinstance(raw_axes, list | tuple):
                axes_list = list(cast(list[Any], raw_axes))
                if len(axes_list) != 3 or not all(
                    isinstance(ax, str) and ax.strip() for ax in axes_list
                ):
                    raise ContractViolationError(
                        f"Studio session 'axes' must be a 3-element sequence of non-empty strings, "
                        f"got {raw_axes!r}."
                    )
                axes_tuple = (str(axes_list[0]), str(axes_list[1]), str(axes_list[2]))
            else:
                raise ContractViolationError(
                    f"Studio session 'axes' must be a 3-element sequence of non-empty strings, "
                    f"got {raw_axes!r}."
                )
            geom = SpatialGeometry(
                shape=(shape_list[0], shape_list[1], shape_list[2]),
                affine=np.asarray(item["affine"], dtype=np.float64),
                axes=axes_tuple,
                coordinate_system=item["coordinate_system"],
            )
            array_path = _resolve_session_array_path(base_dir, item.get("array_file"))
            with np.load(array_path, allow_pickle=False) as npz:
                img = SpatialImage(
                    array=np.asarray(npz["image"], dtype=np.float32),
                    geometry=geom,
                    intensity_unit=item["intensity_unit"],
                )
                ref_m = (
                    SpatialImage(
                        array=np.asarray(npz["reference_mask"], dtype=np.bool_),
                        geometry=geom,
                        intensity_unit="mask",
                    )
                    if "reference_mask" in npz
                    else None
                )
                pred_m = (
                    SpatialImage(
                        array=np.asarray(npz["prediction_mask"], dtype=np.bool_),
                        geometry=geom,
                        intensity_unit="mask",
                    )
                    if "prediction_mask" in npz
                    else None
                )
                err_m = (
                    SpatialImage(
                        array=np.asarray(npz["error_map"], dtype=np.uint8),
                        geometry=geom,
                        intensity_unit="error_code",
                    )
                    if "error_map" in npz
                    else None
                )
                ov_m = (
                    SpatialImage(
                        array=np.asarray(npz["overlay_map"], dtype=np.float32),
                        geometry=geom,
                        intensity_unit=item.get("overlay_unit", "attribution"),
                    )
                    if "overlay_map" in npz
                    else None
                )
                overlays_loaded: dict[str, StudioOverlay] = {}
                for ov_key, meta in item.get("overlays_meta", {}).items():
                    arr_key = f"overlay__{ov_key}"
                    if arr_key in npz:
                        overlays_loaded[ov_key] = StudioOverlay(
                            label=str(meta["label"]),
                            image=SpatialImage(
                                array=np.asarray(npz[arr_key], dtype=np.float32),
                                geometry=geom,
                                intensity_unit=str(meta.get("intensity_unit", "score")),
                            ),
                            kind=cast(OverlayKind, meta.get("kind", "generic")),
                            colormap=cast(OverlayColormap, meta.get("colormap", "inferno")),
                            baseline_description=str(meta.get("baseline_description", "")),
                            notes=str(meta.get("notes", "")),
                        )

                ref_masks_loaded: dict[str, SpatialImage] = {}
                raw_rm_meta = item.get("reference_masks_meta")
                if raw_rm_meta is not None:
                    if not isinstance(raw_rm_meta, list):
                        raise ContractViolationError(
                            "Studio session 'reference_masks_meta' must be a list."
                        )
                    for rm_entry in cast(list[Any], raw_rm_meta):
                        if not isinstance(rm_entry, dict):
                            raise ContractViolationError(
                                "Each 'reference_masks_meta' entry must be a JSON object."
                            )
                        rm_dict = cast(dict[str, Any], rm_entry)
                        rm_name = rm_dict.get("name")
                        rm_arr_key = rm_dict.get("array_key")
                        if not isinstance(rm_name, str) or not rm_name.strip():
                            raise ContractViolationError(
                                "Each 'reference_masks_meta' entry must have a non-empty 'name'."
                            )
                        if (
                            not isinstance(rm_arr_key, str)
                            or _REF_MASK_KEY_RE.match(rm_arr_key) is None
                        ):
                            raise ContractViolationError(
                                "Invalid 'reference_masks_meta' array_key "
                                f"{rm_arr_key!r}; expected 'ref_mask__<index>'."
                            )
                        if rm_name in ref_masks_loaded:
                            raise ContractViolationError(
                                f"Duplicate reference mask name {rm_name!r} in session."
                            )
                        if rm_arr_key in npz:
                            ref_masks_loaded[rm_name] = SpatialImage(
                                array=np.asarray(npz[rm_arr_key], dtype=np.bool_),
                                geometry=geom,
                                intensity_unit=str(rm_dict.get("intensity_unit", "mask")),
                            )

            raw_default_mask_key = item.get("default_reference_mask_key")
            default_mask_key = (
                raw_default_mask_key
                if isinstance(raw_default_mask_key, str)
                and raw_default_mask_key in ref_masks_loaded
                else None
            )
            raw_rtplan = item.get("rtplan_summary")
            rtplan_loaded = (
                dict(cast(Mapping[str, Any], raw_rtplan))
                if isinstance(raw_rtplan, Mapping)
                else None
            )
            raw_split = item.get("split")
            split_loaded = str(raw_split) if isinstance(raw_split, str) and raw_split else None
            raw_pid = item.get("patient_id")
            if raw_pid is None:
                pid_loaded: str | None = None
            elif isinstance(raw_pid, str):
                pid_loaded = validate_identifier("patient_id", raw_pid)
            else:
                raise ContractViolationError(
                    "Studio session case entry 'patient_id' must be a string or null."
                )
            cases[item["case_id"]] = StudioCaseBundle(
                case_id=item["case_id"],
                image=img,
                reference_mask=ref_m,
                reference_masks=ref_masks_loaded,
                reference_mask_key=default_mask_key,
                prediction_mask=pred_m,
                error_map=err_m,
                overlay_map=ov_m,
                overlay_label=item.get("overlay_label", ""),
                subgroup=item.get("subgroup"),
                metrics=item.get("metrics", {}),
                overlays=overlays_loaded,
                modalities_present=item.get("modalities_present", {}),
                timepoint=item.get("timepoint"),
                notes=item.get("notes", ""),
                rtplan_summary=rtplan_loaded,
                split=split_loaded,
                patient_id=pid_loaded,
            )

        cached = {
            k: raw.get(k)
            for k in (
                "cohort",
                "model_spec",
                "executed_graph",
                "channel_diagnostics",
                "channel_ablation",
                "checkpoint_comparison",
                "analytics",
                "interventions",
                "discovery",
                "extraction_audit",
                "manifests",
                "case_manifests",
            )
            if raw.get(k) is not None
        }
        raw_is_demo = raw.get("is_synthetic_demo", False)
        if not isinstance(raw_is_demo, bool):
            raise ContractViolationError(
                "Studio session 'is_synthetic_demo' must be a boolean when present."
            )
        is_synthetic_demo = raw_is_demo
        raw_mod_meta = raw.get("modality_ablation_meta")
        if raw_mod_meta is None:
            interventions_raw = raw.get("interventions")
            if isinstance(interventions_raw, Mapping):
                raw_mod_meta = cast(Mapping[str, Any], interventions_raw).get(
                    "modality_ablation_meta"
                )
        if raw_mod_meta is None:
            mod_meta: dict[str, Any] = {}
        elif isinstance(raw_mod_meta, Mapping):
            mod_meta = dict(cast(Mapping[str, Any], raw_mod_meta))
        else:
            raise ContractViolationError(
                "Studio session 'modality_ablation_meta' must be a JSON object or null."
            )
        raw_tabular = raw.get("tabular_cohort")
        if raw_tabular is None:
            tabular_loaded: dict[str, Any] | None = None
        elif isinstance(raw_tabular, Mapping):
            tabular_loaded = dict(cast(Mapping[str, Any], raw_tabular))
        else:
            raise ContractViolationError(
                "Studio session 'tabular_cohort' must be a JSON object or null."
            )
        return cls(
            title=raw["title"],
            cases=cases,
            is_synthetic_demo=is_synthetic_demo,
            modality_ablation_meta=mod_meta,
            tabular_cohort=tabular_loaded,
            _cached_sections=cached,
        )


def build_demo_session() -> StudioSession:
    """Construct a deterministic offline multi-pillar demo session for PyNumbra Studio."""
    rng = np.random.default_rng(2026)
    shape = (20, 64, 64)
    affine = np.diag([3.0, 2.0, 2.0, 1.0])
    geom = SpatialGeometry(shape=shape, affine=affine, coordinate_system="LPS")
    zz, yy, xx = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )

    cases: dict[str, StudioCaseBundle] = {}
    cohort_recs: list[CaseMetricRecord] = []
    # (case_id, patient_id, subgroup, shift_x, radius, shift_z, has_rna, embed_offset, notes)
    specs = [
        ("DEMO_01", "pat_01", "scanner_a", 0.0, 4.5, 0.0, True, 0.0, "High agreement reference"),
        ("DEMO_02", "pat_02", "scanner_a", 0.5, 4.4, 0.4, True, 0.2, "Minor superior offset"),
        ("DEMO_03", "pat_03", "scanner_b", 2.2, 3.5, -1.2, False, 3.1, "Boundary shift failure"),
        ("DEMO_04", "pat_04", "scanner_b", 0.2, 4.2, 0.3, True, 0.3, "Matched scanner_b baseline"),
        ("DEMO_05", "pat_05", "scanner_b", 2.6, 3.2, 1.1, False, 3.4, "Low overlap + missing RNA"),
        ("DEMO_06", "pat_06", "scanner_a", 0.3, 4.5, -0.2, True, 0.1, "Typical scanner_a case"),
    ]

    embeddings_rows: list[list[float]] = []
    error_scores: list[float] = []
    subgroups_seq: list[str] = []
    patient_ids: list[str] = []
    ref_doses_last: SpatialImage | None = None
    pred_doses_last: SpatialImage | None = None
    ptv_mask_last: SpatialImage | None = None
    oar_mask_last: SpatialImage | None = None

    for cid, pid, subgroup, shift_x, rad, shift_z, has_rna, emb_off, note in specs:
        # Anatomically recognizable thoracic CT cross-section in calibrated HU
        z_taper = np.maximum(0.45, 1.0 - 0.35 * ((zz - 10.0) / 10.0) ** 2)
        torso_r2 = ((yy - 32.0) / (21.5 * z_taper)) ** 2 + ((xx - 32.0) / (26.5 * z_taper)) ** 2
        torso_mask = torso_r2 <= 1.0
        subq_fat = torso_mask & (torso_r2 >= 0.80)
        lung_r = (((yy - 31.0) / (12.2 * z_taper)) ** 2 + ((xx - 20.0) / 9.2) ** 2) <= 1.0
        lung_l = (((yy - 31.0) / (12.2 * z_taper)) ** 2 + ((xx - 44.0) / 9.2) ** 2) <= 1.0
        lungs_mask = torso_mask & (lung_r | lung_l)
        mediastinum = (((yy - 27.0) / 8.5) ** 2 + ((xx - 33.5) / 7.2) ** 2) <= 1.0
        vert_body = (((yy - 43.0) / 4.2) ** 2 + ((xx - 32.0) / 4.8) ** 2) <= 1.0
        rib_ring = (
            torso_mask & (torso_r2 >= 0.72) & (torso_r2 <= 0.80) & ((zz.astype(np.int32) % 2) == 0)
        )

        dist2_gt = (zz - 10.0) ** 2 + (yy - 28.0) ** 2 + (xx - 20.0) ** 2
        gt_mask = dist2_gt <= 4.8**2
        oar_mask = ((zz - 10.0) ** 2 + (yy - 47.5) ** 2 + (xx - 32.0) ** 2) <= 2.4**2

        ct_arr = rng.normal(-1000.0, 10.0, size=shape).astype(np.float32)
        ct_arr[torso_mask] = 35.0 + rng.normal(0.0, 10.0, size=shape)[torso_mask]
        ct_arr[subq_fat] = -90.0 + rng.normal(0.0, 12.0, size=shape)[subq_fat]
        ct_arr[lungs_mask] = -760.0 + rng.normal(0.0, 22.0, size=shape)[lungs_mask]
        ct_arr[mediastinum] = 45.0 + rng.normal(0.0, 10.0, size=shape)[mediastinum]
        ct_arr[rib_ring] = 600.0 + rng.normal(0.0, 30.0, size=shape)[rib_ring]
        ct_arr[vert_body] = 520.0 + rng.normal(0.0, 25.0, size=shape)[vert_body]
        ct_arr[oar_mask] = 15.0 + rng.normal(0.0, 8.0, size=shape)[oar_mask]
        ct_arr[gt_mask] = 60.0 + rng.normal(0.0, 12.0, size=shape)[gt_mask]

        pred_mask = (
            (zz - (10.0 + shift_z)) ** 2 + (yy - 28.0) ** 2 + (xx - (20.0 + shift_x)) ** 2
        ) <= rad**2
        ct_img = SpatialImage(array=ct_arr, geometry=geom, intensity_unit="HU")
        ref_img = SpatialImage(array=gt_mask, geometry=geom, intensity_unit="mask")
        pred_img = SpatialImage(array=pred_mask, geometry=geom, intensity_unit="mask")
        oar_img = SpatialImage(array=oar_mask, geometry=geom, intensity_unit="mask")
        err_img = build_error_map(pred_img, ref_img)
        seg = evaluate_segmentation(pred_img, ref_img, structure_name="target")

        ref_dose_arr = (60.0 * np.exp(-dist2_gt / 36.0)).astype(np.float32)
        dose_shift_x = 0.85 if cid == "DEMO_01" else 0.5 * shift_x
        dose_amp_drop = 2.6 if cid == "DEMO_01" else 1.5 * abs(shift_x)
        dose_sigma2 = 38.5 if cid == "DEMO_01" else 36.0
        pred_dose_arr = (
            (60.0 - dose_amp_drop)
            * np.exp(
                -((zz - 10.0) ** 2 + (yy - 28.0) ** 2 + (xx - (20.0 + dose_shift_x)) ** 2)
                / dose_sigma2
            )
        ).astype(np.float32)
        dose_img = SpatialImage(array=pred_dose_arr, geometry=geom, intensity_unit="Gy")
        ref_dose_img = SpatialImage(array=ref_dose_arr, geometry=geom, intensity_unit="Gy")

        unc_arr = (0.35 * np.exp(-((np.sqrt(dist2_gt) - 4.8) ** 2) / 1.5)).astype(np.float32)
        unc_img = SpatialImage(array=unc_arr, geometry=geom, intensity_unit="nats")

        attr_arr = ((ct_arr - np.mean(ct_arr)) / 180.0).astype(np.float32)
        attr_img = SpatialImage(array=attr_arr, geometry=geom, intensity_unit="ig_unit")

        ov_bundle = {
            "dose": StudioOverlay(
                label="Predicted Dose (Gy)",
                image=dose_img,
                kind="dose",
                colormap="turbo",
                baseline_description="Synthetic Gaussian 60 Gy prescription",
            ),
            "uncertainty": StudioOverlay(
                label="BALD Mutual Info",
                image=unc_img,
                kind="uncertainty",
                colormap="viridis",
                baseline_description="2-member deep ensemble boundary uncertainty",
            ),
            "attribution": StudioOverlay(
                label="IG Attribution",
                image=attr_img,
                kind="attribution",
                colormap="rdbu",
                baseline_description="Zero-centered air baseline (-1000 HU reference)",
            ),
        }

        dice_val = float(seg.dice or 0.0)
        metrics = {
            "dice": dice_val,
            "surface_dice": float(seg.surface_dice or 0.0),
            "hd95_mm": float(seg.hd95_mm or 0.0),
        }
        cases[cid] = StudioCaseBundle(
            case_id=cid,
            image=ct_img,
            reference_mask=ref_img,
            prediction_mask=pred_img,
            error_map=err_img,
            overlay_map=dose_img,
            overlay_label="Predicted Dose (Gy)",
            subgroup=subgroup,
            metrics=metrics,
            overlays=ov_bundle,
            modalities_present={
                "ct": True,
                "rtstruct": True,
                "rtdose": True,
                "clinical": True,
                "rna_seq": has_rna,
            },
            timepoint="tp0",
            notes=note,
        )
        cohort_recs.append(
            CaseMetricRecord(
                case_ref=CaseRef(case_id=cid, timepoint="tp0"),
                patient_id=pid,
                metrics=metrics,
                subgroup=subgroup,
            )
        )
        embeddings_rows.append(
            [
                float(emb_off + rng.normal(0.0, 0.12)),
                float((-0.8 if has_rna else 2.2) + rng.normal(0.0, 0.12)),
                float(0.5 * shift_x + rng.normal(0.0, 0.08)),
                float(dice_val),
            ]
        )
        error_scores.append(1.0 - dice_val)
        subgroups_seq.append(subgroup)
        patient_ids.append(pid)

        if cid == "DEMO_01":
            ref_doses_last = ref_dose_img
            pred_doses_last = dose_img
            ptv_mask_last = ref_img
            oar_mask_last = oar_img

    cohort = aggregate_cohort_metrics(cohort_recs, n_bootstrap=200, seed=42)
    sample_img = cases["DEMO_01"].image
    sample_gt = cases["DEMO_01"].reference_mask
    assert sample_gt is not None
    assert ref_doses_last is not None
    assert pred_doses_last is not None
    assert ptv_mask_last is not None
    assert oar_mask_last is not None

    # External validation comparison: scanner_a (internal) vs scanner_b (external)
    internal_recs = [r for r in cohort_recs if r.subgroup == "scanner_a"]
    external_recs = [r for r in cohort_recs if r.subgroup == "scanner_b"]
    ext_val = evaluate_external_validation(
        internal_recs,
        {"scanner_b_ext": external_recs},
        reference_site_name="scanner_a_int",
        lower_is_better={"dice": False, "surface_dice": False, "hd95_mm": True},
        n_bootstrap=200,
        seed=42,
    )

    # Analytical calibration, risk-coverage, DVH, dose evaluation, classification & survival
    # Intentionally imperfect synthetic probabilities & risk scores (deterministic across runs).
    cal_probs = np.array([0.08, 0.16, 0.31, 0.44, 0.57, 0.71, 0.84, 0.91, 0.62, 0.76, 0.38, 0.88])
    cal_labels = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1], dtype=np.int64)
    calibration = calibration_metrics(cal_probs, cal_labels, n_bins=5)
    unc_vals = 1.0 - np.abs(cal_probs - 0.5) * 2.0
    err_vals = ((cal_probs >= 0.5) != (cal_labels == 1)).astype(np.float64)
    risk_cov = risk_coverage_curve(unc_vals, err_vals)

    dvh_ptv = compute_dvh(pred_doses_last, ptv_mask_last, roi_name="PTV", bin_width_gy=0.5)
    dvh_oar = compute_dvh(
        pred_doses_last, oar_mask_last, roi_name="OAR_SpinalCord", bin_width_gy=0.5
    )
    dose_eval = evaluate_dose_prediction(
        pred_doses_last,
        ref_doses_last,
        rois={"PTV": ptv_mask_last, "OAR_SpinalCord": oar_mask_last},
        bin_width_gy=0.5,
        case_ref=CaseRef(case_id="DEMO_01", timepoint="tp0"),
    )

    cls_metrics = evaluate_classification(
        cal_labels, cal_probs, threshold=0.5, probabilities_calibrated=True
    )
    cls_curves = compute_classification_curves(cal_labels, cal_probs, threshold=0.5)
    cls_ci = bootstrap_classification_ci(
        cal_labels, cal_probs, n_bootstrap=500, ci_level=0.95, seed=42
    )
    dca = decision_curve_analysis(cal_labels, cal_probs)
    surv_times = np.array([6.0, 9.5, 12.0, 15.0, 18.0, 21.0, 24.0, 28.0, 30.0, 34.0])
    surv_events = np.array([True, True, False, True, False, True, False, True, False, False])
    surv_risks = np.array([0.88, 0.64, 0.71, 0.79, 0.52, 0.43, 0.36, 0.50, 0.22, 0.14])
    surv_metrics = evaluate_survival(
        surv_times,
        surv_events,
        surv_risks,
        survival_probs_by_horizon={
            12.0: 1.0 - surv_risks * 0.45,
            24.0: 1.0 - surv_risks * 0.75,
        },
    )
    km_res = compute_kaplan_meier(surv_times, surv_events, time_unit="months", ci_level=0.95)
    # event_types: 0=censored, 1=target progression/failure, 2=competing non-target mortality
    cr_event_types = np.array([1, 2, 0, 1, 0, 2, 0, 1, 0, 0], dtype=np.int64)
    competing_res = evaluate_competing_risks(
        surv_times,
        cr_event_types,
        target_event=1,
        risk_scores=surv_risks,
        horizons=[12.0, 24.0],
    )

    # Multi-modal case & controlled modality ablation
    clin_tbl = FeatureTable(
        values=np.array([[64.0, 2.0]]),
        feature_names=("age_yr", "stage_num"),
        sample_ids=("DEMO_01",),
        patient_ids=("pat_01",),
        modality="clinical",
    )
    rna_tbl = FeatureTable(
        values=np.array([[1.4, -0.8]]),
        feature_names=("EGFR_z", "TP53_z"),
        sample_ids=("DEMO_01",),
        patient_ids=("pat_01",),
        modality="rna_seq",
    )
    mm_case = MultimodalCase(
        case=CaseRef(case_id="DEMO_01", timepoint="tp0"),
        expected_modalities=("ct", "clinical", "rna_seq"),
        images={"ct": sample_img},
        tables={"clinical": clin_tbl, "rna_seq": rna_tbl},
    )

    def _mm_risk(mc: MultimodalCase) -> float:
        score = 0.20
        if "ct" in mc.images:
            score += 0.35
        if "clinical" in mc.tables:
            score += 0.25
        if "rna_seq" in mc.tables:
            score += 0.12
        return score

    mod_ablation = run_modality_ablation(mm_case, _mm_risk, target_name="recurrence_risk_prob")
    mod_ablation_meta: dict[str, Any] = {
        "scope": "single_case",
        "case_id": "DEMO_01",
        "target_name": "recurrence_risk_prob",
        "target_unit": "probability (unitless, [0, 1])",
        "baseline_score": float(mod_ablation.baseline_score),
        "source": "synthetic_demo_heuristic",
        "is_heuristic": True,
        "is_synthetic_demo": True,
        "note": (
            "Single-case additive heuristic formula evaluated on synthetic DEMO_01; "
            "not a trained cohort model."
        ),
    }

    # Reference-fit PCA + failure discovery
    emb_arr = np.asarray(embeddings_rows, dtype=np.float64)
    err_arr = np.asarray(error_scores, dtype=np.float64)
    pca_ref = fit_reference_pca(emb_arr[:4], n_components=2)
    coords_2d = pca_ref.transform(emb_arr)
    rep_points = [
        {
            "case_id": specs[i][0],
            "subgroup": specs[i][2],
            "x": round(float(coords_2d[i, 0]), 4),
            "y": round(float(coords_2d[i, 1]), 4),
            "dice": float(1.0 - err_arr[i]),
            "error_score": float(err_arr[i]),
        }
        for i in range(len(specs))
    ]
    fail_disc = discover_failure_modes(
        [s[0] for s in specs],
        patient_ids,
        emb_arr,
        err_arr,
        metadata_factors={"scanner": subgroups_seq},
        n_clusters=2,
        n_resamples=30,
        n_permutations=50,
        seed=42,
    )

    # Privacy-safe NLP Evidence Span Provenance Audit
    doc1 = ClinicalDocument(
        doc_id="DOC_01",
        text="Pathology: invasive adenocarcinoma, margin negative, pT2 N0.",
        case=CaseRef(case_id="DEMO_01"),
        document_type="pathology_report",
    )
    doc2 = ClinicalDocument(
        doc_id="DOC_02",
        text="Consult note: tumor stage pT3, margin status pending addendum.",
        case=CaseRef(case_id="DEMO_02"),
        document_type="consult_note",
    )
    nlp_audit = evaluate_structured_extraction(
        predictions=[
            ExtractionRecord(
                case=CaseRef(case_id="DEMO_01"),
                claims=(
                    ExtractedClaim(
                        field_name="t_stage",
                        value="pT2",
                        evidence=(
                            EvidenceSpan(doc_id="DOC_01", start=53, end=56, quoted_text="pT2"),
                        ),
                        confidence=0.95,
                        rationale_unverified="Explicit pathology line states pT2.",
                    ),
                    # Intentionally drifted offset (33:48 vs exact 36:51) to demonstrate
                    # citation-span offset mismatch auditing alongside 100% claim accuracy.
                    ExtractedClaim(
                        field_name="margin_status",
                        value="negative",
                        evidence=(
                            EvidenceSpan(
                                doc_id="DOC_01", start=33, end=48, quoted_text="margin negative"
                            ),
                        ),
                        confidence=0.92,
                    ),
                ),
                model_name="demo_extractor_v1",
            ),
            ExtractionRecord(
                case=CaseRef(case_id="DEMO_02"),
                claims=(
                    ExtractedClaim(
                        field_name="t_stage",
                        value="pT3",
                        evidence=(
                            EvidenceSpan(doc_id="DOC_02", start=26, end=29, quoted_text="pT3"),
                        ),
                        confidence=0.88,
                    ),
                    ExtractedClaim(
                        field_name="margin_status",
                        value=None,
                        abstained=True,
                        confidence=0.40,
                    ),
                ),
                model_name="demo_extractor_v1",
            ),
        ],
        references={
            "DEMO_01": {"t_stage": "pT2", "margin_status": "negative"},
            "DEMO_02": {"t_stage": "pT3", "margin_status": None},
        },
        documents={"DOC_01": doc1, "DOC_02": doc2},
    )

    executed_graph: ExecutedGraph | None = None
    ch_diag: ChannelDiagnosticsReport | None = None
    ch_abl: ChannelAblationResult | None = None
    model_spec: ModelSpec
    findings: list[Finding] = []

    if importlib.util.find_spec("torch") is not None:
        torch = importlib.import_module("torch")
        nn = importlib.import_module("torch.nn")
        from pynumbra.models.pytorch import PyTorchModelAdapter

        nn_base: type[Any] = nn.Module

        class _DemoStudioNet(nn_base):
            def __init__(self, shift_bias: float = 0.0) -> None:
                super().__init__()  # pyright: ignore[reportUnknownMemberType]  # lazy torch.nn.Module base
                self.stem = nn.Conv3d(1, 4, kernel_size=3, padding=1)
                self.relu = nn.ReLU()
                self.shared_refine = nn.Conv3d(4, 4, kernel_size=1)
                self.head = nn.Conv3d(4, 2, kernel_size=1)
                self.unused_aux = nn.Conv3d(4, 4, kernel_size=1)
                with torch.no_grad():
                    self.stem.weight.fill_(0.02)
                    self.stem.bias.copy_(torch.tensor([0.2, 0.1, -50.0, 0.15 + shift_bias]))
                    self.shared_refine.weight.zero_()
                    for ch in range(4):
                        self.shared_refine.weight[ch, ch, 0, 0, 0] = 1.0
                    self.shared_refine.bias.zero_()
                    self.head.weight.zero_()
                    self.head.weight[1, 0] = 0.4
                    self.head.weight[1, 3] = 0.2
                    self.head.bias.copy_(torch.tensor([0.0, -0.3]))

            def forward(self, x: Any) -> Any:
                h = self.relu(self.stem(x))
                if float(x.mean().item()) > 1e8:
                    h = self.unused_aux(h)
                h = self.shared_refine(h)
                h = self.shared_refine(h)
                return self.head(h)

        torch.manual_seed(0)
        adp_a = PyTorchModelAdapter(
            _DemoStudioNet(shift_bias=0.0),
            name="demo_segnet_ckpt_25",
            task=ModelTask.SEGMENTATION,
            output_name="seg",
            class_names=("bg", "target"),
            apply_softmax=True,
        )
        adp_b = PyTorchModelAdapter(
            _DemoStudioNet(shift_bias=0.25),
            name="demo_segnet_ckpt_05",
            task=ModelTask.SEGMENTATION,
            output_name="seg",
            class_names=("bg", "target"),
            apply_softmax=True,
        )
        model_spec = adp_a.spec
        executed_graph = trace_executed_graph(adp_a, sample_img)
        ch_diag = diagnose_layer_channels(adp_a, sample_img, layers=["relu", "head"])
        tgt = TargetSpec(
            output_name="seg",
            source="probabilities",
            class_index=1,
            reduction="mean",
            roi_mask=sample_gt.array,
            roi_source="ground_truth",
        )
        ch_abl = run_channel_ablation(
            adp_a, sample_img, "relu", tgt, matched_random_controls=2, seed=42
        )
        comparison = compare_model_adapters(
            adp_a, adp_b, sample_img, output_name="seg", target=tgt, layers=["relu", "head"]
        )
    else:
        base_a = CallableModelAdapter(
            lambda a: a > 60.0,
            name="demo_hu_thresh_60",
            task=ModelTask.SEGMENTATION,
            output_name="seg",
            output_kind="masks",
        )
        base_b = CallableModelAdapter(
            lambda a: a > 90.0,
            name="demo_hu_thresh_90",
            task=ModelTask.SEGMENTATION,
            output_name="seg",
            output_kind="masks",
        )
        model_spec = base_a.spec
        comparison = compare_model_adapters(base_a, base_b, sample_img, output_name="seg")
        findings.append(
            Finding(
                code="torch_optional_unavailable",
                severity="info",
                message="Install `pynumbra[torch]` to populate executed graph & channel panels.",
            )
        )

    occ_tgt = TargetSpec(
        output_name="seg",
        source="probabilities",
        class_index=1,
        reduction="mean",
        roi_mask=sample_gt.array,
        roi_source="ground_truth",
    )
    occ_result = AnalysisResult(
        request=AnalysisRequest(
            method="controlled_occlusion",
            target=occ_tgt,
            parameters={"fill_value": -1000.0, "matched_random_controls": 2},
            seed=42,
            case_ref=CaseRef(case_id="DEMO_01", timepoint="tp0"),
            baseline_description="Zero/air occlusion inside target ROI (-1000 HU)",
        ),
        metrics={
            "baseline_scalar": 0.72,
            "occluded_scalar": 0.34,
            "target_delta": -0.38,
            "control_delta_mean": -0.04,
        },
        units="probability_delta",
        assumptions=("Spatially localized lesion masking against calibrated air fill value.",),
    )
    attr_result = AnalysisResult(
        request=AnalysisRequest(
            method="integrated_gradients",
            target=occ_tgt,
            parameters={"steps": 16},
            seed=0,
            case_ref=CaseRef(case_id="DEMO_01", timepoint="tp0"),
            baseline_description="Uniform -1000 HU air baseline",
        ),
        metrics={"target_delta": 0.41, "convergence_delta": 1.2e-6, "l1_energy": 18.4},
        units="ig_unit",
        assumptions=("Path integral along straight line from uniform air to observed CT.",),
    )

    manifest = build_run_manifest(
        run_id="studio_demo_01",
        workflow="studio.demo",
        status="completed",
        seed=42,
        model=model_spec.to_dict(),
        parameters={"n_cases": len(cases)},
        outputs={
            "mean_dice": cohort.overall["dice"].mean,
            "checkpoint_diff": comparison.prediction_max_abs_diff,
            "calibration_ece": calibration.expected_calibration_error,
            "survival_c_index": surv_metrics.c_index,
        },
        findings=tuple(findings),
    )
    return StudioSession(
        title="PyNumbra Studio — RT Thoracic Workbench (Synthetic Phantom)",
        cases=cases,
        cohort=cohort,
        model_spec=model_spec,
        executed_graph=executed_graph,
        channel_diagnostics=ch_diag,
        channel_ablation=ch_abl,
        checkpoint_comparison=comparison,
        manifests=(manifest,),
        calibration=calibration,
        risk_coverage=risk_cov,
        dvh_curves={"PTV": dvh_ptv, "OAR_SpinalCord": dvh_oar},
        dose_evaluation=dose_eval,
        classification=cls_metrics,
        classification_curves=cls_curves,
        classification_ci=cls_ci,
        survival=surv_metrics,
        kaplan_meier=km_res,
        competing_risks=competing_res,
        decision_curve=dca,
        external_validation=ext_val,
        occlusion_result=occ_result,
        attribution_result=attr_result,
        modality_ablation=mod_ablation,
        failure_discovery=fail_disc,
        representation_points=tuple(rep_points),
        extraction_audit=nlp_audit,
        is_synthetic_demo=True,
        modality_ablation_meta=mod_ablation_meta,
    )
