# SPDX-License-Identifier: Apache-2.0
"""Longitudinal anatomical and dosimetric change quantification with registration QC gates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from pynumbra.core.dvh import compute_dvh
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import SpatialGeometry, lps_to_ras_points
from pynumbra.core.image import SpatialImage
from pynumbra.core.longitudinal import LongitudinalSeries
from pynumbra.core.resampling import resample_image
from pynumbra.errors import ContractViolationError, GeometryError, InputError

__all__ = [
    "LongitudinalChangeReport",
    "ROIChangeSummary",
    "evaluate_longitudinal_change",
]


def _geometries_match(a: SpatialGeometry, b: SpatialGeometry, *, atol: float = 1e-4) -> bool:
    return (
        a.shape == b.shape
        and a.coordinate_system == b.coordinate_system
        and bool(np.allclose(a.affine, b.affine, atol=atol, rtol=0.0))
    )


def _roi_centroid_lps_mm(mask: SpatialImage) -> tuple[float, float, float] | None:
    coords = np.argwhere(mask.array)
    if coords.shape[0] == 0:
        return None
    mean_idx = np.mean(coords.astype(np.float64), axis=0)
    pt = mask.geometry.index_to_world(mean_idx)
    if mask.geometry.coordinate_system == "RAS":
        pt = lps_to_ras_points(pt)
    return (float(pt[0]), float(pt[1]), float(pt[2]))


@dataclass(frozen=True)
class ROIChangeSummary:
    """Follow-up vs. baseline geometric and dosimetric changes for one shared ROI."""

    roi_name: str
    baseline_volume_cc: float
    followup_volume_cc: float
    volume_delta_cc: float
    relative_volume_change: float | None
    centroid_shift_lps_mm: tuple[float, float, float] | None
    centroid_shift_norm_mm: float | None
    dice_between_timepoints: float
    dmean_delta_gy: float | None = None
    d95_delta_gy: float | None = None
    d2_delta_gy: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize ROI longitudinal change summary to JSON-safe dictionary."""
        return {
            "roi_name": self.roi_name,
            "volume_unit": "cc",
            "distance_unit": "mm",
            "dose_unit": "Gy",
            "baseline_volume_cc": self.baseline_volume_cc,
            "followup_volume_cc": self.followup_volume_cc,
            "volume_delta_cc": self.volume_delta_cc,
            "relative_volume_change": self.relative_volume_change,
            "centroid_shift_lps_mm": (
                list(self.centroid_shift_lps_mm) if self.centroid_shift_lps_mm is not None else None
            ),
            "centroid_shift_norm_mm": self.centroid_shift_norm_mm,
            "dice_between_timepoints": self.dice_between_timepoints,
            "dmean_delta_gy": self.dmean_delta_gy,
            "d95_delta_gy": self.d95_delta_gy,
            "d2_delta_gy": self.d2_delta_gy,
        }


@dataclass(frozen=True)
class LongitudinalChangeReport:
    """Patient-level longitudinal anatomical and dose change report."""

    patient_id: str
    baseline_timepoint: str
    followup_timepoint: str
    elapsed_days: float
    registration_qc_verified: bool
    roi_changes: Mapping[str, ROIChangeSummary]
    dose_difference_mae_gy: float | None
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize longitudinal change report without raw clinical dates."""
        return {
            "baseline_timepoint": self.baseline_timepoint,
            "followup_timepoint": self.followup_timepoint,
            "elapsed_days": self.elapsed_days,
            "registration_qc_verified": self.registration_qc_verified,
            "dose_difference_mae_gy": self.dose_difference_mae_gy,
            "roi_changes": {k: v.to_dict() for k, v in sorted(self.roi_changes.items())},
            "findings": [f.to_dict() for f in self.findings],
        }


def evaluate_longitudinal_change(
    series: LongitudinalSeries,
    *,
    followup_index: int = -1,
    require_registration_qc: bool = True,
) -> LongitudinalChangeReport:
    """Quantify baseline vs. follow-up anatomical and dose changes after registration QC.

    Parameters
    ----------
    series : LongitudinalSeries
        Strictly ordered patient timepoint sequence.
    followup_index : int, optional
        Index of the follow-up timepoint in ``series.timepoints`` (defaults to ``-1``,
        the latest timepoint). Must not point to index ``0`` (baseline).
    require_registration_qc : bool, optional
        If ``True`` (default), raises :class:`~pynumbra.errors.GeometryError` when
        ``followup.registration_qc_passed`` is not ``True``.
    """
    if not isinstance(cast(Any, series), LongitudinalSeries):
        raise ContractViolationError("series must be a LongitudinalSeries instance.")
    if type(followup_index) is bool or type(followup_index) is not int:
        raise ContractViolationError("followup_index must be an integer.")
    n_tp = len(series.timepoints)
    resolved_idx = followup_index if followup_index >= 0 else n_tp + followup_index
    if resolved_idx < 0 or resolved_idx >= n_tp:
        raise InputError(f"followup_index {followup_index} is out of range for {n_tp} timepoints.")
    if resolved_idx == 0:
        raise ContractViolationError("followup_index cannot select baseline (index 0).")

    baseline = series.baseline
    followup = series.timepoints[resolved_idx]
    qc_verified = followup.registration_qc_passed is True
    findings: list[Finding] = []

    if not qc_verified:
        if require_registration_qc:
            raise GeometryError(
                f"Follow-up timepoint {followup.case.timepoint!r} registration QC status is "
                f"{followup.registration_qc_passed!r}; pass verified registration QC or set "
                "require_registration_qc=False."
            )
        findings.append(
            Finding(
                code="registration_qc_unverified",
                severity="warning",
                message=(
                    f"Evaluating longitudinal changes against {followup.case.timepoint!r} "
                    f"with unverified/failed registration QC ({followup.registration_qc_passed!r})."
                ),
            )
        )

    bl_geom = baseline.image.geometry
    voxel_vol_cc = float(np.prod(bl_geom.spacing)) / 1000.0
    needs_resample = followup.registration_from_baseline is not None or not _geometries_match(
        followup.image.geometry, bl_geom
    )

    aligned_fu_dose: SpatialImage | None = None
    dose_mae: float | None = None
    if baseline.dose is not None and followup.dose is not None:
        if needs_resample:
            aligned_fu_dose = resample_image(
                followup.dose,
                bl_geom,
                interpolation="linear",
                transform=followup.registration_from_baseline,
                fill_value=0.0,
            )
        else:
            aligned_fu_dose = followup.dose
        dose_mae = float(
            np.mean(
                np.abs(
                    np.asarray(aligned_fu_dose.array, dtype=np.float64)
                    - np.asarray(baseline.dose.array, dtype=np.float64)
                )
            )
        )

    shared_rois = sorted(set(baseline.masks) & set(followup.masks))
    if not shared_rois:
        findings.append(
            Finding(
                code="no_shared_rois",
                severity="info",
                message="Baseline and follow-up share no identically named ROI masks.",
            )
        )

    roi_changes: dict[str, ROIChangeSummary] = {}
    for roi in shared_rois:
        bl_mask = baseline.masks[roi]
        fu_raw = followup.masks[roi]
        fu_mask = (
            resample_image(
                fu_raw,
                bl_geom,
                interpolation="nearest",
                transform=followup.registration_from_baseline,
            )
            if needs_resample
            else fu_raw
        )

        bl_arr = np.asarray(bl_mask.array, dtype=np.bool_)
        fu_arr = np.asarray(fu_mask.array, dtype=np.bool_)
        bl_cnt = int(np.count_nonzero(bl_arr))
        fu_cnt = int(np.count_nonzero(fu_arr))
        bl_vol = bl_cnt * voxel_vol_cc
        fu_vol = fu_cnt * voxel_vol_cc
        vol_delta = fu_vol - bl_vol
        rel_change = (vol_delta / bl_vol) if bl_vol > 0.0 else None

        bl_cent = _roi_centroid_lps_mm(bl_mask)
        fu_cent = _roi_centroid_lps_mm(fu_mask)
        shift_vec: tuple[float, float, float] | None = None
        shift_norm: float | None = None
        if bl_cent is not None and fu_cent is not None:
            dx = fu_cent[0] - bl_cent[0]
            dy = fu_cent[1] - bl_cent[1]
            dz = fu_cent[2] - bl_cent[2]
            shift_vec = (dx, dy, dz)
            shift_norm = float(np.sqrt(dx * dx + dy * dy + dz * dz))

        tp_vox = int(np.count_nonzero(bl_arr & fu_arr))
        dice = 1.0 if (bl_cnt + fu_cnt) == 0 else float((2.0 * tp_vox) / (bl_cnt + fu_cnt))

        dmean_delta: float | None = None
        d95_delta: float | None = None
        d2_delta: float | None = None
        if baseline.dose is not None and aligned_fu_dose is not None and bl_cnt > 0 and fu_cnt > 0:
            bl_dvh = compute_dvh(baseline.dose, bl_mask, roi_name=roi)
            fu_dvh = compute_dvh(aligned_fu_dose, fu_mask, roi_name=roi)
            dmean_delta = fu_dvh.mean_gy - bl_dvh.mean_gy
            d95_delta = fu_dvh.d95_gy - bl_dvh.d95_gy
            d2_delta = fu_dvh.d2_gy - bl_dvh.d2_gy

        roi_changes[roi] = ROIChangeSummary(
            roi_name=roi,
            baseline_volume_cc=bl_vol,
            followup_volume_cc=fu_vol,
            volume_delta_cc=vol_delta,
            relative_volume_change=rel_change,
            centroid_shift_lps_mm=shift_vec,
            centroid_shift_norm_mm=shift_norm,
            dice_between_timepoints=dice,
            dmean_delta_gy=dmean_delta,
            d95_delta_gy=d95_delta,
            d2_delta_gy=d2_delta,
        )

    bl_tp = str(baseline.case.timepoint)
    fu_tp = str(followup.case.timepoint)
    return LongitudinalChangeReport(
        patient_id=series.patient_id,
        baseline_timepoint=bl_tp,
        followup_timepoint=fu_tp,
        elapsed_days=series.elapsed_days(bl_tp, fu_tp),
        registration_qc_verified=qc_verified,
        roi_changes=MappingProxyType(roi_changes),
        dose_difference_mae_gy=dose_mae,
        findings=tuple(findings),
    )
