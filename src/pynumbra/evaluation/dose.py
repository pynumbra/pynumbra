# SPDX-License-Identifier: Apache-2.0
"""Volumetric 3D dose-prediction difference maps and DVH endpoint error metrics."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from pynumbra.core.dvh import DVHResult, compute_dvh
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.errors import ContractViolationError, GeometryError, InputError

__all__ = [
    "DoseEvaluationResult",
    "GammaResult",
    "ROIGridDoseError",
    "build_dose_difference_map",
    "compute_gamma_index",
    "evaluate_dose_prediction",
]

_EMPTY_ROI_ERRORS: Mapping[str, ROIGridDoseError] = MappingProxyType({})
_GAMMA_CHUNK_SLICES = 16


def _validate_dose_pair(predicted_dose: SpatialImage, reference_dose: SpatialImage) -> None:
    if not isinstance(cast(Any, predicted_dose), SpatialImage) or not isinstance(
        cast(Any, reference_dose), SpatialImage
    ):
        raise ContractViolationError(
            "predicted_dose and reference_dose must both be SpatialImage instances."
        )
    for label, img in (("predicted_dose", predicted_dose), ("reference_dose", reference_dose)):
        if img.intensity_unit != "Gy":
            raise ContractViolationError(
                f"{label} must have intensity_unit='Gy', got {img.intensity_unit!r}."
            )
        if not np.all(np.isfinite(img.array)):
            raise InputError(f"{label} contains non-finite (NaN/inf) dose values.")

    pg: SpatialGeometry = predicted_dose.geometry
    rg: SpatialGeometry = reference_dose.geometry
    if pg.shape != rg.shape:
        raise GeometryError(
            f"predicted_dose shape {pg.shape} does not match reference_dose shape {rg.shape}."
        )
    if pg.coordinate_system != rg.coordinate_system:
        raise GeometryError(
            f"predicted_dose coordinate_system ({pg.coordinate_system}) does not match "
            f"reference_dose ({rg.coordinate_system})."
        )
    if not np.allclose(pg.affine, rg.affine, atol=1e-4, rtol=0.0):
        raise GeometryError(
            "predicted_dose affine does not match reference_dose affine within 1e-4 mm; "
            "explicit resampling is required before comparison."
        )


def build_dose_difference_map(
    predicted_dose: SpatialImage,
    reference_dose: SpatialImage,
) -> SpatialImage:
    """Compute signed voxelwise dose difference ``predicted_dose - reference_dose`` (Gy)."""
    _validate_dose_pair(predicted_dose, reference_dose)
    diff = np.asarray(predicted_dose.array, dtype=np.float64) - np.asarray(
        reference_dose.array, dtype=np.float64
    )
    step = ProcessingStep(
        name="evaluation.dose_difference_map",
        parameters={"unit": "Gy", "definition": "predicted_minus_reference"},
    )
    return SpatialImage(
        array=diff.astype(np.float32),
        geometry=reference_dose.geometry,
        intensity_unit="Gy",
        lineage=(*predicted_dose.lineage, step),
    )


@dataclass(frozen=True)
class ROIGridDoseError:
    """Voxelwise and DVH endpoint errors (``predicted - reference``, Gy) for a single ROI."""

    roi_name: str
    voxel_count: int
    volume_cc: float
    mae_gy: float
    rmse_gy: float
    bias_gy: float
    max_abs_error_gy: float
    dmean_error_gy: float
    d98_error_gy: float
    d95_error_gy: float
    d50_error_gy: float
    d2_error_gy: float
    dmax_error_gy: float
    pred_dvh: DVHResult
    ref_dvh: DVHResult

    def to_dict(self) -> dict[str, Any]:
        """Serialize ROI dose error metrics to a JSON-compatible dictionary."""
        return {
            "roi_name": self.roi_name,
            "dose_unit": "Gy",
            "volume_unit": "cc",
            "voxel_count": self.voxel_count,
            "volume_cc": self.volume_cc,
            "mae_gy": self.mae_gy,
            "rmse_gy": self.rmse_gy,
            "bias_gy": self.bias_gy,
            "max_abs_error_gy": self.max_abs_error_gy,
            "dmean_error_gy": self.dmean_error_gy,
            "d98_error_gy": self.d98_error_gy,
            "d95_error_gy": self.d95_error_gy,
            "d50_error_gy": self.d50_error_gy,
            "d2_error_gy": self.d2_error_gy,
            "dmax_error_gy": self.dmax_error_gy,
        }


@dataclass(frozen=True)
class DoseEvaluationResult:
    """3D dose-prediction evaluation summary across global volume/body and named ROIs.

    Notes
    -----
    ``dvh_score_gy`` reports the mean of ``|dmean_error_gy|``, ``|d95_error_gy|``,
    and ``|d2_error_gy|`` across all evaluated non-empty ROIs (or ``None`` if no
    non-empty ROIs were provided). Voxelwise and DVH agreement do not imply
    physical treatment-plan deliverability or clinical safety.
    """

    case_ref: CaseRef | None
    evaluated_region: str
    global_mae_gy: float
    global_rmse_gy: float
    global_bias_gy: float
    dvh_score_gy: float | None
    roi_errors: Mapping[str, ROIGridDoseError] = field(default_factory=lambda: _EMPTY_ROI_ERRORS)
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize dose evaluation summary to a JSON-compatible dictionary."""
        return {
            "case": self.case_ref.to_dict() if self.case_ref is not None else None,
            "dose_unit": "Gy",
            "evaluated_region": self.evaluated_region,
            "global_mae_gy": self.global_mae_gy,
            "global_rmse_gy": self.global_rmse_gy,
            "global_bias_gy": self.global_bias_gy,
            "dvh_score_gy": self.dvh_score_gy,
            "roi_errors": {k: v.to_dict() for k, v in sorted(self.roi_errors.items())},
            "findings": [f.to_dict() for f in self.findings],
        }


def evaluate_dose_prediction(
    predicted_dose: SpatialImage,
    reference_dose: SpatialImage,
    *,
    rois: Mapping[str, SpatialImage] | None = None,
    body_mask: SpatialImage | None = None,
    bin_width_gy: float = 0.1,
    case_ref: CaseRef | None = None,
) -> DoseEvaluationResult:
    """Evaluate predicted vs. reference 3D dose grids and ROI DVH endpoints in Gray."""
    _validate_dose_pair(predicted_dose, reference_dose)
    rg = reference_dose.geometry
    pred64 = np.asarray(predicted_dose.array, dtype=np.float64)
    ref64 = np.asarray(reference_dose.array, dtype=np.float64)

    if body_mask is not None:
        if not isinstance(cast(Any, body_mask), SpatialImage) or body_mask.array.dtype != np.dtype(
            np.bool_
        ):
            raise ContractViolationError("body_mask must be a boolean SpatialImage.")
        if body_mask.geometry.shape != rg.shape or not np.allclose(
            body_mask.geometry.affine, rg.affine, atol=1e-4, rtol=0.0
        ):
            raise GeometryError("body_mask geometry does not match reference_dose geometry.")
        active_mask = np.asarray(body_mask.array, dtype=np.bool_)
        if int(np.count_nonzero(active_mask)) == 0:
            raise InputError("body_mask must contain at least one True voxel.")
        eval_region = "body_mask"
        diff_vals = pred64[active_mask] - ref64[active_mask]
    else:
        eval_region = "full_grid"
        diff_vals = (pred64 - ref64).ravel()

    global_mae = float(np.mean(np.abs(diff_vals)))
    global_rmse = float(np.sqrt(np.mean(diff_vals**2)))
    global_bias = float(np.mean(diff_vals))

    findings: list[Finding] = []
    if float(np.min(pred64)) < -1e-4:
        findings.append(
            Finding(
                code="negative_predicted_dose",
                severity="warning",
                message=(
                    f"predicted_dose contains negative values (min={float(np.min(pred64)):.4f} Gy)."
                ),
            )
        )

    roi_errors: dict[str, ROIGridDoseError] = {}
    dvh_abs_terms: list[float] = []
    if rois is not None:
        for roi_name, mask_img in sorted(rois.items()):
            if not isinstance(
                cast(Any, mask_img), SpatialImage
            ) or mask_img.array.dtype != np.dtype(np.bool_):
                raise ContractViolationError(f"ROI {roi_name!r} must be a boolean SpatialImage.")
            if mask_img.geometry.shape != rg.shape or not np.allclose(
                mask_img.geometry.affine, rg.affine, atol=1e-4, rtol=0.0
            ):
                raise GeometryError(
                    f"ROI {roi_name!r} geometry does not match reference_dose geometry."
                )
            mask_arr = np.asarray(mask_img.array, dtype=np.bool_)
            vox_cnt = int(np.count_nonzero(mask_arr))
            if vox_cnt == 0:
                findings.append(
                    Finding(
                        code="empty_roi_skipped",
                        severity="warning",
                        message=(
                            f"ROI {roi_name!r} has 0 voxels and was skipped in DVH error stats."
                        ),
                    )
                )
                continue

            roi_diff = pred64[mask_arr] - ref64[mask_arr]
            pred_dvh = compute_dvh(
                predicted_dose, mask_img, roi_name=roi_name, bin_width_gy=bin_width_gy
            )
            ref_dvh = compute_dvh(
                reference_dose, mask_img, roi_name=roi_name, bin_width_gy=bin_width_gy
            )

            dmean_err = pred_dvh.mean_gy - ref_dvh.mean_gy
            d95_err = pred_dvh.d95_gy - ref_dvh.d95_gy
            d2_err = pred_dvh.d2_gy - ref_dvh.d2_gy
            dvh_abs_terms.extend([abs(dmean_err), abs(d95_err), abs(d2_err)])

            roi_errors[roi_name] = ROIGridDoseError(
                roi_name=roi_name,
                voxel_count=vox_cnt,
                volume_cc=ref_dvh.volume_cc,
                mae_gy=float(np.mean(np.abs(roi_diff))),
                rmse_gy=float(np.sqrt(np.mean(roi_diff**2))),
                bias_gy=float(np.mean(roi_diff)),
                max_abs_error_gy=float(np.max(np.abs(roi_diff))),
                dmean_error_gy=dmean_err,
                d98_error_gy=pred_dvh.d98_gy - ref_dvh.d98_gy,
                d95_error_gy=d95_err,
                d50_error_gy=pred_dvh.d50_gy - ref_dvh.d50_gy,
                d2_error_gy=d2_err,
                dmax_error_gy=pred_dvh.max_gy - ref_dvh.max_gy,
                pred_dvh=pred_dvh,
                ref_dvh=ref_dvh,
            )

    dvh_score = float(np.mean(dvh_abs_terms)) if dvh_abs_terms else None
    findings.append(
        Finding(
            code="deliverability_not_inferred",
            severity="info",
            message=(
                "Voxelwise dose and DVH agreement do not establish physical treatment-plan "
                "deliverability or clinical safety."
            ),
        )
    )

    return DoseEvaluationResult(
        case_ref=case_ref,
        evaluated_region=eval_region,
        global_mae_gy=global_mae,
        global_rmse_gy=global_rmse,
        global_bias_gy=global_bias,
        dvh_score_gy=dvh_score,
        roi_errors=MappingProxyType(roi_errors),
        findings=tuple(findings),
    )


@dataclass(frozen=True)
class GammaResult:
    """3D Gamma Index evaluation summary (``dd_pct % / dta_mm mm``)."""

    pass_rate: float
    mean_gamma: float
    max_gamma: float
    p95_gamma: float
    dd_pct: float
    dta_mm: float
    dose_threshold_pct: float
    local_normalization: bool
    n_evaluated_voxels: int
    gamma_map: SpatialImage | None = None
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize Gamma evaluation metrics to a JSON-compatible dictionary."""
        return {
            "pass_rate": self.pass_rate,
            "mean_gamma": self.mean_gamma,
            "max_gamma": self.max_gamma,
            "p95_gamma": self.p95_gamma,
            "dd_pct": self.dd_pct,
            "dta_mm": self.dta_mm,
            "dose_threshold_pct": self.dose_threshold_pct,
            "local_normalization": self.local_normalization,
            "n_evaluated_voxels": self.n_evaluated_voxels,
            "findings": [f.to_dict() for f in self.findings],
        }


def compute_gamma_index(
    predicted_dose: SpatialImage,
    reference_dose: SpatialImage,
    *,
    dd_pct: float = 3.0,
    dta_mm: float = 3.0,
    dose_threshold_pct: float = 10.0,
    local_normalization: bool = False,
    search_radius_factor: float = 1.5,
    return_map: bool = False,
) -> GammaResult:
    """Compute pure-NumPy 3D Gamma Index pass rate between co-registered dose grids.

    Evaluates voxels where ``reference_dose >= (dose_threshold_pct / 100) * max(reference_dose)``
    using physical LPS voxel spacing (mm) in ``("slice", "row", "column")`` order.
    """
    _validate_dose_pair(predicted_dose, reference_dose)
    for name, val in (
        ("dd_pct", dd_pct),
        ("dta_mm", dta_mm),
        ("search_radius_factor", search_radius_factor),
    ):
        if not math.isfinite(val) or val <= 0.0:
            raise ContractViolationError(f"{name} must be finite and > 0, got {val}.")
    if (
        not math.isfinite(dose_threshold_pct)
        or dose_threshold_pct < 0.0
        or dose_threshold_pct >= 100.0
    ):
        raise ContractViolationError(
            f"dose_threshold_pct must be in [0, 100), got {dose_threshold_pct}."
        )
    if search_radius_factor < 1.0:
        raise ContractViolationError("search_radius_factor must be >= 1.0.")

    ref_arr = reference_dose.array
    pred_arr = predicted_dose.array
    max_ref = float(np.max(ref_arr))
    findings: list[Finding] = [
        Finding(
            code="deliverability_not_inferred",
            severity="info",
            message=(
                "3D Gamma agreement measures dose-grid similarity only and does not imply "
                "physical treatment-plan deliverability."
            ),
        )
    ]

    if max_ref <= 0.0:
        findings.append(
            Finding(
                code="zero_reference_dose",
                severity="warning",
                message="Reference dose maximum is <= 0.0 Gy; Gamma pass rate set to 0.0.",
            )
        )
        return GammaResult(
            pass_rate=0.0,
            mean_gamma=0.0,
            max_gamma=0.0,
            p95_gamma=0.0,
            dd_pct=float(dd_pct),
            dta_mm=float(dta_mm),
            dose_threshold_pct=float(dose_threshold_pct),
            local_normalization=local_normalization,
            n_evaluated_voxels=0,
            gamma_map=None,
            findings=tuple(findings),
        )

    thresh_gy = (dose_threshold_pct / 100.0) * max_ref
    cutoff_gy = max(thresh_gy, 1e-12)

    sz, sy, sx = reference_dose.geometry.spacing
    max_dist_mm = dta_mm * search_radius_factor
    rz = math.ceil(max_dist_mm / sz)
    ry = math.ceil(max_dist_mm / sy)
    rx = math.ceil(max_dist_mm / sx)

    dz, dy, dx = np.meshgrid(
        np.arange(-rz, rz + 1, dtype=np.intp),
        np.arange(-ry, ry + 1, dtype=np.intp),
        np.arange(-rx, rx + 1, dtype=np.intp),
        indexing="ij",
    )
    dist2_norm = ((dz * sz) ** 2 + (dy * sy) ** 2 + (dx * sx) ** 2) / (dta_mm**2)
    keep = dist2_norm <= (search_radius_factor**2) + 1e-12
    off_z = dz[keep]
    off_y = dy[keep]
    off_x = dx[keep]
    off_dist2 = dist2_norm[keep]
    order = np.argsort(off_dist2, kind="mergesort")
    offsets: list[tuple[int, int, int, float]] = [
        (int(off_z[i]), int(off_y[i]), int(off_x[i]), float(off_dist2[i])) for i in order
    ]

    s0, s1, s2 = ref_arr.shape
    global_dd_denom = (dd_pct / 100.0) * max_ref
    g_vol = np.zeros(ref_arr.shape, dtype=np.float32) if return_map else None
    gammas_chunks: list[np.ndarray] = []
    n_eval = 0

    for z0 in range(0, s0, _GAMMA_CHUNK_SLICES):
        z1 = min(z0 + _GAMMA_CHUNK_SLICES, s0)
        ref_chunk = np.asarray(ref_arr[z0:z1], dtype=np.float64)
        eval_chunk = ref_chunk >= cutoff_gy
        n_chunk = int(np.count_nonzero(eval_chunk))
        if n_chunk == 0:
            continue
        n_eval += n_chunk

        c_len = z1 - z0
        dd_chunk: np.ndarray | None = (
            np.maximum((dd_pct / 100.0) * ref_chunk, 1e-12) if local_normalization else None
        )
        min_gamma2_chunk = np.full(ref_chunk.shape, np.inf, dtype=np.float64)
        max_g2 = math.inf
        prev_d2 = -1.0

        for dzk, dyj, dxi, d2_val in offsets:
            if d2_val > prev_d2 and prev_d2 >= 0.0:
                max_g2 = float(np.max(min_gamma2_chunk[eval_chunk]))
            if d2_val >= max_g2:
                break
            prev_d2 = d2_val

            tz0 = max(0, -z0 - dzk)
            tz1 = min(c_len, s0 - z0 - dzk)
            if tz0 >= tz1:
                continue
            ty0 = max(0, -dyj)
            ty1 = min(s1, s1 - dyj)
            tx0 = max(0, -dxi)
            tx1 = min(s2, s2 - dxi)
            if ty0 >= ty1 or tx0 >= tx1:
                continue

            pz0, pz1 = z0 + tz0 + dzk, z0 + tz1 + dzk
            py0, py1 = ty0 + dyj, ty1 + dyj
            px0, px1 = tx0 + dxi, tx1 + dxi

            ref_view = ref_chunk[tz0:tz1, ty0:ty1, tx0:tx1]
            pred_view = pred_arr[pz0:pz1, py0:py1, px0:px1]
            diff = pred_view - ref_view
            if dd_chunk is not None:
                diff /= dd_chunk[tz0:tz1, ty0:ty1, tx0:tx1]
            else:
                diff /= global_dd_denom
            np.square(diff, out=diff)
            diff += d2_val
            min_view = min_gamma2_chunk[tz0:tz1, ty0:ty1, tx0:tx1]
            np.minimum(min_view, diff, out=min_view)

        gammas_chunk = np.sqrt(min_gamma2_chunk[eval_chunk])
        gammas_chunks.append(gammas_chunk)
        if g_vol is not None:
            g_vol[z0:z1][eval_chunk] = gammas_chunk.astype(np.float32)

    if n_eval == 0:
        return GammaResult(
            pass_rate=1.0,
            mean_gamma=0.0,
            max_gamma=0.0,
            p95_gamma=0.0,
            dd_pct=float(dd_pct),
            dta_mm=float(dta_mm),
            dose_threshold_pct=float(dose_threshold_pct),
            local_normalization=local_normalization,
            n_evaluated_voxels=0,
            gamma_map=None,
            findings=tuple(findings),
        )

    gammas = np.concatenate(gammas_chunks) if len(gammas_chunks) > 1 else gammas_chunks[0]
    gamma_map_img: SpatialImage | None = None
    if g_vol is not None:
        step = ProcessingStep(
            name="evaluation.gamma_index",
            parameters={
                "dd_pct": float(dd_pct),
                "dta_mm": float(dta_mm),
                "dose_threshold_pct": float(dose_threshold_pct),
                "local_normalization": local_normalization,
            },
        )
        gamma_map_img = SpatialImage(
            array=g_vol,
            geometry=reference_dose.geometry,
            intensity_unit="gamma",
            lineage=(*reference_dose.lineage, step),
        )

    return GammaResult(
        pass_rate=float(np.mean(gammas <= 1.0)),
        mean_gamma=float(np.mean(gammas)),
        max_gamma=float(np.max(gammas)),
        p95_gamma=float(np.percentile(gammas, 95.0)),
        dd_pct=float(dd_pct),
        dta_mm=float(dta_mm),
        dose_threshold_pct=float(dose_threshold_pct),
        local_normalization=local_normalization,
        n_evaluated_voxels=n_eval,
        gamma_map=gamma_map_img,
        findings=tuple(findings),
    )
