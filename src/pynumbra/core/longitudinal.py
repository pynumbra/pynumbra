# SPDX-License-Identifier: Apache-2.0
"""Framework-independent longitudinal timepoint and registration QC contracts."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.findings import Finding
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef, validate_identifier
from pynumbra.core.image import SpatialImage
from pynumbra.core.transforms import AffineTransform
from pynumbra.errors import ContractViolationError, GeometryError, InputError

__all__ = [
    "LongitudinalSeries",
    "RegistrationQCResult",
    "TimepointRecord",
    "compute_displacement_jacobian",
    "evaluate_registration_qc",
]


def _empty_mask_map() -> dict[str, SpatialImage]:
    return {}


def _geometries_match(a: SpatialGeometry, b: SpatialGeometry, *, atol: float = 1e-4) -> bool:
    return (
        a.shape == b.shape
        and a.coordinate_system == b.coordinate_system
        and bool(np.allclose(a.affine, b.affine, atol=atol, rtol=0.0))
    )


@dataclass(frozen=True, eq=False)
class TimepointRecord:
    """Single pseudonymous longitudinal imaging/RT observation for a subject.

    Parameters
    ----------
    case : CaseRef
        Pseudonymous case reference with explicit non-``None`` ``timepoint`` label.
    relative_day : float
        Non-negative finite day offset relative to baseline (``>= 0.0``). Never use
        raw calendar dates or acquisition timestamps.
    image : SpatialImage
        Primary 3D anatomical volume for this timepoint.
    masks : Mapping[str, SpatialImage], optional
        Boolean ROI masks aligned with ``image.geometry``.
    dose : SpatialImage | None, optional
        Optional 3D dose grid (``intensity_unit == "Gy"``) aligned with ``image.geometry``.
    registration_from_baseline : AffineTransform | None, optional
        Optional affine transform mapping this timepoint's physical coordinates into
        the baseline coordinate frame (``source -> baseline``) for resampling.
    registration_qc_passed : bool | None, optional
        Registration QA status (``True`` = verified acceptable, ``False`` = failed,
        ``None`` = unverified).
    """

    case: CaseRef
    relative_day: float
    image: SpatialImage
    masks: Mapping[str, SpatialImage] = field(default_factory=_empty_mask_map)
    dose: SpatialImage | None = None
    registration_from_baseline: AffineTransform | None = None
    registration_qc_passed: bool | None = None

    def __post_init__(self) -> None:
        """Validate timepoint label, non-negative day offset, and aligned geometries."""
        if not isinstance(cast(Any, self.case), CaseRef):
            raise ContractViolationError("TimepointRecord.case must be a CaseRef instance.")
        if self.case.timepoint is None:
            raise ContractViolationError(
                "TimepointRecord.case must define a non-None timepoint identifier."
            )
        raw_day: Any = self.relative_day
        if type(raw_day) is bool or not isinstance(raw_day, int | float | np.number):
            raise ContractViolationError("TimepointRecord.relative_day must be numeric.")
        day = float(cast(float, raw_day))
        if not math.isfinite(day) or day < 0.0:
            raise ContractViolationError(
                f"TimepointRecord.relative_day must be finite and >= 0.0, got {day}."
            )
        object.__setattr__(self, "relative_day", day)

        if not isinstance(cast(Any, self.image), SpatialImage):
            raise ContractViolationError("TimepointRecord.image must be a SpatialImage instance.")

        frozen_masks: dict[str, SpatialImage] = {}
        for name, mask in self.masks.items():
            if type(name) is not str or not name.strip():
                raise ContractViolationError("Mask ROI names must be non-empty strings.")
            if not isinstance(cast(Any, mask), SpatialImage):
                raise ContractViolationError(
                    f"TimepointRecord.masks[{name!r}] must be a SpatialImage instance."
                )
            if mask.array.dtype != np.dtype(np.bool_):
                raise ContractViolationError(
                    f"TimepointRecord.masks[{name!r}] must have bool dtype, got {mask.array.dtype}."
                )
            if not _geometries_match(mask.geometry, self.image.geometry):
                raise GeometryError(
                    f"Mask {name!r} geometry does not match timepoint image geometry."
                )
            frozen_masks[name] = mask
        object.__setattr__(self, "masks", MappingProxyType(frozen_masks))

        if self.dose is not None:
            if not isinstance(cast(Any, self.dose), SpatialImage):
                raise ContractViolationError("TimepointRecord.dose must be a SpatialImage.")
            if self.dose.intensity_unit != "Gy":
                raise ContractViolationError(
                    f"TimepointRecord.dose must have intensity_unit='Gy', "
                    f"got {self.dose.intensity_unit!r}."
                )
            if not _geometries_match(self.dose.geometry, self.image.geometry):
                raise GeometryError("TimepointRecord.dose geometry does not match image geometry.")

        if self.registration_from_baseline is not None:
            if not isinstance(cast(Any, self.registration_from_baseline), AffineTransform):
                raise ContractViolationError(
                    "registration_from_baseline must be an AffineTransform or None."
                )
            if (
                self.registration_from_baseline.coordinate_system
                != self.image.geometry.coordinate_system
            ):
                raise GeometryError(
                    "registration_from_baseline coordinate system does not match image geometry."
                )

        if (
            self.registration_qc_passed is not None
            and type(self.registration_qc_passed) is not bool
        ):
            raise ContractViolationError("registration_qc_passed must be bool or None.")


@dataclass(frozen=True, eq=False)
class LongitudinalSeries:
    """Strictly chronologically ordered sequence of >= 2 longitudinal timepoints.

    Parameters
    ----------
    patient_id : str
        Pseudonymous patient grouping identifier.
    timepoints : Sequence[TimepointRecord]
        Ordered timepoint records (at least two) with unique timepoint labels
        and strictly increasing ``relative_day`` values.
    """

    patient_id: str
    timepoints: tuple[TimepointRecord, ...]

    def __post_init__(self) -> None:
        """Validate patient ID, cardinality, unique timepoints, and chronological order."""
        validate_identifier("patient_id", self.patient_id)
        tps = tuple(self.timepoints)
        if len(tps) < 2:
            raise ContractViolationError(
                f"LongitudinalSeries requires at least 2 timepoints, got {len(tps)}."
            )
        seen_names: set[str] = set()
        prev_day = -1.0
        for idx, tp in enumerate(tps):
            if not isinstance(cast(Any, tp), TimepointRecord):
                raise ContractViolationError(
                    f"timepoints[{idx}] must be a TimepointRecord instance."
                )
            tp_name = tp.case.timepoint
            assert tp_name is not None
            if tp_name in seen_names:
                raise ContractViolationError(
                    f"Duplicate timepoint label {tp_name!r} in LongitudinalSeries."
                )
            seen_names.add(tp_name)
            if idx > 0 and tp.relative_day <= prev_day:
                raise ContractViolationError(
                    f"Timepoints must have strictly increasing relative_day; "
                    f"got {tp.relative_day} following {prev_day} at {tp_name!r}."
                )
            prev_day = tp.relative_day
        object.__setattr__(self, "timepoints", tps)

    @property
    def baseline(self) -> TimepointRecord:
        """Earliest (baseline) timepoint record."""
        return self.timepoints[0]

    @property
    def timepoint_names(self) -> tuple[str, ...]:
        """Ordered timepoint labels."""
        return tuple(str(tp.case.timepoint) for tp in self.timepoints)

    def get_timepoint(self, name: str) -> TimepointRecord:
        """Look up a timepoint record by label."""
        for tp in self.timepoints:
            if tp.case.timepoint == name:
                return tp
        raise InputError(f"Unknown timepoint {name!r}; available: {self.timepoint_names}.")

    def elapsed_days(self, start_timepoint: str, end_timepoint: str) -> float:
        """Return signed elapsed days ``end.relative_day - start.relative_day``."""
        tp_a = self.get_timepoint(start_timepoint)
        tp_b = self.get_timepoint(end_timepoint)
        return float(tp_b.relative_day - tp_a.relative_day)

    def summary(self) -> dict[str, Any]:
        """Return a sanitized summary without raw patient identifiers."""
        return {
            "n_timepoints": len(self.timepoints),
            "timepoint_names": list(self.timepoint_names),
            "relative_days": [tp.relative_day for tp in self.timepoints],
            "qc_statuses": [tp.registration_qc_passed for tp in self.timepoints],
        }


def compute_displacement_jacobian(
    displacement_mm: NDArray[Any],
    spacing_mm: tuple[float, float, float],
) -> NDArray[np.float64]:
    """Compute physical 3D Jacobian determinant ``det(I + dU/dX)`` for a displacement field.

    Parameters
    ----------
    displacement_mm : array_like
        4D finite displacement vector field of shape ``(3, slice, row, column)``
        in millimeters, where component ``a`` gives displacement along voxel axis ``a``.
    spacing_mm : tuple[float, float, float]
        Positive physical voxel spacings ``(slice_mm, row_mm, column_mm)`` in mm.

    Returns
    -------
    numpy.ndarray
        Read-only 3D ``float64`` Jacobian determinant volume of shape
        ``(slice, row, column)``. Values ``<= 0`` indicate topological folding.
    """
    raw = np.asarray(displacement_mm)
    if np.issubdtype(raw.dtype, np.bool_):
        raise ContractViolationError("displacement_mm must be numeric, not boolean.")
    if not np.issubdtype(raw.dtype, np.number) or np.issubdtype(raw.dtype, np.complexfloating):
        raise ContractViolationError("displacement_mm must be real numeric.")

    if raw.ndim != 4 or raw.shape[0] != 3 or any(d < 2 for d in raw.shape[1:]):
        raise ContractViolationError(
            f"displacement_mm must have shape (3, S>=2, R>=2, C>=2), got {raw.shape}."
        )

    if len(spacing_mm) != 3:
        raise ContractViolationError("spacing_mm must have exactly 3 entries.")
    sp: list[float] = []
    for s in spacing_mm:
        if type(s) is bool or not math.isfinite(s) or float(s) <= 0.0:
            raise ContractViolationError(
                f"spacing_mm must contain positive floats, got {spacing_mm}."
            )
        sp.append(float(s))

    chunk_slices = 8
    s0 = int(raw.shape[1])
    for a in range(3):
        for z0 in range(0, s0, chunk_slices):
            z1 = min(z0 + chunk_slices, s0)
            if not np.all(np.isfinite(raw[a, z0:z1])):
                raise InputError("displacement_mm must contain only finite numbers.")

    # Compute J_{a,b} = delta_{a,b} + d(disp[a]) / d(x_b) in slice chunks with a 1-slice halo.
    det = np.empty(raw.shape[1:], dtype=np.float64)
    sp0, sp1, sp2 = sp[0], sp[1], sp[2]
    for z0 in range(0, s0, chunk_slices):
        z1 = min(z0 + chunk_slices, s0)
        h0 = max(0, z0 - 1)
        h1 = min(s0, z1 + 1)
        inner = slice(z0 - h0, z1 - h0)

        rows: list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]] = []
        for a in range(3):
            slab = np.asarray(raw[a, h0:h1], dtype=np.float64)
            slab_inner = slab[inner]
            g0 = np.gradient(slab, sp0, axis=0)[inner]
            g1 = np.gradient(slab_inner, sp1, axis=1)
            g2 = np.gradient(slab_inner, sp2, axis=2)
            if a == 0:
                g0 += 1.0
            elif a == 1:
                g1 += 1.0
            else:
                g2 += 1.0
            rows.append((g0, g1, g2))

        a00, a01, a02 = rows[0]
        a10, a11, a12 = rows[1]
        a20, a21, a22 = rows[2]
        det[z0:z1] = (
            a00 * (a11 * a22 - a12 * a21)
            - a01 * (a10 * a22 - a12 * a20)
            + a02 * (a10 * a21 - a11 * a20)
        )

    det.flags.writeable = False
    return det


@dataclass(frozen=True)
class RegistrationQCResult:
    """Quantitative registration quality-control report across landmarks, ROIs, and Jacobian."""

    source_timepoint: str
    target_timepoint: str
    landmark_tre_mm: tuple[float, ...] | None
    mean_tre_mm: float | None
    max_tre_mm: float | None
    roi_dice: Mapping[str, float]
    jacobian_min: float | None
    jacobian_max: float | None
    folding_voxel_fraction: float | None
    passed: bool
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize registration QC summary to a JSON-compatible dictionary."""
        return {
            "source_timepoint": self.source_timepoint,
            "target_timepoint": self.target_timepoint,
            "landmark_tre_mm": (
                list(self.landmark_tre_mm) if self.landmark_tre_mm is not None else None
            ),
            "mean_tre_mm": self.mean_tre_mm,
            "max_tre_mm": self.max_tre_mm,
            "roi_dice": dict(sorted(self.roi_dice.items())),
            "jacobian_min": self.jacobian_min,
            "jacobian_max": self.jacobian_max,
            "folding_voxel_fraction": self.folding_voxel_fraction,
            "passed": self.passed,
            "findings": [f.to_dict() for f in self.findings],
        }


def evaluate_registration_qc(
    *,
    source_timepoint: str,
    target_timepoint: str,
    source_landmarks_mm: NDArray[Any] | Sequence[Sequence[float]] | None = None,
    target_landmarks_mm: NDArray[Any] | Sequence[Sequence[float]] | None = None,
    aligned_source_masks: Mapping[str, SpatialImage] | None = None,
    target_masks: Mapping[str, SpatialImage] | None = None,
    displacement_field_mm: NDArray[Any] | None = None,
    spacing_mm: tuple[float, float, float] | None = None,
    max_tre_threshold_mm: float = 3.0,
    min_roi_dice: float = 0.70,
    max_folding_fraction: float = 0.0,
) -> RegistrationQCResult:
    """Evaluate registration geometric quality before longitudinal quantification.

    Assesses anatomical landmark Target Registration Error (TRE in mm),
    aligned ROI Dice overlap, and deformable field Jacobian folding (``det <= 0``).
    """
    validate_identifier("source_timepoint", source_timepoint)
    validate_identifier("target_timepoint", target_timepoint)

    has_landmarks = source_landmarks_mm is not None or target_landmarks_mm is not None
    has_masks = aligned_source_masks is not None or target_masks is not None
    has_field = displacement_field_mm is not None

    if not (has_landmarks or has_masks or has_field):
        raise ContractViolationError(
            "evaluate_registration_qc requires at least one QC signal "
            "(landmarks, aligned/target masks, or displacement_field_mm)."
        )

    findings: list[Finding] = []
    passed = True

    tre_tuple: tuple[float, ...] | None = None
    mean_tre: float | None = None
    max_tre: float | None = None
    if has_landmarks:
        if source_landmarks_mm is None or target_landmarks_mm is None:
            raise ContractViolationError(
                "Both source_landmarks_mm and target_landmarks_mm must be provided together."
            )
        src_pts = np.asarray(source_landmarks_mm, dtype=np.float64)
        tgt_pts = np.asarray(target_landmarks_mm, dtype=np.float64)
        if src_pts.ndim != 2 or src_pts.shape[1] != 3 or src_pts.shape != tgt_pts.shape:
            raise InputError(
                f"Landmarks must share shape (N>=1, 3), got {src_pts.shape} and {tgt_pts.shape}."
            )
        if src_pts.shape[0] == 0 or not (
            np.all(np.isfinite(src_pts)) and np.all(np.isfinite(tgt_pts))
        ):
            raise InputError("Landmarks must be non-empty finite coordinates in mm.")
        errs_arr: NDArray[np.float64] = np.sqrt(np.sum((src_pts - tgt_pts) ** 2, axis=1))
        tre_tuple = tuple(float(errs_arr[i]) for i in range(int(errs_arr.shape[0])))
        mean_tre = float(np.mean(errs_arr))
        max_tre = float(np.max(errs_arr))
        if max_tre > float(max_tre_threshold_mm):
            passed = False
            findings.append(
                Finding(
                    code="registration_tre_exceeded",
                    severity="warning",
                    message=(
                        f"Max landmark TRE ({max_tre:.3f} mm) exceeded threshold "
                        f"({max_tre_threshold_mm:.3f} mm)."
                    ),
                )
            )

    roi_dice: dict[str, float] = {}
    if has_masks:
        if aligned_source_masks is None or target_masks is None:
            raise ContractViolationError(
                "Both aligned_source_masks and target_masks must be provided together."
            )
        shared = sorted(set(aligned_source_masks) & set(target_masks))
        if not shared:
            raise InputError("aligned_source_masks and target_masks share no matching ROI keys.")
        for roi in shared:
            src_m = aligned_source_masks[roi]
            tgt_m = target_masks[roi]
            if not _geometries_match(src_m.geometry, tgt_m.geometry):
                raise GeometryError(
                    f"Aligned source and target geometries do not match for ROI {roi!r}."
                )
            if src_m.array.dtype != np.dtype(np.bool_) or tgt_m.array.dtype != np.dtype(np.bool_):
                raise ContractViolationError(f"ROI masks for {roi!r} must have bool dtype.")
            tp_vox = int(np.count_nonzero(src_m.array & tgt_m.array))
            denom = int(np.count_nonzero(src_m.array)) + int(np.count_nonzero(tgt_m.array))
            dice_val = 1.0 if denom == 0 else float((2.0 * tp_vox) / denom)
            roi_dice[roi] = dice_val
            if dice_val < float(min_roi_dice):
                passed = False
                findings.append(
                    Finding(
                        code="registration_roi_dice_low",
                        severity="warning",
                        message=(
                            f"Aligned ROI {roi!r} Dice ({dice_val:.3f}) is below minimum "
                            f"threshold ({min_roi_dice:.3f})."
                        ),
                    )
                )

    jac_min: float | None = None
    jac_max: float | None = None
    folding_frac: float | None = None
    if has_field:
        assert displacement_field_mm is not None
        if spacing_mm is None:
            raise ContractViolationError(
                "spacing_mm is required when displacement_field_mm is provided."
            )
        jac = compute_displacement_jacobian(displacement_field_mm, spacing_mm)
        jac_min = float(np.min(jac))
        jac_max = float(np.max(jac))
        folding_frac = float(np.mean(jac <= 0.0, dtype=np.float64))
        if folding_frac > float(max_folding_fraction):
            passed = False
            findings.append(
                Finding(
                    code="registration_jacobian_folding",
                    severity="warning",
                    message=(
                        f"Deformation Jacobian folding fraction ({folding_frac:.4f}, "
                        f"min_det={jac_min:.3f}) exceeds allowed maximum "
                        f"({max_folding_fraction:.4f})."
                    ),
                )
            )

    return RegistrationQCResult(
        source_timepoint=source_timepoint,
        target_timepoint=target_timepoint,
        landmark_tre_mm=tre_tuple,
        mean_tre_mm=mean_tre,
        max_tre_mm=max_tre,
        roi_dice=MappingProxyType(roi_dice),
        jacobian_min=jac_min,
        jacobian_max=jac_max,
        folding_voxel_fraction=folding_frac,
        passed=passed,
        findings=tuple(findings),
    )
