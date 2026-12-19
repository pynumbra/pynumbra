# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy radiobiology (BED/EQD2) and DVH dose-constraint evaluation.

All physical doses are expressed in Gray (``"Gy"``), biologically effective doses
in ``"BED_Gy"``, and 2 Gy-equivalent doses in ``"EQD2_Gy"``. Volumetric operations
preserve ``("slice", "row", "column")`` axis order and LPS/RAS geometry contracts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal, cast, overload

import numpy as np

from pynumbra.core.dvh import DVHResult
from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.errors import ContractViolationError, GeometryError, InputError

__all__ = [
    "ConstraintEvaluation",
    "ConstraintMetric",
    "ConstraintOperator",
    "DoseConstraint",
    "accumulate_eqd2_doses",
    "compute_bed",
    "compute_eqd2",
    "evaluate_dose_constraints",
]

ConstraintMetric = Literal[
    "dmean",
    "dmax",
    "dmin",
    "d98",
    "d95",
    "d50",
    "d2",
    "d_at_pct",
    "v_at_gy_pct",
    "v_at_gy_cc",
]
ConstraintOperator = Literal["<=", "<", ">=", ">"]
_THRESHOLD_METRICS: frozenset[str] = frozenset({"d_at_pct", "v_at_gy_pct", "v_at_gy_cc"})
_NO_THRESHOLD_METRICS: frozenset[str] = frozenset(
    {"dmean", "dmax", "dmin", "d98", "d95", "d50", "d2"}
)


def _validate_regimen_params(n_fractions: int, alpha_beta: float) -> tuple[int, float]:
    raw_fx: Any = n_fractions
    if type(raw_fx) is bool or not isinstance(raw_fx, int | np.integer):
        raise ContractViolationError(
            f"n_fractions must be an integer >= 1, got {type(raw_fx).__name__}."
        )
    fx = int(cast(int, raw_fx))
    if fx < 1:
        raise ContractViolationError(f"n_fractions must be >= 1, got {fx}.")

    raw_ab: Any = alpha_beta
    if type(raw_ab) is bool or not isinstance(raw_ab, int | float | np.number):
        raise ContractViolationError("alpha_beta must be a finite positive float.")
    ab = float(cast(float, raw_ab))
    if not isfinite(ab) or ab <= 0.0:
        raise ContractViolationError(f"alpha_beta must be finite and > 0, got {ab}.")
    return fx, ab


def _validate_dose_image(dose: SpatialImage, name: str = "dose") -> None:
    if not isinstance(cast(Any, dose), SpatialImage):
        raise ContractViolationError(f"{name} must be a SpatialImage instance.")
    if dose.intensity_unit != "Gy":
        raise ContractViolationError(
            f"{name} must have intensity_unit='Gy', got {dose.intensity_unit!r}."
        )
    arr = np.asarray(dose.array, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise InputError(f"{name} contains non-finite (NaN/inf) dose values.")
    if np.any(arr < 0.0):
        raise ContractViolationError(f"{name} must contain non-negative doses (Gy).")


@overload
def compute_bed(
    dose: float,
    *,
    n_fractions: int,
    alpha_beta: float,
) -> float: ...


@overload
def compute_bed(
    dose: SpatialImage,
    *,
    n_fractions: int,
    alpha_beta: float,
) -> SpatialImage: ...


def compute_bed(
    dose: float | SpatialImage,
    *,
    n_fractions: int,
    alpha_beta: float,
) -> float | SpatialImage:
    """Compute Linear-Quadratic Biologically Effective Dose (BED).

    Uses ``BED = D * (1 + (D / n_fractions) / (alpha/beta))`` for scalar doses
    in Gy or voxelwise on a 3D ``SpatialImage`` with ``intensity_unit == "Gy"``.
    """
    fx, ab = _validate_regimen_params(n_fractions, alpha_beta)
    if isinstance(dose, SpatialImage):
        _validate_dose_image(dose)
        arr = np.asarray(dose.array, dtype=np.float64)
        bed = arr * (1.0 + (arr / float(fx)) / ab)
        step = ProcessingStep(
            name="radiobiology.bed",
            parameters={
                "n_fractions": fx,
                "alpha_beta_gy": ab,
                "output_unit": "BED_Gy",
            },
        )
        return SpatialImage(
            array=bed.astype(np.float32),
            geometry=dose.geometry,
            intensity_unit="BED_Gy",
            lineage=(*dose.lineage, step),
        )

    raw_d: Any = dose
    if type(raw_d) is bool or not isinstance(raw_d, int | float | np.number):
        raise ContractViolationError("dose must be a non-negative float or SpatialImage.")
    d_val = float(cast(float, raw_d))
    if not isfinite(d_val) or d_val < 0.0:
        raise ContractViolationError(f"dose must be finite and >= 0.0 Gy, got {d_val}.")
    return float(d_val * (1.0 + (d_val / float(fx)) / ab))


@overload
def compute_eqd2(
    dose: float,
    *,
    n_fractions: int,
    alpha_beta: float,
) -> float: ...


@overload
def compute_eqd2(
    dose: SpatialImage,
    *,
    n_fractions: int,
    alpha_beta: float,
) -> SpatialImage: ...


def compute_eqd2(
    dose: float | SpatialImage,
    *,
    n_fractions: int,
    alpha_beta: float,
) -> float | SpatialImage:
    """Compute Equivalent Dose in 2 Gy fractions (EQD2) via the Linear-Quadratic model.

    Uses ``EQD2 = BED / (1 + 2 / (alpha/beta))`` for scalar doses or 3D
    ``SpatialImage`` dose grids (``intensity_unit == "Gy"``).
    """
    fx, ab = _validate_regimen_params(n_fractions, alpha_beta)
    denom = 1.0 + (2.0 / ab)
    if isinstance(dose, SpatialImage):
        _validate_dose_image(dose)
        arr = np.asarray(dose.array, dtype=np.float64)
        eqd2 = (arr * (1.0 + (arr / float(fx)) / ab)) / denom
        step = ProcessingStep(
            name="radiobiology.eqd2",
            parameters={
                "n_fractions": fx,
                "alpha_beta_gy": ab,
                "output_unit": "EQD2_Gy",
            },
        )
        return SpatialImage(
            array=eqd2.astype(np.float32),
            geometry=dose.geometry,
            intensity_unit="EQD2_Gy",
            lineage=(*dose.lineage, step),
        )

    bed_val = compute_bed(dose, n_fractions=fx, alpha_beta=ab)
    return float(bed_val / denom)


def accumulate_eqd2_doses(
    courses: Sequence[tuple[SpatialImage, int, float]],
    *,
    affine_atol: float = 1e-4,
) -> SpatialImage:
    """Accumulate co-registered multi-course doses in EQD2 (``"EQD2_Gy"``).

    Parameters
    ----------
    courses : Sequence[tuple[SpatialImage, int, float]]
        Non-empty sequence of ``(dose_gy, n_fractions, alpha_beta)`` tuples.
        All dose images must already be co-registered onto the exact same
        3D grid (shape, coordinate system, and affine within ``affine_atol``).
    affine_atol : float, optional
        Absolute affine matching tolerance in mm. Defaults to ``1e-4``.

    Returns
    -------
    SpatialImage
        Accumulated 3D EQD2 volume with ``intensity_unit="EQD2_Gy"`` and full
        radiobiological accumulation lineage.
    """
    if not courses:
        raise ContractViolationError("accumulate_eqd2_doses requires at least one course.")

    first_dose, first_fx, first_ab = courses[0]
    _validate_dose_image(first_dose, name="courses[0].dose")
    _validate_regimen_params(first_fx, first_ab)
    ref_geom = first_dose.geometry

    total_eqd2 = np.zeros(ref_geom.shape, dtype=np.float64)
    course_records: list[dict[str, Any]] = []
    for idx, (dose_img, n_fx, ab) in enumerate(courses):
        _validate_dose_image(dose_img, name=f"courses[{idx}].dose")
        fx_i, ab_i = _validate_regimen_params(n_fx, ab)
        g = dose_img.geometry
        if g.shape != ref_geom.shape or g.axes != ref_geom.axes:
            raise GeometryError(
                f"courses[{idx}] shape/axes {(g.shape, g.axes)} do not match "
                f"reference {(ref_geom.shape, ref_geom.axes)}."
            )
        if g.coordinate_system != ref_geom.coordinate_system:
            raise GeometryError(
                f"courses[{idx}] coordinate_system {g.coordinate_system!r} does not match "
                f"reference {ref_geom.coordinate_system!r}."
            )
        if not np.allclose(g.affine, ref_geom.affine, atol=affine_atol, rtol=0.0):
            raise GeometryError(
                f"courses[{idx}] affine does not match reference within {affine_atol} mm; "
                "register and resample courses before EQD2 accumulation."
            )

        arr = np.asarray(dose_img.array, dtype=np.float64)
        denom = 1.0 + (2.0 / ab_i)
        total_eqd2 += (arr * (1.0 + (arr / float(fx_i)) / ab_i)) / denom
        course_records.append({"n_fractions": fx_i, "alpha_beta_gy": ab_i})

    step = ProcessingStep(
        name="radiobiology.accumulate_eqd2",
        parameters={"n_courses": len(courses), "courses": course_records, "output_unit": "EQD2_Gy"},
    )
    return SpatialImage(
        array=total_eqd2.astype(np.float32),
        geometry=ref_geom,
        intensity_unit="EQD2_Gy",
        lineage=(*first_dose.lineage, step),
    )


@dataclass(frozen=True)
class DoseConstraint:
    """Declarative DVH constraint for target coverage or OAR sparing.

    Parameters
    ----------
    roi_name : str
        Target or OAR structure name matching keys in ``dvhs``.
    metric : ConstraintMetric
        Supported metric: ``"dmean"``, ``"dmax"``, ``"dmin"``, ``"d98"``,
        ``"d95"``, ``"d50"``, ``"d2"``, ``"d_at_pct"`` (requires ``threshold``
        in ``[0, 100]`` %), ``"v_at_gy_pct"`` (requires ``threshold`` in Gy),
        or ``"v_at_gy_cc"`` (requires ``threshold`` in Gy).
    operator : ConstraintOperator
        Comparison operator: ``"<="``, ``"<"``, ``">="``, or ``">"``.
    limit : float
        Constraint limit in Gy (for dose metrics), ``%`` (for ``v_at_gy_pct``),
        or ``cc`` (for ``v_at_gy_cc``).
    threshold : float | None, optional
        Parameter for ``d_at_pct`` (% volume) or ``v_at_gy_*`` (Gy threshold).
    description : str, optional
        Optional human-readable clinical guideline note (e.g., QUANTEC/HyTEC).
    """

    roi_name: str
    metric: ConstraintMetric
    operator: ConstraintOperator
    limit: float
    threshold: float | None = None
    description: str = ""

    def __post_init__(self) -> None:
        """Validate constraint syntax, operators, and threshold requirements."""
        if type(self.roi_name) is not str or not self.roi_name.strip():
            raise ContractViolationError("DoseConstraint.roi_name must be a non-empty string.")
        if self.metric not in _THRESHOLD_METRICS and self.metric not in _NO_THRESHOLD_METRICS:
            raise ContractViolationError(f"Unsupported DoseConstraint.metric: {self.metric!r}.")
        if self.operator not in ("<=", "<", ">=", ">"):
            raise ContractViolationError(f"Unsupported DoseConstraint.operator: {self.operator!r}.")
        if not isfinite(self.limit):
            raise ContractViolationError(f"DoseConstraint.limit must be finite, got {self.limit}.")
        if self.metric in _THRESHOLD_METRICS:
            if self.threshold is None or not isfinite(self.threshold):
                raise ContractViolationError(
                    f"DoseConstraint with metric={self.metric!r} requires a finite threshold."
                )
            if self.metric == "d_at_pct" and (self.threshold < 0.0 or self.threshold > 100.0):
                raise ContractViolationError(
                    f"d_at_pct threshold must be in [0, 100], got {self.threshold}."
                )
        elif self.threshold is not None:
            raise ContractViolationError(
                f"DoseConstraint with metric={self.metric!r} does not accept threshold."
            )


@dataclass(frozen=True)
class ConstraintEvaluation:
    """Evaluation outcome for a single :class:`DoseConstraint`."""

    constraint: DoseConstraint
    observed_value: float | None
    passed: bool | None
    margin: float | None
    unit: str
    status: Literal["evaluated", "missing_roi"]

    def to_dict(self) -> dict[str, Any]:
        """Serialize constraint evaluation outcome to a JSON-compatible dictionary."""
        return {
            "roi_name": self.constraint.roi_name,
            "metric": self.constraint.metric,
            "operator": self.constraint.operator,
            "limit": self.constraint.limit,
            "threshold": self.constraint.threshold,
            "observed_value": self.observed_value,
            "passed": self.passed,
            "margin": self.margin,
            "unit": self.unit,
            "status": self.status,
            "description": self.constraint.description,
        }


def _metric_unit(metric: ConstraintMetric) -> str:
    if metric == "v_at_gy_pct":
        return "%"
    if metric == "v_at_gy_cc":
        return "cc"
    return "Gy"


def _extract_dvh_metric(dvh: DVHResult, constraint: DoseConstraint) -> float:
    m = constraint.metric
    if m == "dmean":
        return dvh.mean_gy
    if m == "dmax":
        return dvh.max_gy
    if m == "dmin":
        return dvh.min_gy
    if m == "d98":
        return dvh.d98_gy
    if m == "d95":
        return dvh.d95_gy
    if m == "d50":
        return dvh.d50_gy
    if m == "d2":
        return dvh.d2_gy
    assert constraint.threshold is not None
    if m == "d_at_pct":
        return dvh.dose_at_volume(constraint.threshold)
    if m == "v_at_gy_pct":
        return dvh.volume_at_dose(constraint.threshold, relative=True)
    return dvh.volume_at_dose(constraint.threshold, relative=False)


def evaluate_dose_constraints(
    dvhs: Mapping[str, DVHResult],
    constraints: Sequence[DoseConstraint],
) -> tuple[ConstraintEvaluation, ...]:
    """Evaluate a sequence of :class:`DoseConstraint` rules against computed DVHs."""
    results: list[ConstraintEvaluation] = []
    for c in constraints:
        unit = _metric_unit(c.metric)
        dvh = dvhs.get(c.roi_name)
        if dvh is None:
            results.append(
                ConstraintEvaluation(
                    constraint=c,
                    observed_value=None,
                    passed=None,
                    margin=None,
                    unit=unit,
                    status="missing_roi",
                )
            )
            continue

        obs = float(_extract_dvh_metric(dvh, c))
        lim = float(c.limit)
        if c.operator == "<=":
            passed = obs <= lim
            margin = lim - obs
        elif c.operator == "<":
            passed = obs < lim
            margin = lim - obs
        elif c.operator == ">=":
            passed = obs >= lim
            margin = obs - lim
        else:
            passed = obs > lim
            margin = obs - lim

        results.append(
            ConstraintEvaluation(
                constraint=c,
                observed_value=obs,
                passed=passed,
                margin=margin,
                unit=unit,
                status="evaluated",
            )
        )
    return tuple(results)
