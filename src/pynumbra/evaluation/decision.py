# SPDX-License-Identifier: Apache-2.0
"""Decision Curve Analysis (Vickers & Elkin Net Benefit) for clinical utility evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.evaluation.survival import (
    compute_kaplan_meier_survival_at_horizon,
    validate_survival_horizon_time,
    validate_survival_time_events,
)

__all__ = [
    "DecisionCurveResult",
    "SurvivalDecisionCurveResult",
    "decision_curve_analysis",
    "survival_decision_curve_analysis",
]


@dataclass(frozen=True)
class DecisionCurveResult:
    """Clinical Net Benefit and interventions-avoided curves across risk thresholds.

    Parameters
    ----------
    n_samples : int
        Total number of evaluated subjects.
    n_positive : int
        Number of positive outcome cases (``y_true == 1``).
    prevalence : float
        Outcome prevalence (``n_positive / n_samples``).
    thresholds : numpy.ndarray
        1D array of evaluated probability decision thresholds ``p_t in (0, 1)``.
    net_benefit_model : numpy.ndarray
        Model net benefit at each threshold: ``TP/N - FP/N * (p_t / (1 - p_t))``.
    net_benefit_all : numpy.ndarray
        Treat-all strategy net benefit: ``prevalence - (1 - prevalence) * (p_t / (1 - p_t))``.
    net_benefit_none : numpy.ndarray
        Treat-none strategy net benefit (identically ``0.0``).
    net_interventions_avoided_per_100 : numpy.ndarray
        Net reduction in unnecessary interventions per 100 patients compared with
        treating all: ``100 * (NB_model - NB_all) / (p_t / (1 - p_t))``.
    findings : tuple[Finding, ...]
        Diagnostic findings (e.g., thresholds where model underperforms treat-none/all).
    """

    n_samples: int
    n_positive: int
    prevalence: float
    thresholds: NDArray[np.float64]
    net_benefit_model: NDArray[np.float64]
    net_benefit_all: NDArray[np.float64]
    net_benefit_none: NDArray[np.float64]
    net_interventions_avoided_per_100: NDArray[np.float64]
    findings: tuple[Finding, ...] = ()

    def __post_init__(self) -> None:
        """Freeze internal NumPy arrays."""
        for attr in (
            "thresholds",
            "net_benefit_model",
            "net_benefit_all",
            "net_benefit_none",
            "net_interventions_avoided_per_100",
        ):
            arr = np.array(getattr(self, attr), dtype=np.float64, copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, attr, arr)

    def to_dict(self) -> dict[str, Any]:
        """Serialize decision curve summary to a JSON-compatible dictionary."""
        return {
            "n_samples": self.n_samples,
            "n_positive": self.n_positive,
            "prevalence": self.prevalence,
            "thresholds": self.thresholds.tolist(),
            "net_benefit_model": self.net_benefit_model.tolist(),
            "net_benefit_all": self.net_benefit_all.tolist(),
            "net_benefit_none": self.net_benefit_none.tolist(),
            "net_interventions_avoided_per_100": self.net_interventions_avoided_per_100.tolist(),
            "findings": [f.to_dict() for f in self.findings],
        }


def decision_curve_analysis(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    thresholds: Sequence[float] | NDArray[Any] | None = None,
) -> DecisionCurveResult:
    """Compute Vickers & Elkin Decision Curve Analysis (Net Benefit) curves.

    Parameters
    ----------
    y_true : array_like
        1D binary ground-truth outcome array (``{0, 1}`` or ``bool``).
    y_prob : array_like
        1D predicted probability array in ``[0, 1]``.
    thresholds : Sequence[float] | ndarray | None, optional
        Decision probability thresholds strictly inside ``(0, 1)``. Defaults to
        19 evenly spaced thresholds from ``0.05`` to ``0.95``.
    """
    yt_raw = np.asarray(y_true)
    yp_raw = np.asarray(y_prob)
    if yt_raw.ndim != 1 or yp_raw.ndim != 1 or yt_raw.size == 0 or yt_raw.size != yp_raw.size:
        raise InputError("y_true and y_prob must be non-empty 1D arrays of equal length.")
    if np.issubdtype(yp_raw.dtype, np.bool_):
        raise ContractViolationError("y_prob must be numeric probabilities, not booleans.")

    if np.issubdtype(yt_raw.dtype, np.bool_):
        yt = yt_raw.astype(np.int64)
    else:
        try:
            yt_f = np.asarray(yt_raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ContractViolationError(f"y_true must be binary numeric or bool: {exc}") from exc
        if not np.all(np.isfinite(yt_f)) or not np.all((yt_f == 0.0) | (yt_f == 1.0)):
            raise InputError("y_true must contain only binary values {0, 1}.")
        yt = yt_f.astype(np.int64)

    try:
        yp = np.asarray(yp_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(f"y_prob must be numeric: {exc}") from exc
    if not np.all(np.isfinite(yp)) or np.any(yp < 0.0) or np.any(yp > 1.0):
        raise InputError("y_prob values must be finite and within [0.0, 1.0].")

    if thresholds is None:
        thresh_arr = np.linspace(0.05, 0.95, 19, dtype=np.float64)
    else:
        try:
            thresh_arr = np.asarray(thresholds, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ContractViolationError(f"thresholds must be numeric: {exc}") from exc
        if thresh_arr.ndim != 1 or thresh_arr.size == 0:
            raise ContractViolationError("thresholds must be a non-empty 1D sequence.")
        if (
            not np.all(np.isfinite(thresh_arr))
            or np.any(thresh_arr <= 0.0)
            or np.any(thresh_arr >= 1.0)
        ):
            raise ContractViolationError("thresholds must lie strictly within (0.0, 1.0).")

    n_samples = int(yt.size)
    n_pos = int(np.count_nonzero(yt == 1))
    prevalence = n_pos / float(n_samples)

    nb_model = np.empty_like(thresh_arr)
    nb_all = np.empty_like(thresh_arr)
    nb_none = np.zeros_like(thresh_arr)
    avoided = np.empty_like(thresh_arr)

    pos_mask = yt == 1
    neg_mask = yt == 0
    for idx, pt_val in enumerate(thresh_arr):
        pt = float(pt_val)
        odds = pt / (1.0 - pt)
        pred_pos = yp >= pt
        tp = float(np.count_nonzero(pred_pos & pos_mask))
        fp = float(np.count_nonzero(pred_pos & neg_mask))
        nb_m = (tp / float(n_samples)) - (fp / float(n_samples)) * odds
        nb_a = prevalence - (1.0 - prevalence) * odds
        nb_model[idx] = nb_m
        nb_all[idx] = nb_a
        avoided[idx] = 100.0 * (nb_m - nb_a) / odds

    findings: list[Finding] = []
    if np.any(nb_model < 0.0):
        findings.append(
            Finding(
                code="negative_net_benefit_thresholds",
                severity="warning",
                message=(
                    "Model achieves negative Net Benefit at one or more decision thresholds "
                    "(worse than treat-none; verify probability calibration)."
                ),
            )
        )
    elif not math.isfinite(float(np.sum(nb_model))):  # pragma: no cover
        pass

    return DecisionCurveResult(
        n_samples=n_samples,
        n_positive=n_pos,
        prevalence=prevalence,
        thresholds=thresh_arr,
        net_benefit_model=nb_model,
        net_benefit_all=nb_all,
        net_benefit_none=nb_none,
        net_interventions_avoided_per_100=avoided,
        findings=tuple(findings),
    )


@dataclass(frozen=True, slots=True)
class SurvivalDecisionCurveResult:
    """Vickers survival Decision Curve Analysis net benefit curves at a horizon."""

    n_samples: int
    n_events: int
    horizon_time: float
    observed_event_probability: float
    censoring_fraction_before_horizon: float
    thresholds: NDArray[np.float64]
    net_benefit_model: NDArray[np.float64]
    net_benefit_all: NDArray[np.float64]
    net_benefit_none: NDArray[np.float64]
    net_interventions_avoided_per_100: NDArray[np.float64]
    positive_threshold_min: float | None
    positive_threshold_max: float | None
    findings: tuple[Finding, ...] = ()

    def __post_init__(self) -> None:
        """Copy and freeze internal NumPy arrays."""
        for attr in (
            "thresholds",
            "net_benefit_model",
            "net_benefit_all",
            "net_benefit_none",
            "net_interventions_avoided_per_100",
        ):
            arr = np.array(getattr(self, attr), dtype=np.float64, copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, attr, arr)

    @property
    def positive_threshold_range(self) -> tuple[float, float] | None:
        """Return ``(min, max)`` thresholds with positive model net benefit, or ``None``."""
        if self.positive_threshold_min is None or self.positive_threshold_max is None:
            return None
        return (self.positive_threshold_min, self.positive_threshold_max)

    def to_dict(self) -> dict[str, Any]:
        """Serialize survival decision curves to a strict JSON-compatible dictionary."""
        return {
            "n_samples": self.n_samples,
            "n_events": self.n_events,
            "horizon_time": self.horizon_time,
            "observed_event_probability": self.observed_event_probability,
            "censoring_fraction_before_horizon": self.censoring_fraction_before_horizon,
            "thresholds": self.thresholds.tolist(),
            "net_benefit_model": self.net_benefit_model.tolist(),
            "net_benefit_all": self.net_benefit_all.tolist(),
            "net_benefit_none": self.net_benefit_none.tolist(),
            "net_interventions_avoided_per_100": (self.net_interventions_avoided_per_100.tolist()),
            "positive_threshold_min": self.positive_threshold_min,
            "positive_threshold_max": self.positive_threshold_max,
            "findings": [finding.to_dict() for finding in self.findings],
        }


def survival_decision_curve_analysis(
    times: ArrayLike,
    events: ArrayLike,
    predicted_event_risk: ArrayLike,
    *,
    horizon_time: float,
    thresholds: Sequence[float] | NDArray[Any] | None = None,
) -> SurvivalDecisionCurveResult:
    r"""Compute Vickers survival Decision Curve Analysis net benefit at a horizon.

    For each probability threshold ``p_t``, screen-positive rows satisfy
    ``predicted_event_risk >= p_t``. Kaplan-Meier event risk at ``horizon_time``
    among screen-positive rows, ``1 - S_KM(t | p >= p_t)``, and overall,
    ``1 - S_KM(t)``, define:

    .. math::

        \text{NB}(p_t) = P(\hat{p} \ge p_t) \left[(1 - S_+)
        - S_+ \frac{p_t}{1 - p_t}\right]

    with treat-all net benefit ``(1 - S_{\text{KM}}) - S_{\text{KM}} p_t/(1-p_t)``
    and treat-none net benefit ``0``. Findings warn on high censoring before the
    horizon, failure to beat treat-none or treat-all, and screen-positive
    subgroups whose maximum follow-up is below ``horizon_time``
    (``subgroup_insufficient_horizon_followup``).

    Parameters
    ----------
    times : array_like
        1D finite non-negative follow-up times aligned with all inputs.
    events : array_like
        1D binary event indicators (``1`` event, ``0`` right-censored).
    predicted_event_risk : array_like
        1D finite predicted event probability at ``horizon_time`` in ``[0, 1]``.
    horizon_time : float
        Positive finite evaluation horizon in the same unit as ``times``.
    thresholds : sequence of float | None, optional
        Decision thresholds strictly inside ``(0, 1)``. Defaults to 19 evenly
        spaced thresholds from ``0.05`` to ``0.95``.

    Returns
    -------
    SurvivalDecisionCurveResult
        Net benefit curves, net interventions avoided per 100 rows, positive
        threshold range, and diagnostic findings.
    """
    tau = validate_survival_horizon_time(horizon_time)
    times_arr, events_arr = validate_survival_time_events(times, events)
    n_samples = int(times_arr.size)
    raw_pred = np.asarray(predicted_event_risk)
    if raw_pred.ndim != 1 or raw_pred.size != n_samples:
        raise InputError(
            f"predicted_event_risk must be a 1D array of length {n_samples}, "
            f"got shape {raw_pred.shape}."
        )
    if np.issubdtype(raw_pred.dtype, np.bool_):
        raise ContractViolationError("predicted_event_risk must be numeric, not booleans.")
    if raw_pred.dtype.kind in {"U", "S"}:
        raise ContractViolationError("predicted_event_risk must be numeric, not strings.")
    try:
        pred_risk = np.asarray(raw_pred, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(
            f"predicted_event_risk must be numeric probabilities: {exc}"
        ) from exc
    if (
        not np.all(np.isfinite(pred_risk))
        or bool(np.any(pred_risk < 0.0))
        or bool(np.any(pred_risk > 1.0))
    ):
        raise InputError("predicted_event_risk must contain finite probabilities in [0, 1].")

    if thresholds is None:
        threshold_array = np.linspace(0.05, 0.95, 19, dtype=np.float64)
    else:
        raw_thresholds = np.asarray(thresholds)
        if raw_thresholds.ndim != 1 or raw_thresholds.size == 0:
            raise ContractViolationError("thresholds must be a non-empty 1D sequence.")
        if np.issubdtype(raw_thresholds.dtype, np.bool_):
            raise ContractViolationError("thresholds must be numeric, not booleans.")
        if raw_thresholds.dtype.kind in {"U", "S"}:
            raise ContractViolationError("thresholds must be numeric, not strings.")
        try:
            threshold_array = np.asarray(raw_thresholds, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ContractViolationError(f"thresholds must be numeric: {exc}") from exc
        if (
            not np.all(np.isfinite(threshold_array))
            or bool(np.any(threshold_array <= 0.0))
            or bool(np.any(threshold_array >= 1.0))
        ):
            raise ContractViolationError("thresholds must lie strictly within (0.0, 1.0).")

    overall_survival = compute_kaplan_meier_survival_at_horizon(times_arr, events_arr, tau)
    overall_event_probability = float(1.0 - overall_survival)
    n_events = int(np.count_nonzero(events_arr))
    censored_before = int(np.count_nonzero((times_arr < tau) & ~events_arr))
    censoring_fraction = float(censored_before / n_samples)

    nb_model = np.empty_like(threshold_array)
    nb_all = np.empty_like(threshold_array)
    nb_none = np.zeros_like(threshold_array)
    avoided = np.empty_like(threshold_array)
    n_subgroup_short_followup = 0
    for index, raw_threshold in enumerate(threshold_array.tolist()):
        pt = float(raw_threshold)
        odds = pt / (1.0 - pt)
        positive_mask = pred_risk >= pt
        n_positive = int(np.count_nonzero(positive_mask))
        if n_positive == 0:
            nb_m = 0.0
        else:
            positive_times = np.asarray(times_arr[positive_mask], dtype=np.float64)
            if float(np.max(positive_times)) < tau:
                n_subgroup_short_followup += 1
            positive_survival = compute_kaplan_meier_survival_at_horizon(
                positive_times,
                np.asarray(events_arr[positive_mask], dtype=np.bool_),
                tau,
            )
            proportion_positive = float(n_positive / n_samples)
            nb_m = proportion_positive * ((1.0 - positive_survival) - positive_survival * odds)
        nb_a = overall_event_probability - overall_survival * odds
        nb_model[index] = nb_m
        nb_all[index] = nb_a
        avoided[index] = 100.0 * (nb_m - nb_a) / odds

    positive_mask = nb_model > 0.0
    if bool(np.any(positive_mask)):
        positive_min = float(np.min(threshold_array[positive_mask]))
        positive_max = float(np.max(threshold_array[positive_mask]))
    else:
        positive_min = None
        positive_max = None

    findings: list[Finding] = []
    if censoring_fraction > 0.25:
        findings.append(
            Finding(
                code="high_censoring_before_horizon",
                severity="warning",
                message=(
                    f"Censoring before horizon_time is {censoring_fraction:.3f} of rows; "
                    "survival net benefit assumes independent censoring."
                ),
            )
        )
    if n_subgroup_short_followup > 0:
        findings.append(
            Finding(
                code="subgroup_insufficient_horizon_followup",
                severity="warning",
                message=(
                    "Screen-positive subgroup maximum follow-up is below horizon_time at "
                    f"{n_subgroup_short_followup} evaluated threshold(s); subgroup "
                    "Kaplan-Meier survival has no at-risk support at horizon_time."
                ),
            )
        )
    if positive_min is None:
        findings.append(
            Finding(
                code="model_fails_to_beat_treat_none",
                severity="warning",
                message="Model net benefit is not positive at any evaluated threshold.",
            )
        )
    if not bool(np.any(nb_model > nb_all + 1e-12)):
        findings.append(
            Finding(
                code="model_fails_to_beat_treat_all",
                severity="warning",
                message="Model net benefit does not exceed treat-all at any evaluated threshold.",
            )
        )
    return SurvivalDecisionCurveResult(
        n_samples=n_samples,
        n_events=n_events,
        horizon_time=tau,
        observed_event_probability=overall_event_probability,
        censoring_fraction_before_horizon=censoring_fraction,
        thresholds=threshold_array,
        net_benefit_model=nb_model,
        net_benefit_all=nb_all,
        net_benefit_none=nb_none,
        net_interventions_avoided_per_100=avoided,
        positive_threshold_min=positive_min,
        positive_threshold_max=positive_max,
        findings=tuple(findings),
    )
