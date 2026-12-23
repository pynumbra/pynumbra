# SPDX-License-Identifier: Apache-2.0
"""Time-to-event survival evaluation: Kaplan-Meier, Harrell C, IPCW Brier & competing risks."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "CompetingRisksResult",
    "IntegratedBrierResult",
    "KaplanMeierResult",
    "SiteSurvivalReport",
    "SiteSurvivalSummary",
    "SurvivalCalibrationBin",
    "SurvivalHorizonCalibration",
    "SurvivalMetrics",
    "SurvivalRecalibrator",
    "compute_integrated_brier_score",
    "compute_kaplan_meier",
    "evaluate_competing_risks",
    "evaluate_site_survival",
    "evaluate_survival",
    "evaluate_survival_calibration",
    "fit_survival_recalibrator",
]

_EMPTY_BRIER: Mapping[float, float | None] = MappingProxyType({})


@dataclass(frozen=True)
class SurvivalMetrics:
    """Right-censored time-to-event evaluation metrics.

    Notes
    -----
    Harrell's concordance index evaluates comparable pairs ``(i, j)`` where
    either ``T_i < T_j`` and ``event_observed[i] == 1``, or ``T_i == T_j`` with
    one observed event and one censored observation (the event subject is
    expected to carry higher risk). Ties in ``risk_scores`` score ``0.5``.
    Pairs with simultaneous observed events (``T_i == T_j`` and both observed)
    are treated as non-comparable, matching standard censored concordance conventions.
    """

    n_samples: int
    n_events: int
    censoring_fraction: float
    n_comparable_pairs: int
    c_index: float | None
    ipcw_brier_by_horizon: Mapping[float, float | None] = field(
        default_factory=lambda: _EMPTY_BRIER
    )
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize survival metrics to a JSON-compatible dictionary."""
        return {
            "n_samples": self.n_samples,
            "n_events": self.n_events,
            "censoring_fraction": self.censoring_fraction,
            "n_comparable_pairs": self.n_comparable_pairs,
            "c_index": self.c_index,
            "ipcw_brier_by_horizon": {
                str(float(tau)): val for tau, val in sorted(self.ipcw_brier_by_horizon.items())
            },
            "findings": [f.to_dict() for f in self.findings],
        }


def _compute_harrell_c_index(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
    risks: NDArray[np.float64],
) -> tuple[int, float | None]:
    n = len(times)
    comparable = 0
    concordant = 0.0
    for i in range(n):
        t_i = times[i]
        e_i = events[i]
        r_i = risks[i]
        for j in range(i + 1, n):
            t_j = times[j]
            e_j = events[j]
            r_j = risks[j]

            if t_i < t_j and e_i:
                comparable += 1
                if r_i > r_j:
                    concordant += 1.0
                elif r_i == r_j:
                    concordant += 0.5
            elif t_j < t_i and e_j:
                comparable += 1
                if r_j > r_i:
                    concordant += 1.0
                elif r_j == r_i:
                    concordant += 0.5
            elif t_i == t_j and e_i != e_j:
                comparable += 1
                r_ev = r_i if e_i else r_j
                r_ce = r_j if e_i else r_i
                if r_ev > r_ce:
                    concordant += 1.0
                elif r_ev == r_ce:
                    concordant += 0.5

    if comparable == 0:
        return 0, None
    return comparable, float(concordant / comparable)


def _kaplan_meier_censoring_jumps(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return unique censoring times ``t_k`` and survival ``G(t_k) = P(C > t_k)``."""
    censored = ~events
    cens_times = np.unique(times[censored])
    if cens_times.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    g_vals = np.empty(cens_times.size, dtype=np.float64)
    surv = 1.0
    for idx, t_k in enumerate(cens_times):
        n_risk = int(np.count_nonzero(times >= t_k))
        d_cens = int(np.count_nonzero((times == t_k) & censored))
        if n_risk > 0:
            surv *= 1.0 - (d_cens / n_risk)
        g_vals[idx] = surv
    return cens_times, g_vals


def _eval_censoring_survival(
    cens_times: NDArray[np.float64],
    g_vals: NDArray[np.float64],
    t_query: float,
    *,
    strict_before: bool,
) -> float:
    if cens_times.size == 0:
        return 1.0
    side = "left" if strict_before else "right"
    pos = int(np.searchsorted(cens_times, t_query, side=side)) - 1
    if pos < 0:
        return 1.0
    return float(g_vals[pos])


def _compute_ipcw_brier_at_horizon(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
    surv_probs: NDArray[np.float64],
    tau: float,
    cens_times: NDArray[np.float64],
    g_vals: NDArray[np.float64],
) -> float | None:
    total = 0.0
    n = len(times)
    g_tau: float | None = None
    for i in range(n):
        t_i = float(times[i])
        e_i = bool(events[i])
        s_i = float(surv_probs[i])
        if t_i <= tau and e_i:
            g_ti = _eval_censoring_survival(cens_times, g_vals, t_i, strict_before=True)
            if g_ti <= 1e-12:
                return None
            total += ((0.0 - s_i) ** 2) / g_ti
        elif t_i > tau:
            if g_tau is None:
                g_tau = _eval_censoring_survival(cens_times, g_vals, tau, strict_before=False)
                if g_tau <= 1e-12:
                    return None
            total += ((1.0 - s_i) ** 2) / g_tau
    return float(total / n)


def evaluate_survival(
    event_times: Sequence[float] | NDArray[Any],
    event_observed: Sequence[int] | Sequence[bool] | NDArray[Any],
    risk_scores: Sequence[float] | NDArray[Any],
    *,
    survival_probs_by_horizon: Mapping[float, Sequence[float] | NDArray[Any]] | None = None,
) -> SurvivalMetrics:
    """Compute censored survival discrimination (Harrell C) and calibration (IPCW Brier).

    Parameters
    ----------
    event_times : array_like
        1D non-negative finite follow-up / event times.
    event_observed : array_like
        1D event indicators aligned with ``event_times`` (``1``/``True`` = event,
        ``0``/``False`` = right-censored).
    risk_scores : array_like
        1D continuous risk scores where **higher** score implies **higher** hazard
        (shorter expected survival).
    survival_probs_by_horizon : Mapping[float, array_like] | None, optional
        Optional mapping from evaluation horizon ``tau > 0`` (same time units as
        ``event_times``) to predicted survival probabilities ``P(T > tau)`` in
        ``[0, 1]`` for computing Graf et al. (1999) IPCW Brier scores.

    Returns
    -------
    SurvivalMetrics
        Comparable pair count, Harrell's C-index, IPCW Brier scores, and warnings.
    """
    t_raw = np.asarray(event_times)
    e_raw = np.asarray(event_observed)
    r_raw = np.asarray(risk_scores)

    if t_raw.ndim != 1 or e_raw.ndim != 1 or r_raw.ndim != 1:
        raise ContractViolationError(
            "event_times, event_observed, and risk_scores must all be 1D arrays."
        )
    if t_raw.size == 0 or not (t_raw.size == e_raw.size == r_raw.size):
        raise InputError(
            "event_times, event_observed, and risk_scores must be non-empty and equal length."
        )
    if np.issubdtype(t_raw.dtype, np.bool_) or np.issubdtype(r_raw.dtype, np.bool_):
        raise ContractViolationError("event_times and risk_scores must be numeric, not booleans.")

    try:
        times = np.asarray(t_raw, dtype=np.float64)
        risks = np.asarray(r_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(f"event_times and risk_scores must be numeric: {exc}") from exc

    if not np.all(np.isfinite(times)) or np.any(times < 0.0):
        raise InputError("event_times must be finite and non-negative.")
    if not np.all(np.isfinite(risks)):
        raise InputError("risk_scores must contain only finite numbers.")

    if np.issubdtype(e_raw.dtype, np.bool_):
        events = e_raw.astype(np.bool_)
    else:
        try:
            e_float = np.asarray(e_raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ContractViolationError(
                f"event_observed must be binary numeric or bool: {exc}"
            ) from exc
        if not np.all(np.isfinite(e_float)) or not np.all((e_float == 0.0) | (e_float == 1.0)):
            raise InputError("event_observed must contain only binary values {0, 1}.")
        events = e_float == 1.0

    n_samples = int(times.size)
    n_events = int(np.count_nonzero(events))
    censoring_fraction = float((n_samples - n_events) / n_samples)

    comparable, c_index = _compute_harrell_c_index(times, events, risks)
    findings: list[Finding] = []
    if c_index is None:
        findings.append(
            Finding(
                code="no_comparable_pairs",
                message="Zero comparable pairs found; Harrell's C-index is undefined.",
                severity="warning",
            )
        )

    brier_out: dict[float, float | None] = {}
    if survival_probs_by_horizon is not None:
        cens_times, g_vals = _kaplan_meier_censoring_jumps(times, events)
        beyond_support: list[float] = []
        for raw_tau, probs in survival_probs_by_horizon.items():
            if type(raw_tau) is bool or not np.isfinite(raw_tau) or float(raw_tau) <= 0.0:
                raise ContractViolationError(
                    f"Survival evaluation horizon must be positive finite float, got {raw_tau!r}."
                )
            tau = float(raw_tau)
            p_raw = np.asarray(probs)
            if np.issubdtype(p_raw.dtype, np.bool_):
                raise ContractViolationError(
                    f"Survival probabilities at horizon {tau} must be numeric, not booleans."
                )
            try:
                surv_probs = np.asarray(p_raw, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ContractViolationError(
                    f"Survival probabilities at horizon {tau} must be numeric: {exc}"
                ) from exc
            if surv_probs.ndim != 1 or surv_probs.size != n_samples:
                raise InputError(
                    f"Survival probabilities at horizon {tau} must have shape ({n_samples},), "
                    f"got {surv_probs.shape}."
                )
            if (
                not np.all(np.isfinite(surv_probs))
                or np.any(surv_probs < 0.0)
                or np.any(surv_probs > 1.0)
            ):
                raise InputError(
                    f"Survival probabilities at horizon {tau} must be finite and within [0, 1]."
                )
            score = _compute_ipcw_brier_at_horizon(
                times, events, surv_probs, tau, cens_times, g_vals
            )
            brier_out[tau] = score
            if score is None:
                beyond_support.append(tau)

        if beyond_support:
            findings.append(
                Finding(
                    code="ipcw_horizon_beyond_support",
                    message=(
                        "Censoring survival G(t) dropped to zero for horizon(s) "
                        f"{sorted(beyond_support)}; IPCW Brier set to None."
                    ),
                    severity="warning",
                )
            )

    return SurvivalMetrics(
        n_samples=n_samples,
        n_events=n_events,
        censoring_fraction=censoring_fraction,
        n_comparable_pairs=comparable,
        c_index=c_index,
        ipcw_brier_by_horizon=MappingProxyType(brier_out),
        findings=tuple(findings),
    )


@dataclass(frozen=True)
class CompetingRisksResult:
    """Aalen-Johansen Cumulative Incidence Function (CIF) competing-risks evaluation."""

    n_samples: int
    target_event: int
    n_target_events: int
    n_competing_events: int
    n_censored: int
    event_times: NDArray[np.float64]
    aalen_johansen_cif: NDArray[np.float64]
    naive_one_minus_km: NDArray[np.float64]
    cif_by_horizon: Mapping[float, float]
    cause_specific_c_index: float | None = None
    findings: tuple[Finding, ...] = ()

    def __post_init__(self) -> None:
        """Freeze internal NumPy curves."""
        for attr in ("event_times", "aalen_johansen_cif", "naive_one_minus_km"):
            arr = np.array(getattr(self, attr), dtype=np.float64, copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, attr, arr)

    def to_dict(self) -> dict[str, Any]:
        """Serialize competing-risks summary to a JSON-compatible dictionary."""
        return {
            "n_samples": self.n_samples,
            "target_event": self.target_event,
            "n_target_events": self.n_target_events,
            "n_competing_events": self.n_competing_events,
            "n_censored": self.n_censored,
            "event_times": self.event_times.tolist(),
            "aalen_johansen_cif": self.aalen_johansen_cif.tolist(),
            "naive_one_minus_km": self.naive_one_minus_km.tolist(),
            "cif_by_horizon": {
                str(float(k)): float(v) for k, v in sorted(self.cif_by_horizon.items())
            },
            "cause_specific_c_index": self.cause_specific_c_index,
            "findings": [f.to_dict() for f in self.findings],
        }


def evaluate_competing_risks(
    event_times: ArrayLike,
    event_types: ArrayLike,
    *,
    target_event: int = 1,
    risk_scores: ArrayLike | None = None,
    horizons: Sequence[float] | None = None,
) -> CompetingRisksResult:
    """Compute exact Aalen-Johansen CIF vs. naive ``1 - KM`` under competing risks.

    ``event_types`` uses ``0`` for right-censored observations, ``target_event``
    (default ``1``) for the event of interest, and any integer ``>= 1`` other
    than ``target_event`` for competing events.
    """
    t_raw = np.asarray(event_times)
    e_raw = np.asarray(event_types)
    if t_raw.ndim != 1 or e_raw.ndim != 1 or t_raw.size == 0 or t_raw.size != e_raw.size:
        raise InputError("event_times and event_types must be non-empty 1D arrays of equal length.")
    if np.issubdtype(t_raw.dtype, np.bool_) or np.issubdtype(e_raw.dtype, np.bool_):
        raise ContractViolationError("event_times and event_types must be numeric, not booleans.")
    if type(target_event) is bool or target_event < 1:
        raise ContractViolationError(f"target_event must be an integer >= 1, got {target_event}.")

    try:
        times = np.asarray(t_raw, dtype=np.float64)
        e_flt = np.asarray(e_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(f"event_times and event_types must be numeric: {exc}") from exc

    if not np.all(np.isfinite(times)) or np.any(times < 0.0):
        raise InputError("event_times must be finite and non-negative.")
    if (
        not np.all(np.isfinite(e_flt))
        or np.any(e_flt < 0.0)
        or not np.all(e_flt == np.floor(e_flt))
    ):
        raise InputError("event_types must contain non-negative integers (0=censored, >=1=event).")
    events = e_flt.astype(np.int64)

    n_samples = int(times.size)
    n_target = int(np.count_nonzero(events == target_event))
    n_competing = int(np.count_nonzero((events > 0) & (events != target_event)))
    n_censored = int(np.count_nonzero(events == 0))

    c_idx: float | None = None
    if risk_scores is not None:
        r_raw = np.asarray(risk_scores)
        if r_raw.ndim != 1 or r_raw.size != n_samples or np.issubdtype(r_raw.dtype, np.bool_):
            raise ContractViolationError(
                f"risk_scores must be a 1D numeric array of length {n_samples}."
            )
        risks = np.asarray(r_raw, dtype=np.float64)
        if not np.all(np.isfinite(risks)):
            raise InputError("risk_scores must contain finite values.")
        # Cause-specific concordance treats competing events as censored at their event time
        _, c_idx = _compute_harrell_c_index(times, events == target_event, risks)

    uniq_t = np.sort(np.unique(times[events > 0]))
    s_overall = 1.0
    s_naive = 1.0
    cif = 0.0
    aj_list: list[float] = []
    naive_list: list[float] = []
    for ut in uniq_t:
        at_risk = float(np.count_nonzero(times >= ut))
        d_all = float(np.count_nonzero((times == ut) & (events > 0)))
        d_tgt = float(np.count_nonzero((times == ut) & (events == target_event)))
        cif += s_overall * (d_tgt / max(at_risk, 1.0))
        s_overall *= 1.0 - d_all / max(at_risk, 1.0)
        s_naive *= 1.0 - d_tgt / max(at_risk, 1.0)
        aj_list.append(cif)
        naive_list.append(1.0 - s_naive)

    aj_arr = np.array(aj_list, dtype=np.float64)
    naive_arr = np.array(naive_list, dtype=np.float64)

    cif_horizons: dict[float, float] = {}
    if horizons is not None:
        for raw_h in horizons:
            if type(raw_h) is bool or not np.isfinite(raw_h) or float(raw_h) <= 0.0:
                raise ContractViolationError(
                    f"Competing-risks horizon must be positive finite float, got {raw_h!r}."
                )
            tau = float(raw_h)
            pos = int(np.searchsorted(uniq_t, tau, side="right")) - 1
            cif_horizons[tau] = float(aj_arr[pos]) if pos >= 0 else 0.0

    findings: list[Finding] = []
    if n_competing > 0 and aj_arr.size > 0 and float(naive_arr[-1] - aj_arr[-1]) > 1e-6:
        findings.append(
            Finding(
                code="naive_km_competing_risk_upward_bias",
                severity="info",
                message=(
                    f"Naive (1 - KM) end-of-followup estimate ({float(naive_arr[-1]):.3f}) "
                    f"exceeds Aalen-Johansen CIF ({float(aj_arr[-1]):.3f}) due to "
                    f"{n_competing} competing event(s)."
                ),
            )
        )

    return CompetingRisksResult(
        n_samples=n_samples,
        target_event=target_event,
        n_target_events=n_target,
        n_competing_events=n_competing,
        n_censored=n_censored,
        event_times=uniq_t,
        aalen_johansen_cif=aj_arr,
        naive_one_minus_km=naive_arr,
        cif_by_horizon=MappingProxyType(cif_horizons),
        cause_specific_c_index=c_idx,
        findings=tuple(findings),
    )


def _validate_time_event_arrays(
    event_times: Sequence[float] | NDArray[Any] | ArrayLike,
    event_observed: Sequence[int] | Sequence[bool] | NDArray[Any] | ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Validate 1D finite non-negative follow-up times and binary event indicators."""
    t_raw = np.asarray(event_times)
    e_raw = np.asarray(event_observed)
    if t_raw.ndim != 1 or e_raw.ndim != 1:
        raise ContractViolationError("event_times and event_observed must both be 1D arrays.")
    if t_raw.size == 0 or t_raw.size != e_raw.size:
        raise InputError("event_times and event_observed must be non-empty and equal length.")
    if np.issubdtype(t_raw.dtype, np.bool_):
        raise ContractViolationError("event_times must be numeric, not booleans.")
    try:
        times = np.asarray(t_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(f"event_times must be numeric: {exc}") from exc
    if not np.all(np.isfinite(times)) or np.any(times < 0.0):
        raise InputError("event_times must be finite and non-negative.")

    if np.issubdtype(e_raw.dtype, np.bool_):
        events = e_raw.astype(np.bool_)
    else:
        try:
            e_float = np.asarray(e_raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ContractViolationError(
                f"event_observed must be binary numeric or bool: {exc}"
            ) from exc
        if not np.all(np.isfinite(e_float)) or not np.all((e_float == 0.0) | (e_float == 1.0)):
            raise InputError("event_observed must contain only binary values {0, 1}.")
        events = e_float == 1.0
    return times, events


@dataclass(frozen=True)
class KaplanMeierResult:
    """Right-censored Kaplan-Meier survival step curve with Greenwood pointwise CIs.

    Parameters
    ----------
    n_samples : int
        Total number of subjects at baseline.
    n_events : int
        Total number of observed events.
    n_censored : int
        Total number of right-censored observations.
    time_unit : str
        Explicit follow-up time unit (e.g., ``"months"``, ``"days"``, ``"years"``).
    ci_level : float
        Two-sided pointwise confidence level strictly in ``(0, 1)``.
    times : numpy.ndarray
        1D non-decreasing time coordinates (in ``time_unit``) starting at ``0.0``,
        including all unique event times and extended flatly to maximum follow-up
        time when censoring occurs after the last event.
    survival : numpy.ndarray
        1D survival probabilities ``S(t)`` in ``[0, 1]`` aligned with ``times``.
    ci_low : numpy.ndarray
        1D Greenwood pointwise lower confidence bounds clamped to ``[0, 1]``.
    ci_high : numpy.ndarray
        1D Greenwood pointwise upper confidence bounds clamped to ``[0, 1]``.
    censored_times : numpy.ndarray
        1D unique follow-up times (in ``time_unit``) with at least one censored subject.
    censored_survival : numpy.ndarray
        1D survival probabilities ``S(t)`` evaluated after simultaneous events at
        each censoring time (events-before-censoring tie handling).
    at_risk_table : tuple[Mapping[str, float | int], ...]
        Immutable per-timepoint risk table entries containing ``"time"``,
        ``"n_at_risk"``, ``"n_events"``, and ``"n_censored"``.
    median_survival : float | None
        Earliest time ``t`` where ``S(t) <= 0.5``, or ``None`` if survival never
        reaches ``<= 0.5``.
    findings : tuple[Finding, ...]
        Diagnostic findings (e.g., ``km_all_censored`` when zero events occur).
    """

    n_samples: int
    n_events: int
    n_censored: int
    time_unit: str
    ci_level: float
    times: NDArray[np.float64]
    survival: NDArray[np.float64]
    ci_low: NDArray[np.float64]
    ci_high: NDArray[np.float64]
    censored_times: NDArray[np.float64]
    censored_survival: NDArray[np.float64]
    at_risk_table: tuple[Mapping[str, float | int], ...]
    median_survival: float | None
    findings: tuple[Finding, ...] = ()

    def __post_init__(self) -> None:
        """Copy and freeze internal NumPy arrays and risk-table mappings."""
        for attr in (
            "times",
            "survival",
            "ci_low",
            "ci_high",
            "censored_times",
            "censored_survival",
        ):
            arr = np.array(getattr(self, attr), dtype=np.float64, copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, attr, arr)
        frozen_table = tuple(MappingProxyType(dict(row)) for row in self.at_risk_table)
        object.__setattr__(self, "at_risk_table", frozen_table)

    def to_dict(self) -> dict[str, Any]:
        """Serialize Kaplan-Meier curve and risk table to a strict JSON dictionary."""
        return {
            "n_samples": self.n_samples,
            "n_events": self.n_events,
            "n_censored": self.n_censored,
            "time_unit": self.time_unit,
            "ci_level": self.ci_level,
            "times": self.times.tolist(),
            "survival": self.survival.tolist(),
            "ci_low": self.ci_low.tolist(),
            "ci_high": self.ci_high.tolist(),
            "censored_times": self.censored_times.tolist(),
            "censored_survival": self.censored_survival.tolist(),
            "at_risk_table": [dict(row) for row in self.at_risk_table],
            "median_survival": self.median_survival,
            "findings": [f.to_dict() for f in self.findings],
        }


def _validate_ci_level(ci_level: Any) -> float:
    """Validate that ``ci_level`` is a finite real scalar strictly inside ``(0, 1)``."""
    if isinstance(ci_level, bool | np.bool_) or not isinstance(
        ci_level, int | float | np.integer | np.floating
    ):
        raise ContractViolationError(
            f"ci_level must be a finite real scalar in (0, 1), got {ci_level!r}."
        )
    level = float(ci_level.item() if isinstance(ci_level, np.generic) else ci_level)
    if not math.isfinite(level) or not (0.0 < level < 1.0):
        raise ContractViolationError(f"ci_level must lie strictly in (0, 1), got {ci_level!r}.")
    return level


def compute_kaplan_meier(
    event_times: Sequence[float] | NDArray[Any] | ArrayLike,
    event_observed: Sequence[int] | Sequence[bool] | NDArray[Any] | ArrayLike,
    *,
    time_unit: str = "months",
    ci_level: float = 0.95,
) -> KaplanMeierResult:
    r"""Compute a Kaplan-Meier survival step curve with Greenwood pointwise CIs.

    Uses standard **events-before-censoring** tie handling: subjects censored at
    time ``t`` remain in the risk set ``n_at_risk`` for events occurring at ``t``,
    and censoring ticks are placed at the post-event survival level ``S(t)``.

    Greenwood's variance estimate is:

    .. math::

        \mathrm{Var}(\hat{S}(t)) = \hat{S}(t)^2
        \sum_{t_k \le t} \frac{d_k}{n_k (n_k - d_k)}

    with normal (Wald) pointwise bounds clamped to ``[0, 1]``. When all subjects
    still at risk experience an event simultaneously (``d_k == n_k``, so
    ``S(t_k) = 0``), the zero-denominator term is skipped and confidence bounds
    collapse cleanly to ``[0.0, 0.0]`` without producing ``NaN`` or ``Inf``.

    Parameters
    ----------
    event_times : array_like
        1D finite non-negative follow-up / event times (in ``time_unit``).
    event_observed : array_like
        1D binary event indicators aligned with ``event_times`` (``1``/``True`` =
        observed event, ``0``/``False`` = right-censored).
    time_unit : str, optional
        Non-empty unit label for ``event_times`` (default ``"months"``).
    ci_level : float, optional
        Two-sided pointwise confidence level strictly in ``(0, 1)`` (default ``0.95``).

    Returns
    -------
    KaplanMeierResult
        Step curve arrays, Greenwood CIs, censoring tick coordinates, risk table,
        median survival time, and diagnostic findings.
    """
    times, events = _validate_time_event_arrays(event_times, event_observed)
    if type(time_unit) is not str or not time_unit.strip():
        raise ContractViolationError("time_unit must be a non-empty string.")
    level = _validate_ci_level(ci_level)

    unit = time_unit.strip()
    z_crit = float(NormalDist().inv_cdf(1.0 - (1.0 - level) / 2.0))

    n_samples = int(times.size)
    n_events = int(np.count_nonzero(events))
    n_censored = n_samples - n_events
    max_t = float(np.max(times))

    uniq_event_times = np.sort(np.unique(times[events]))
    uniq_cens_times = np.sort(np.unique(times[~events]))
    uniq_all_times = np.sort(np.unique(times))

    curve_t: list[float] = [0.0]
    curve_s: list[float] = [1.0]
    curve_lo: list[float] = [1.0]
    curve_hi: list[float] = [1.0]

    s_curr = 1.0
    # Track exact reduced rational survival strictly for S(t) <= 1/2 median detection.
    surv_num = 1
    surv_den = 1
    gw_sum = 0.0
    median_survival: float | None = None
    event_s_by_time: list[tuple[float, float]] = []

    for ut in uniq_event_times:
        t_val = float(ut)
        n_risk = int(np.count_nonzero(times >= ut))
        d_ev = int(np.count_nonzero((times == ut) & events))
        step_num = n_risk - d_ev
        step_den = n_risk
        g1 = math.gcd(surv_num, step_den)
        g2 = math.gcd(step_num, surv_den)
        surv_num = (surv_num // g1) * (step_num // g2)
        surv_den = (surv_den // g2) * (step_den // g1)
        s_curr *= 1.0 - (d_ev / float(n_risk))
        if s_curr <= 0.0 or surv_num == 0:
            s_curr = 0.0
            lo = 0.0
            hi = 0.0
        elif d_ev < n_risk:
            gw_sum += d_ev / float(n_risk * (n_risk - d_ev))
            se = s_curr * math.sqrt(gw_sum)
            lo = max(0.0, s_curr - z_crit * se)
            hi = min(1.0, s_curr + z_crit * se)
        else:  # pragma: no cover - defensive fallback if floating roundoff leaves tiny s_curr
            lo = 0.0
            hi = 0.0

        curve_t.append(t_val)
        curve_s.append(s_curr)
        curve_lo.append(lo)
        curve_hi.append(hi)
        event_s_by_time.append((t_val, s_curr))
        if median_survival is None and 2 * surv_num <= surv_den:
            median_survival = t_val

    if max_t > curve_t[-1]:
        curve_t.append(max_t)
        curve_s.append(curve_s[-1])
        curve_lo.append(curve_lo[-1])
        curve_hi.append(curve_hi[-1])

    ev_t_arr = np.array([p[0] for p in event_s_by_time], dtype=np.float64)
    ev_s_arr = np.array([p[1] for p in event_s_by_time], dtype=np.float64)
    cens_t_list: list[float] = []
    cens_s_list: list[float] = []
    for ct in uniq_cens_times:
        ct_val = float(ct)
        # side="right" gives survival after any events tied at ct_val
        pos = int(np.searchsorted(ev_t_arr, ct_val, side="right")) - 1
        s_at_c = float(ev_s_arr[pos]) if pos >= 0 else 1.0
        cens_t_list.append(ct_val)
        cens_s_list.append(s_at_c)

    at_risk_rows: list[Mapping[str, float | int]] = []
    if uniq_all_times[0] > 0.0:
        at_risk_rows.append(
            {
                "time": 0.0,
                "n_at_risk": n_samples,
                "n_events": 0,
                "n_censored": 0,
            }
        )
    for ut in uniq_all_times:
        t_val = float(ut)
        at_risk_rows.append(
            {
                "time": t_val,
                "n_at_risk": int(np.count_nonzero(times >= ut)),
                "n_events": int(np.count_nonzero((times == ut) & events)),
                "n_censored": int(np.count_nonzero((times == ut) & ~events)),
            }
        )

    findings: list[Finding] = []
    if n_events == 0:
        findings.append(
            Finding(
                code="km_all_censored",
                message=(
                    "All observations are right-censored; survival remains 1.0 throughout "
                    "follow-up and median survival is not reached."
                ),
                severity="warning",
            )
        )

    return KaplanMeierResult(
        n_samples=n_samples,
        n_events=n_events,
        n_censored=n_censored,
        time_unit=unit,
        ci_level=level,
        times=np.asarray(curve_t, dtype=np.float64),
        survival=np.asarray(curve_s, dtype=np.float64),
        ci_low=np.asarray(curve_lo, dtype=np.float64),
        ci_high=np.asarray(curve_hi, dtype=np.float64),
        censored_times=np.asarray(cens_t_list, dtype=np.float64),
        censored_survival=np.asarray(cens_s_list, dtype=np.float64),
        at_risk_table=tuple(at_risk_rows),
        median_survival=median_survival,
        findings=tuple(findings),
    )


def _validate_horizon_and_survival_probs(
    horizon: Any,
    probs: ArrayLike,
    n_samples: int,
) -> tuple[float, NDArray[np.float64]]:
    """Validate a positive finite non-bool horizon and finite ``[0, 1]`` survival probs."""
    if type(horizon) is bool or isinstance(horizon, np.bool_):
        raise ContractViolationError(f"Horizon must be finite and > 0, got {horizon!r}.")
    try:
        tau = float(horizon)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(f"Horizon must be finite and > 0, got {horizon!r}.") from exc
    if not math.isfinite(tau) or tau <= 0.0:
        raise ContractViolationError(f"Horizon must be finite and > 0, got {horizon!r}.")
    raw = np.asarray(probs)
    if np.issubdtype(raw.dtype, np.bool_):
        raise ContractViolationError(
            f"Survival probabilities at horizon {tau} must be numeric, not booleans."
        )
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(
            f"Survival probabilities at horizon {tau} must be numeric: {exc}"
        ) from exc
    if arr.ndim != 1 or arr.size != n_samples:
        raise InputError(f"Survival probabilities at horizon {tau} must have shape ({n_samples},).")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0) or np.any(arr > 1.0):
        raise InputError(f"Survival probabilities at horizon {tau} must lie in [0, 1].")
    return tau, arr


def _validate_survival_arrays(
    event_times: ArrayLike,
    event_observed: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    t_raw = np.asarray(event_times)
    e_raw = np.asarray(event_observed)
    if t_raw.ndim != 1 or e_raw.ndim != 1 or t_raw.size == 0 or t_raw.size != e_raw.size:
        raise InputError("event_times and event_observed must be non-empty 1D equal-length arrays.")
    if np.issubdtype(t_raw.dtype, np.bool_):
        raise ContractViolationError("event_times must be numeric, not booleans.")
    try:
        times = np.asarray(t_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(f"event_times must be numeric: {exc}") from exc
    if not np.all(np.isfinite(times)) or np.any(times < 0.0):
        raise InputError("event_times must be finite and non-negative.")

    if np.issubdtype(e_raw.dtype, np.bool_):
        events = e_raw.astype(np.bool_)
    else:
        try:
            e_float = np.asarray(e_raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ContractViolationError(
                f"event_observed must be binary numeric or bool: {exc}"
            ) from exc
        if not np.all(np.isfinite(e_float)) or not np.all((e_float == 0.0) | (e_float == 1.0)):
            raise InputError("event_observed must contain only binary values {0, 1}.")
        events = e_float == 1.0
    return times, events


def _km_survival_at_horizon(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
    horizon: float,
) -> float:
    """Evaluate right-continuous Kaplan-Meier survival estimate ``S(horizon)``."""
    ev_times = np.unique(times[events & (times <= horizon)])
    surv = 1.0
    for t_k in ev_times:
        n_risk = int(np.count_nonzero(times >= t_k))
        d_k = int(np.count_nonzero((times == t_k) & events))
        if n_risk > 0:
            surv *= 1.0 - (d_k / n_risk)
    return float(max(0.0, min(1.0, surv)))


def _cloglog_survival(probs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Map survival probability ``S in (0, 1)`` to ``log(-log(S))`` (higher = higher risk)."""
    eps = 1e-6
    clipped = np.clip(probs, eps, 1.0 - eps)
    return np.asarray(np.log(-np.log(clipped)), dtype=np.float64)


def _inv_cloglog_survival(eta: NDArray[np.float64]) -> NDArray[np.float64]:
    """Map linear predictor ``eta`` to survival probability ``exp(-exp(eta))``."""
    eta_clip = np.clip(eta, -20.0, 20.0)
    return np.asarray(np.exp(-np.exp(eta_clip)), dtype=np.float64)


def _clean_opt_float(val: float | None) -> float | None:
    if val is None:
        return None
    return float(val) if math.isfinite(val) else None


@dataclass(frozen=True, slots=True)
class IntegratedBrierResult:
    """Graf et al. (1999) IPCW Integrated Brier Score across evaluation horizons.

    Attributes
    ----------
    ibs : float | None
        Trapezoidal time-normalized integrated IPCW Brier score across valid horizons
        (lower is better; ``0.25`` corresponds to uninformative 50% predictions).
    horizons : tuple[float, ...]
        Sorted evaluation horizons ``tau`` (same time units as ``event_times``).
    brier_scores : tuple[float | None, ...]
        Per-horizon IPCW Brier scores aligned with ``horizons``.
    n_valid_horizons : int
        Count of horizons with finite IPCW Brier estimates.
    findings : tuple[Finding, ...]
        Diagnostic warnings (e.g., horizons beyond censoring support).
    """

    ibs: float | None
    horizons: tuple[float, ...]
    brier_scores: tuple[float | None, ...]
    n_valid_horizons: int
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize integrated Brier score summary to strict JSON."""
        return {
            "ibs": _clean_opt_float(self.ibs),
            "horizons": list(self.horizons),
            "brier_scores": [_clean_opt_float(b) for b in self.brier_scores],
            "n_valid_horizons": self.n_valid_horizons,
            "findings": [f.to_dict() for f in self.findings],
        }


def compute_integrated_brier_score(
    event_times: ArrayLike,
    event_observed: ArrayLike,
    survival_probs_by_horizon: Mapping[float, ArrayLike],
) -> IntegratedBrierResult:
    """Compute time-normalized trapezoidal IPCW Integrated Brier Score (IBS).

    Parameters
    ----------
    event_times : array_like
        1D non-negative follow-up times.
    event_observed : array_like
        1D binary event indicators (``1`` = event, ``0`` = right-censored).
    survival_probs_by_horizon : Mapping[float, array_like]
        Mapping of at least two positive finite horizons ``tau`` (same time unit as
        ``event_times``) to predicted survival probabilities ``P(T > tau)`` in ``[0, 1]``.

    Returns
    -------
    IntegratedBrierResult
        Integrated Brier score, per-horizon scores, and support warnings.
    """
    times, events = _validate_survival_arrays(event_times, event_observed)
    if len(survival_probs_by_horizon) < 2:
        raise InputError("compute_integrated_brier_score requires at least 2 horizons.")

    sorted_items: list[tuple[float, NDArray[np.float64]]] = []
    for raw_tau, probs in survival_probs_by_horizon.items():
        tau, arr = _validate_horizon_and_survival_probs(raw_tau, probs, int(times.size))
        sorted_items.append((tau, arr))
    sorted_items.sort(key=lambda item: item[0])

    cens_times, g_vals = _kaplan_meier_censoring_jumps(times, events)
    horizons: list[float] = []
    scores: list[float | None] = []
    valid_t: list[float] = []
    valid_b: list[float] = []
    dropped: list[float] = []

    for tau, arr in sorted_items:
        b = _compute_ipcw_brier_at_horizon(times, events, arr, tau, cens_times, g_vals)
        horizons.append(tau)
        scores.append(b)
        if b is not None and math.isfinite(b):
            valid_t.append(tau)
            valid_b.append(b)
        else:
            dropped.append(tau)

    findings: list[Finding] = []
    if dropped:
        findings.append(
            Finding(
                code="ipcw_horizon_beyond_support",
                severity="warning",
                message=(
                    f"IPCW Brier undefined beyond censoring support for horizon(s) {dropped}."
                ),
            )
        )

    ibs: float | None = None
    if len(valid_t) >= 2 and (valid_t[-1] - valid_t[0]) > 0.0:
        t_arr = np.asarray(valid_t, dtype=np.float64)
        b_arr = np.asarray(valid_b, dtype=np.float64)
        area = float(np.sum(0.5 * (b_arr[:-1] + b_arr[1:]) * (t_arr[1:] - t_arr[:-1])))
        ibs = area / float(t_arr[-1] - t_arr[0])
    else:
        findings.append(
            Finding(
                code="ibs_insufficient_horizons",
                severity="warning",
                message="Fewer than 2 valid horizons remained; IBS could not be integrated.",
            )
        )

    return IntegratedBrierResult(
        ibs=ibs,
        horizons=tuple(horizons),
        brier_scores=tuple(scores),
        n_valid_horizons=len(valid_t),
        findings=tuple(findings),
    )


@dataclass(frozen=True, slots=True)
class SurvivalCalibrationBin:
    """One bin of a horizon-specific survival calibration reliability curve."""

    bin_index: int
    n_samples: int
    mean_predicted_risk: float
    observed_event_rate: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration bin to JSON."""
        return {
            "bin_index": self.bin_index,
            "n_samples": self.n_samples,
            "mean_predicted_risk": self.mean_predicted_risk,
            "observed_event_rate": self.observed_event_rate,
        }


@dataclass(frozen=True, slots=True)
class SurvivalHorizonCalibration:
    """Horizon-specific survival calibration summary (KM observed vs predicted event risk)."""

    horizon: float
    n_samples: int
    expected_event_rate: float
    observed_event_rate: float
    oe_ratio: float | None
    ipcw_brier: float | None
    bins: tuple[SurvivalCalibrationBin, ...]
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize horizon calibration summary to strict JSON."""
        return {
            "horizon": self.horizon,
            "n_samples": self.n_samples,
            "expected_event_rate": self.expected_event_rate,
            "observed_event_rate": self.observed_event_rate,
            "oe_ratio": _clean_opt_float(self.oe_ratio),
            "ipcw_brier": _clean_opt_float(self.ipcw_brier),
            "bins": [b.to_dict() for b in self.bins],
            "findings": [f.to_dict() for f in self.findings],
        }


def evaluate_survival_calibration(
    event_times: ArrayLike,
    event_observed: ArrayLike,
    survival_probs: ArrayLike,
    horizon: float,
    *,
    n_bins: int = 5,
) -> SurvivalHorizonCalibration:
    """Evaluate horizon-specific survival calibration comparing ``1 - S(tau)`` to KM risk.

    Parameters
    ----------
    event_times : array_like
        1D non-negative follow-up times.
    event_observed : array_like
        1D binary event indicators (``1`` = event, ``0`` = censored).
    survival_probs : array_like
        1D predicted survival probabilities ``P(T > horizon)`` in ``[0, 1]``.
    horizon : float
        Positive finite evaluation time horizon ``tau``.
    n_bins : int, optional
        Number of quantile risk bins for the reliability curve (defaults to ``5``).
    """
    times, events = _validate_survival_arrays(event_times, event_observed)
    if type(n_bins) is bool or n_bins < 1:
        raise ContractViolationError("n_bins must be an integer >= 1.")
    tau, s_probs = _validate_horizon_and_survival_probs(horizon, survival_probs, int(times.size))

    pred_risk = 1.0 - s_probs
    expected = float(np.mean(pred_risk))
    observed = 1.0 - _km_survival_at_horizon(times, events, tau)
    oe_ratio = (observed / expected) if expected > 1e-12 else None

    cens_times, g_vals = _kaplan_meier_censoring_jumps(times, events)
    ipcw_brier = _compute_ipcw_brier_at_horizon(times, events, s_probs, tau, cens_times, g_vals)

    order = np.argsort(pred_risk, kind="mergesort")
    chunks = np.array_split(order, min(n_bins, int(times.size)))
    bins: list[SurvivalCalibrationBin] = []
    for idx, ch in enumerate(chunks):
        if ch.size == 0:
            continue
        obs_bin = 1.0 - _km_survival_at_horizon(times[ch], events[ch], tau)
        bins.append(
            SurvivalCalibrationBin(
                bin_index=idx,
                n_samples=int(ch.size),
                mean_predicted_risk=float(np.mean(pred_risk[ch])),
                observed_event_rate=obs_bin,
            )
        )

    findings: list[Finding] = []
    if oe_ratio is not None and abs(oe_ratio - 1.0) >= 0.15:
        findings.append(
            Finding(
                code="survival_calibration_mean_drift",
                severity="warning",
                message=(
                    f"Horizon {tau:g} observed/expected event ratio is {oe_ratio:.3f} "
                    f"(observed={observed:.3f}, expected={expected:.3f})."
                ),
            )
        )

    return SurvivalHorizonCalibration(
        horizon=tau,
        n_samples=int(times.size),
        expected_event_rate=expected,
        observed_event_rate=observed,
        oe_ratio=oe_ratio,
        ipcw_brier=ipcw_brier,
        bins=tuple(bins),
        findings=tuple(findings),
    )


@dataclass(frozen=True, slots=True)
class SurvivalRecalibrator:
    """Frozen proportional-hazards cloglog survival recalibrator fit strictly out-of-sample.

    Applies ``S_cal(tau | S_raw) = exp(-exp(intercept + slope * log(-log(S_raw))))``.
    """

    method: Literal["baseline_hazard", "slope_intercept"]
    horizon: float
    intercept: float
    slope: float
    converged: bool
    n_fit_samples: int

    def transform(self, survival_probs: ArrayLike) -> NDArray[np.float64]:
        """Apply frozen survival recalibration parameters to out-of-sample predictions."""
        arr = np.asarray(survival_probs, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise InputError("survival_probs must be a non-empty 1D array.")
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0) or np.any(arr > 1.0):
            raise InputError("survival_probs must be finite and within [0, 1].")
        eta = self.intercept + self.slope * _cloglog_survival(arr)
        return _inv_cloglog_survival(eta)

    def to_dict(self) -> dict[str, Any]:
        """Serialize recalibrator parameters to strict JSON."""
        return {
            "method": self.method,
            "horizon": self.horizon,
            "intercept": self.intercept,
            "slope": self.slope,
            "converged": self.converged,
            "n_fit_samples": self.n_fit_samples,
        }


def _ipcw_binary_targets(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
    tau: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Return IPCW weights, binary event indicators ``I(T <= tau)``, and included mask."""
    cens_times, g_vals = _kaplan_meier_censoring_jumps(times, events)
    n = times.size
    weights = np.zeros(n, dtype=np.float64)
    y_ev = np.zeros(n, dtype=np.float64)
    included = np.zeros(n, dtype=np.bool_)
    g_tau = _eval_censoring_survival(cens_times, g_vals, tau, strict_before=False)
    for i in range(n):
        t_i = float(times[i])
        if t_i <= tau and bool(events[i]):
            g_ti = _eval_censoring_survival(cens_times, g_vals, t_i, strict_before=True)
            if g_ti > 1e-12:
                weights[i] = 1.0 / g_ti
                y_ev[i] = 1.0
                included[i] = True
        elif t_i > tau and g_tau > 1e-12:
            weights[i] = 1.0 / g_tau
            y_ev[i] = 0.0
            included[i] = True
    return weights, y_ev, included


def fit_survival_recalibrator(
    event_times: ArrayLike,
    event_observed: ArrayLike,
    survival_probs: ArrayLike,
    horizon: float,
    *,
    method: Literal["baseline_hazard", "slope_intercept"] = "baseline_hazard",
    l2_reg: float = 1e-4,
    max_iter: int = 100,
) -> SurvivalRecalibrator:
    """Fit a leak-free IPCW cloglog survival recalibrator on a calibration split.

    Parameters
    ----------
    event_times : array_like
        1D non-negative follow-up times from the calibration split.
    event_observed : array_like
        1D binary event indicators aligned with ``event_times``.
    survival_probs : array_like
        1D raw predicted survival probabilities ``P(T > horizon)`` in ``[0, 1]``.
    horizon : float
        Positive finite evaluation horizon ``tau``.
    method : {"baseline_hazard", "slope_intercept"}, optional
        ``"baseline_hazard"`` shifts only the baseline cumulative hazard (fixes
        ``slope=1.0``). ``"slope_intercept"`` fits both calibration intercept and slope.
    l2_reg : float, optional
        Mild L2 regularization on slope deviation ``(slope - 1)^2`` and intercept.
    max_iter : int, optional
        Maximum Newton/damped gradient iterations.
    """
    if method not in ("baseline_hazard", "slope_intercept"):
        raise ContractViolationError(f"Unsupported survival recalibration method: {method!r}.")
    times, events = _validate_survival_arrays(event_times, event_observed)
    tau, s_probs = _validate_horizon_and_survival_probs(horizon, survival_probs, int(times.size))

    weights, y_ev, inc = _ipcw_binary_targets(times, events, tau)
    if int(np.count_nonzero(inc)) < 4 or np.unique(y_ev[inc]).size < 2:
        raise InputError(
            "Calibration split requires >= 4 IPCW-supported samples with both events and "
            "event-free survivors at the specified horizon."
        )

    w = weights[inc]
    w = w / float(np.sum(w))
    y = y_ev[inc]
    x = _cloglog_survival(s_probs[inc])

    def _loss_grad_hess(
        alpha: float, beta: float
    ) -> tuple[float, float, float, float, float, float]:
        eta = np.clip(alpha + beta * x, -12.0, 12.0)
        ex = np.exp(eta)
        s = np.clip(np.exp(-ex), 1e-12, 1.0 - 1e-12)
        p = 1.0 - s
        nll = -float(np.sum(w * (y * np.log(p) + (1.0 - y) * np.log(s))))
        reg = 0.5 * l2_reg * (alpha * alpha + (beta - 1.0) ** 2)
        # First & second derivatives of negative log-likelihood w.r.t. eta
        d_eta = np.where(y > 0.5, -(ex * s) / p, ex)
        d2_raw = np.where(y > 0.5, (ex * s * (ex - p)) / (p * p), ex)
        d2_eta = np.maximum(d2_raw, 1e-8)
        g_a = float(np.sum(w * d_eta)) + l2_reg * alpha
        g_b = float(np.sum(w * d_eta * x)) + l2_reg * (beta - 1.0)
        h_aa = float(np.sum(w * d2_eta)) + l2_reg
        h_ab = float(np.sum(w * d2_eta * x))
        h_bb = float(np.sum(w * d2_eta * x * x)) + l2_reg
        return nll + reg, g_a, g_b, h_aa, h_ab, h_bb

    alpha = 0.0
    beta = 1.0
    converged = False
    for _ in range(max_iter):
        cur_loss, g_a, g_b, h_aa, h_ab, h_bb = _loss_grad_hess(alpha, beta)
        if method == "baseline_hazard":
            g_b = 0.0
            grad_norm = abs(g_a)
            da = -g_a / max(h_aa, 1e-6)
            db = 0.0
        else:
            grad_norm = math.hypot(g_a, g_b)
            # Damped 2x2 Newton-Raphson step with positive-definite ridge fallback
            damp = 1e-6
            det = (h_aa + damp) * (h_bb + damp) - h_ab * h_ab
            if det <= 1e-12:
                da, db = -g_a, -g_b
            else:
                da = -((h_bb + damp) * g_a - h_ab * g_b) / det
                db = -(-h_ab * g_a + (h_aa + damp) * g_b) / det
        if grad_norm < 1e-7:
            converged = True
            break
        # Clip overly aggressive Newton steps while preserving direction
        step_norm = math.hypot(da, db)
        if step_norm > 4.0:
            da *= 4.0 / step_norm
            db *= 4.0 / step_norm
        step = 1.0
        accepted = False
        while step >= 1e-6:
            cand_a = max(-8.0, min(8.0, alpha + step * da))
            cand_b = 1.0 if method == "baseline_hazard" else max(0.05, min(6.0, beta + step * db))
            cand_loss, _, _, _, _, _ = _loss_grad_hess(cand_a, cand_b)
            if cand_loss <= cur_loss + 1e-12:
                if abs(cand_a - alpha) < 1e-8 and abs(cand_b - beta) < 1e-8:
                    alpha, beta = cand_a, cand_b
                    converged = True
                else:
                    alpha, beta = cand_a, cand_b
                accepted = True
                break
            step *= 0.5
        if converged or not accepted:
            break

    return SurvivalRecalibrator(
        method=method,
        horizon=tau,
        intercept=float(alpha),
        slope=float(beta),
        converged=converged,
        n_fit_samples=int(times.size),
    )


@dataclass(frozen=True, slots=True)
class SiteSurvivalSummary:
    """Per-site survival discrimination, calibration, and patient-clustered bootstrap CIs."""

    site_id: str
    n_samples: int
    n_patients: int
    n_events: int
    censoring_fraction: float
    c_index: float | None
    c_index_ci_low: float | None
    c_index_ci_high: float | None
    ipcw_brier_by_horizon: dict[str, float | None]
    ibs: float | None
    oe_ratio_by_horizon: dict[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-site survival metrics to strict JSON."""
        return {
            "site_id": self.site_id,
            "n_samples": self.n_samples,
            "n_patients": self.n_patients,
            "n_events": self.n_events,
            "censoring_fraction": self.censoring_fraction,
            "c_index": _clean_opt_float(self.c_index),
            "c_index_ci_low": _clean_opt_float(self.c_index_ci_low),
            "c_index_ci_high": _clean_opt_float(self.c_index_ci_high),
            "ipcw_brier_by_horizon": dict(sorted(self.ipcw_brier_by_horizon.items())),
            "ibs": _clean_opt_float(self.ibs),
            "oe_ratio_by_horizon": dict(sorted(self.oe_ratio_by_horizon.items())),
        }


@dataclass(frozen=True, slots=True)
class SiteSurvivalReport:
    """Multi-site survival generalization report with pooled and per-site summaries."""

    n_samples: int
    n_sites: int
    ci_level: float
    n_bootstrap: int
    pooled_c_index: float | None
    pooled_ibs: float | None
    by_site: tuple[SiteSurvivalSummary, ...]
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize multi-site survival report to strict JSON."""
        return {
            "n_samples": self.n_samples,
            "n_sites": self.n_sites,
            "ci_level": self.ci_level,
            "n_bootstrap": self.n_bootstrap,
            "pooled_c_index": _clean_opt_float(self.pooled_c_index),
            "pooled_ibs": _clean_opt_float(self.pooled_ibs),
            "by_site": [s.to_dict() for s in self.by_site],
            "findings": [f.to_dict() for f in self.findings],
        }


def _bootstrap_c_index_ci(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
    risks: NDArray[np.float64],
    patient_ids: Sequence[str],
    *,
    n_bootstrap: int,
    ci_level: float,
    seed: int,
) -> tuple[float | None, float | None]:
    if n_bootstrap <= 0:
        return None, None
    by_pat: dict[str, list[int]] = defaultdict(list)
    for i, pid in enumerate(patient_ids):
        by_pat[pid].append(i)
    clusters = [np.array(by_pat[pid], dtype=np.int64) for pid in sorted(by_pat)]
    if len(clusters) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    n_cl = len(clusters)
    vals: list[float] = []
    for _ in range(n_bootstrap):
        picked = rng.integers(0, n_cl, size=n_cl)
        sel = np.concatenate([clusters[int(idx)] for idx in picked])
        _, c_val = _compute_harrell_c_index(times[sel], events[sel], risks[sel])
        if c_val is not None and math.isfinite(c_val):
            vals.append(c_val)
    if len(vals) < max(2, n_bootstrap // 4):
        return None, None
    alpha = 1.0 - ci_level
    arr = np.asarray(vals, dtype=np.float64)
    return (
        float(np.percentile(arr, 100.0 * (alpha / 2.0))),
        float(np.percentile(arr, 100.0 * (1.0 - alpha / 2.0))),
    )


def evaluate_site_survival(
    event_times: ArrayLike,
    event_observed: ArrayLike,
    risk_scores: ArrayLike,
    site_ids: Sequence[str],
    *,
    patient_ids: Sequence[str] | None = None,
    survival_probs_by_horizon: Mapping[float, ArrayLike] | None = None,
    n_bootstrap: int = 200,
    ci_level: float = 0.95,
    seed: int = 0,
    drift_oe_tolerance: float = 0.15,
) -> SiteSurvivalReport:
    """Evaluate per-site survival discrimination, IPCW Brier, IBS, and O/E calibration.

    Parameters
    ----------
    event_times : array_like
        1D non-negative follow-up times.
    event_observed : array_like
        1D binary event indicators.
    risk_scores : array_like
        1D risk scores (higher = higher hazard / shorter expected survival).
    site_ids : Sequence[str]
        Site identifier per sample.
    patient_ids : Sequence[str] | None, optional
        Pseudonymous patient IDs for patient-clustered bootstrap CIs. Defaults to
        treating each observation as its own cluster.
    survival_probs_by_horizon : Mapping[float, array_like] | None, optional
        Optional survival probabilities ``P(T > tau)`` per horizon ``tau``.
    n_bootstrap : int, optional
        Bootstrap resamples per site for C-index CIs (defaults to ``200``).
    ci_level : float, optional
        Confidence level in ``(0, 1)`` (defaults to ``0.95``).
    seed : int, optional
        Deterministic PRNG seed.
    drift_oe_tolerance : float, optional
        Threshold ``|O/E - 1|`` above which a site drift warning is emitted.
    """
    times, events = _validate_survival_arrays(event_times, event_observed)
    risks = np.asarray(risk_scores, dtype=np.float64)
    n = int(times.size)
    if risks.ndim != 1 or risks.size != n or not np.all(np.isfinite(risks)):
        raise InputError(f"risk_scores must be finite 1D array of length {n}.")
    if len(site_ids) != n:
        raise InputError(f"site_ids length ({len(site_ids)}) must match n={n}.")
    pids = (
        [str(p) for p in patient_ids] if patient_ids is not None else [f"S_{i}" for i in range(n)]
    )
    if len(pids) != n:
        raise InputError(f"patient_ids length ({len(pids)}) must match n={n}.")
    if type(n_bootstrap) is bool or n_bootstrap < 0:
        raise ContractViolationError("n_bootstrap must be a non-negative integer.")
    if not (0.0 < ci_level < 1.0):
        raise ContractViolationError("ci_level must lie in (0, 1).")

    surv_map: dict[float, NDArray[np.float64]] = {}
    if survival_probs_by_horizon is not None:
        for raw_tau, raw_p in survival_probs_by_horizon.items():
            tau, arr = _validate_horizon_and_survival_probs(raw_tau, raw_p, n)
            surv_map[tau] = arr

    s_norm = [str(s) for s in site_ids]
    unique_sites = sorted(set(s_norm))
    if not unique_sites:
        raise InputError("site_ids must be non-empty.")

    _, pooled_c = _compute_harrell_c_index(times, events, risks)
    pooled_ibs: float | None = None
    if len(surv_map) >= 2:
        pooled_ibs = compute_integrated_brier_score(times, events, surv_map).ibs

    by_site: list[SiteSurvivalSummary] = []
    findings: list[Finding] = []
    for s_idx, site in enumerate(unique_sites):
        mask = np.array([sv == site for sv in s_norm], dtype=np.bool_)
        t_s, e_s, r_s = times[mask], events[mask], risks[mask]
        p_s = [pids[i] for i in range(n) if mask[i]]
        n_s = int(t_s.size)
        n_ev_s = int(np.count_nonzero(e_s))
        _, c_s = _compute_harrell_c_index(t_s, e_s, r_s)
        lo_s, hi_s = _bootstrap_c_index_ci(
            t_s,
            e_s,
            r_s,
            p_s,
            n_bootstrap=n_bootstrap,
            ci_level=ci_level,
            seed=seed + s_idx * 997,
        )

        brier_s: dict[str, float | None] = {}
        oe_s: dict[str, float | None] = {}
        ibs_s: float | None = None
        if surv_map:
            sub_surv = {tau: arr[mask] for tau, arr in surv_map.items()}
            cens_t, g_v = _kaplan_meier_censoring_jumps(t_s, e_s)
            for tau in sorted(sub_surv):
                bs = _compute_ipcw_brier_at_horizon(t_s, e_s, sub_surv[tau], tau, cens_t, g_v)
                brier_s[f"{tau:g}"] = _clean_opt_float(bs)
                exp_r = float(np.mean(1.0 - sub_surv[tau]))
                obs_r = 1.0 - _km_survival_at_horizon(t_s, e_s, tau)
                oe_val = (obs_r / exp_r) if exp_r > 1e-12 else None
                oe_s[f"{tau:g}"] = _clean_opt_float(oe_val)
                if oe_val is not None and abs(oe_val - 1.0) >= drift_oe_tolerance:
                    findings.append(
                        Finding(
                            code="site_survival_calibration_drift",
                            severity="warning",
                            message=(
                                f"Site '{site}' horizon {tau:g} O/E ratio={oe_val:.3f} "
                                f"deviates from 1.0 by >= {drift_oe_tolerance:.2f}."
                            ),
                        )
                    )
            if len(sub_surv) >= 2:
                ibs_s = compute_integrated_brier_score(t_s, e_s, sub_surv).ibs

        by_site.append(
            SiteSurvivalSummary(
                site_id=site,
                n_samples=n_s,
                n_patients=len(set(p_s)),
                n_events=n_ev_s,
                censoring_fraction=float((n_s - n_ev_s) / n_s),
                c_index=c_s,
                c_index_ci_low=lo_s,
                c_index_ci_high=hi_s,
                ipcw_brier_by_horizon=brier_s,
                ibs=ibs_s,
                oe_ratio_by_horizon=oe_s,
            )
        )

    valid_c = [s.c_index for s in by_site if s.c_index is not None and math.isfinite(s.c_index)]
    if pooled_c is not None and valid_c:
        mean_site_c = float(np.mean(valid_c))
        if abs(pooled_c - mean_site_c) >= 0.05:
            findings.append(
                Finding(
                    code="pooled_site_c_index_gap",
                    severity="warning",
                    message=(
                        f"Pooled C-index ({pooled_c:.3f}) differs from mean within-site C-index "
                        f"({mean_site_c:.3f}); inspect cross-site baseline risk shifts."
                    ),
                )
            )

    return SiteSurvivalReport(
        n_samples=n,
        n_sites=len(unique_sites),
        ci_level=ci_level,
        n_bootstrap=n_bootstrap,
        pooled_c_index=pooled_c,
        pooled_ibs=pooled_ibs,
        by_site=tuple(by_site),
        findings=tuple(findings),
    )
