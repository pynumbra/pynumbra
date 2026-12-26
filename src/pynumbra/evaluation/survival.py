# SPDX-License-Identifier: Apache-2.0
"""Time-to-event survival evaluation: Kaplan-Meier, Harrell C, IPCW Brier & competing risks."""

from __future__ import annotations

import math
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
    "KaplanMeierResult",
    "SurvivalCalibrationBin",
    "SurvivalCalibrationResult",
    "SurvivalMetrics",
    "SurvivalRecalibrationMethod",
    "SurvivalRecalibrator",
    "apply_survival_recalibrator",
    "compute_kaplan_meier",
    "evaluate_competing_risks",
    "evaluate_horizon_survival_calibration",
    "evaluate_survival",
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


def compute_harrell_c_index(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
    risks: NDArray[np.float64],
) -> tuple[int, float | None]:
    times_arr = np.asarray(times, dtype=np.float64)
    events_arr = np.asarray(events, dtype=np.bool_)
    risks_arr = np.asarray(risks, dtype=np.float64)
    event_indices = np.flatnonzero(events_arr)
    if event_indices.size == 0:
        return 0, None
    censored = ~events_arr
    comparable = 0
    concordant = 0.0
    chunk_size = 256
    for start in range(0, int(event_indices.size), chunk_size):
        idx = event_indices[start : start + chunk_size]
        case_times = times_arr[idx][:, None]
        case_risks = risks_arr[idx][:, None]
        comparable_mask = (times_arr[None, :] > case_times) | (
            (times_arr[None, :] == case_times) & censored[None, :]
        )
        comparable += int(np.count_nonzero(comparable_mask))
        concordant += float(
            np.count_nonzero((case_risks > risks_arr[None, :]) & comparable_mask)
        ) + 0.5 * float(np.count_nonzero((case_risks == risks_arr[None, :]) & comparable_mask))

    if comparable == 0:
        return 0, None
    return comparable, float(concordant / comparable)


def compute_kaplan_meier_censoring_jumps(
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


def compute_ipcw_brier_at_horizon(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
    surv_probs: NDArray[np.float64],
    tau: float,
    cens_times: NDArray[np.float64],
    g_vals: NDArray[np.float64],
) -> float | None:
    known = ((times <= tau) & events) | (times > tau)
    if not bool(np.any(known)):
        return None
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

    comparable, c_index = compute_harrell_c_index(times, events, risks)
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
        cens_times, g_vals = compute_kaplan_meier_censoring_jumps(times, events)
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
            score = compute_ipcw_brier_at_horizon(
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
                        "IPCW Brier is undefined at horizon(s) "
                        f"{sorted(beyond_support)} because censoring survival reached zero "
                        "or no known horizon outcome was observed; IPCW Brier set to None."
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
        _, c_idx = compute_harrell_c_index(times, events == target_event, risks)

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


def validate_survival_time_events(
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
    times, events = validate_survival_time_events(event_times, event_observed)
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


SurvivalRecalibrationMethod = Literal["intercept", "slope_intercept"]
_HIGH_CENSORING_FRACTION = 0.25
_CALIBRATION_OE_LOW = 0.80
_CALIBRATION_OE_HIGH = 1.25
_CALIBRATION_SLOPE_LOW = 0.70
_CALIBRATION_SLOPE_HIGH = 1.30


def _clean_json_float(value: float | None) -> float | None:
    """Convert non-finite floats to ``None`` for strict JSON serialization."""
    if value is None:
        return None
    return float(value) if math.isfinite(value) else None


def validate_survival_horizon_time(horizon_time: Any) -> float:
    """Validate a strictly positive finite scalar evaluation horizon."""
    raw: Any = horizon_time
    if isinstance(raw, bool | np.bool_) or not isinstance(
        raw, int | float | np.integer | np.floating
    ):
        raise ContractViolationError(
            f"horizon_time must be a positive finite float, got {horizon_time!r}."
        )
    value = float(raw.item() if isinstance(raw, np.generic) else raw)
    if not math.isfinite(value) or value <= 0.0:
        raise ContractViolationError(
            f"horizon_time must be a positive finite float, got {horizon_time!r}."
        )
    return value


def _validate_clip_eps(clip_eps: Any) -> float:
    """Validate a symmetrical probability clipping bound strictly in ``(0, 0.5)``."""
    raw: Any = clip_eps
    if isinstance(raw, bool | np.bool_) or not isinstance(
        raw, int | float | np.integer | np.floating
    ):
        raise InputError(f"clip_eps must be a finite scalar in (0.0, 0.5), got {clip_eps!r}.")
    value = float(raw.item() if isinstance(raw, np.generic) else raw)
    if not math.isfinite(value) or not (0.0 < value < 0.5):
        raise InputError(f"clip_eps must be a finite scalar in (0.0, 0.5), got {clip_eps!r}.")
    return value


def validate_survival_scores(
    values: Any,
    *,
    name: str,
    expected_size: int | None = None,
) -> NDArray[np.float64]:
    """Validate a non-empty 1D finite numeric score array."""
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.size == 0:
        raise InputError(f"{name} must be a non-empty 1D array, got shape {raw.shape}.")
    if expected_size is not None and raw.size != expected_size:
        raise InputError(f"{name} must have length {expected_size}, got {raw.size}.")
    if np.issubdtype(raw.dtype, np.bool_):
        raise ContractViolationError(f"{name} must be numeric, not booleans.")
    if raw.dtype.kind in {"U", "S"}:
        raise ContractViolationError(f"{name} must be numeric, not strings.")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(f"{name} must be numeric: {exc}") from exc
    if not np.all(np.isfinite(arr)):
        raise InputError(f"{name} must contain only finite numbers.")
    return arr


def validate_survival_probabilities(
    predicted_survival: Any,
    *,
    expected_size: int,
) -> NDArray[np.float64]:
    """Validate a 1D finite predicted survival probability array in ``[0, 1]``."""
    raw = np.asarray(predicted_survival)
    if raw.ndim != 1 or raw.size != expected_size:
        raise InputError(
            f"predicted_survival must be a 1D array of length {expected_size}, "
            f"got shape {raw.shape}."
        )
    if np.issubdtype(raw.dtype, np.bool_):
        raise ContractViolationError("predicted_survival must be numeric, not booleans.")
    if raw.dtype.kind in {"U", "S"}:
        raise ContractViolationError("predicted_survival must be numeric, not strings.")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(
            f"predicted_survival must be numeric probabilities: {exc}"
        ) from exc
    if not np.all(np.isfinite(arr)) or bool(np.any(arr < 0.0)) or bool(np.any(arr > 1.0)):
        raise InputError("predicted_survival must contain finite probabilities in [0, 1].")
    return arr


def _cloglog_event_prob_from_lp(lp: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute ``1 - exp(-exp(lp))`` stably for cloglog linear predictors."""
    hazard = np.exp(np.clip(lp, -500.0, 500.0))
    return np.asarray(-np.expm1(-hazard), dtype=np.float64)


def _cloglog_eta_from_survival(
    survival_probs: NDArray[np.float64],
    clip_eps: float,
) -> NDArray[np.float64]:
    """Transform survival probabilities to ``eta = log(-log(S))`` with clipping."""
    clipped = np.clip(survival_probs, clip_eps, 1.0 - clip_eps)
    return np.asarray(np.log(-np.log(clipped)), dtype=np.float64)


def compute_kaplan_meier_survival_at_horizon(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
    horizon_time: float,
) -> float:
    """Evaluate the events-before-censoring Kaplan-Meier survival at a horizon."""
    unique_event_times = np.sort(np.unique(times[events]))
    survival = 1.0
    for raw_time in unique_event_times:
        event_time = float(raw_time)
        if event_time > horizon_time:
            break
        n_at_risk = int(np.count_nonzero(times >= event_time))
        d_events = int(np.count_nonzero((times == event_time) & events))
        survival *= 1.0 - (d_events / float(n_at_risk))
    return float(min(1.0, max(0.0, survival)))


def compute_survival_oe_ratio(observed: float, expected: float) -> float | None:
    """Return ``observed / expected`` when the expected risk is positive and finite."""
    if not (math.isfinite(observed) and math.isfinite(expected)) or expected <= 1e-12:
        return None
    ratio = observed / expected
    return float(ratio) if math.isfinite(ratio) else None


def _solve_cloglog_intercept(
    eta: NDArray[np.float64],
    target_probability: float,
) -> float | None:
    """Solve for ``alpha`` so mean ``1 - exp(-exp(alpha + eta))`` equals target."""
    if (
        eta.size == 0
        or not math.isfinite(target_probability)
        or target_probability <= 0.0
        or target_probability >= 1.0
    ):
        return None
    eta_min = float(np.min(eta))
    eta_max = float(np.max(eta))
    lo = -eta_max - 60.0
    hi = -eta_min + 60.0
    alpha = 0.5 * (lo + hi)
    for _ in range(120):
        lp = alpha + eta
        event_prob = _cloglog_event_prob_from_lp(lp)
        diff = float(np.mean(event_prob)) - target_probability
        if abs(diff) <= 1e-12:
            return float(alpha)
        if diff < 0.0:
            lo = alpha
        else:
            hi = alpha
        hazard = np.exp(np.clip(lp, -500.0, 500.0))
        derivative = float(np.mean(hazard * np.exp(-hazard)))
        if derivative > 1e-12:
            candidate = alpha - diff / derivative
            alpha = candidate if lo < candidate < hi else 0.5 * (lo + hi)
        else:
            alpha = 0.5 * (lo + hi)
        if hi - lo < 1e-13:
            break
    final_diff = abs(float(np.mean(_cloglog_event_prob_from_lp(alpha + eta))) - target_probability)
    return float(alpha) if final_diff <= 1e-8 else None


def _cloglog_terms(
    lp: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Return hazard, event probability, first and negative second link derivatives."""
    hazard = np.exp(np.clip(lp, -500.0, 500.0))
    survival = np.exp(-hazard)
    event_prob = np.asarray(-np.expm1(-hazard), dtype=np.float64)
    safe_prob = np.where(event_prob > 1e-300, event_prob, 1.0)
    first_event = np.asarray(np.where(event_prob > 1e-300, hazard * survival / safe_prob, 1.0))
    mask = (event_prob > 1e-12) & (event_prob < 1.0 - 1e-15)
    safe_mask_prob = np.where(mask, event_prob, 1.0)
    info_event = np.asarray(
        np.where(
            mask,
            hazard
            * survival
            * np.maximum(hazard - event_prob, 0.0)
            / (safe_mask_prob * safe_mask_prob),
            0.0,
        ),
        dtype=np.float64,
    )
    return hazard, event_prob, first_event, info_event


def _cloglog_value_and_score(
    theta: NDArray[np.float64],
    eta: NDArray[np.float64],
    y: NDArray[np.float64],
    weights: NDArray[np.float64],
    l2_penalty: float,
) -> tuple[float, float, float, float, float, float]:
    """Return weighted cloglog log-likelihood, gradient, and positive information matrix."""
    alpha = float(theta[0])
    beta = float(theta[1])
    lp = alpha + beta * eta
    hazard, event_prob, first_event, info_event = _cloglog_terms(lp)
    log_event = np.log(event_prob)
    value = float(
        np.sum(weights * (y * log_event - (1.0 - y) * hazard)) - 0.5 * l2_penalty * beta * beta
    )
    first_score = np.where(y > 0.5, first_event, -hazard)
    grad_alpha = float(np.sum(weights * first_score))
    grad_beta = float(np.sum(weights * eta * first_score)) - l2_penalty * beta
    info = np.where(y > 0.5, info_event, hazard)
    info_aa = float(np.sum(weights * info))
    info_ab = float(np.sum(weights * eta * info))
    info_bb = float(np.sum(weights * eta * eta * info)) + l2_penalty
    return value, grad_alpha, grad_beta, info_aa, info_ab, info_bb


def _fit_cloglog_slope_once(
    eta: NDArray[np.float64],
    y: NDArray[np.float64],
    weights: NDArray[np.float64],
    *,
    l2_penalty: float,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> tuple[float, float, bool] | None:
    """Fit a cloglog intercept and slope with damped Newton-Raphson."""
    if eta.size < 2 or float(np.std(eta)) <= 1e-12 or np.unique(y).size < 2:
        return None
    mean_y = float(np.average(y, weights=weights))
    mean_eta = float(np.average(eta, weights=weights))
    if not (0.0 < mean_y < 1.0):
        return None
    beta = 1.0
    alpha = float(math.log(-math.log(1.0 - mean_y)) - beta * mean_eta)
    theta = np.array([alpha, beta], dtype=np.float64)
    converged = False
    for _ in range(max_iter):
        value, grad_a, grad_b, info_aa, info_ab, info_bb = _cloglog_value_and_score(
            theta, eta, y, weights, l2_penalty
        )
        if max(abs(grad_a), abs(grad_b)) < tol:
            converged = True
            break
        determinant = info_aa * info_bb - info_ab * info_ab
        if not math.isfinite(determinant) or determinant <= 1e-18:
            break
        delta_a = (info_bb * grad_a - info_ab * grad_b) / determinant
        delta_b = (-info_ab * grad_a + info_aa * grad_b) / determinant
        if not (math.isfinite(delta_a) and math.isfinite(delta_b)):
            break
        scale = 1.0
        accepted = False
        while scale >= 1e-6:
            candidate = theta + scale * np.array([delta_a, delta_b], dtype=np.float64)
            candidate_value = _cloglog_value_and_score(candidate, eta, y, weights, l2_penalty)[0]
            if candidate_value >= value - 1e-12:
                theta = candidate
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
        if max(abs(scale * delta_a), abs(scale * delta_b)) < tol:
            converged = True
            break
    if not converged:
        _value, grad_a, grad_b, _aa, _ab, _bb = _cloglog_value_and_score(
            theta, eta, y, weights, l2_penalty
        )
        converged = max(abs(grad_a), abs(grad_b)) <= 1e-5
    return float(theta[0]), float(theta[1]), converged


def _fit_cloglog_slope(
    eta: NDArray[np.float64],
    y: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> tuple[float, float, float] | None:
    """Fit cloglog slope with small-penalty fallback; return ``(alpha, beta, l2)``."""
    for penalty in (1e-8, 1e-4, 1e-2):
        fitted = _fit_cloglog_slope_once(eta, y, weights, l2_penalty=penalty)
        if fitted is None:
            return None
        alpha, beta, converged = fitted
        if converged and math.isfinite(alpha) and math.isfinite(beta):
            return alpha, beta, penalty
    return None


def _ipcw_horizon_weights(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
    horizon_time: float,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Return known horizon outcomes, binary targets, normalized IPCW weights, and mask."""
    event_by_horizon = (times <= horizon_time) & events
    survivor_after_horizon = times > horizon_time
    known = event_by_horizon | survivor_after_horizon
    known_indices = np.nonzero(known)[0]
    if known_indices.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return known, empty, empty, empty
    cens_times, g_vals = compute_kaplan_meier_censoring_jumps(times, events)
    g_tau = _eval_censoring_survival(cens_times, g_vals, horizon_time, strict_before=False)
    y = event_by_horizon[known].astype(np.float64)
    weights = np.empty(known_indices.size, dtype=np.float64)
    for position, index in enumerate(known_indices.tolist()):
        if bool(event_by_horizon[index]):
            g_value = _eval_censoring_survival(
                cens_times, g_vals, float(times[index]), strict_before=True
            )
        else:
            g_value = g_tau
        if g_value <= 1e-12:
            raise InputError(
                "Censoring survival dropped to zero before horizon_time; "
                "IPCW likelihood weights are undefined."
            )
        weights[position] = 1.0 / g_value
    mean_weight = float(np.mean(weights))
    if not math.isfinite(mean_weight) or mean_weight <= 0.0:
        raise InputError("IPCW likelihood weights are invalid at horizon_time.")
    return known, y, weights / mean_weight, weights


def compute_ipcw_auroc_at_horizon(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
    risks: NDArray[np.float64],
    tau: float,
    cens_times: NDArray[np.float64],
    g_vals: NDArray[np.float64],
) -> float | None:
    """Compute IPCW-weighted cumulative/dynamic AUROC at a horizon."""
    case_indices = np.nonzero((times <= tau) & events)[0]
    control_indices = np.nonzero(times > tau)[0]
    if case_indices.size == 0 or control_indices.size == 0:
        return None
    g_tau = _eval_censoring_survival(cens_times, g_vals, tau, strict_before=False)
    if g_tau <= 1e-12:
        return None
    weight_control = 1.0 / g_tau
    control_risks = risks[control_indices]
    control_weight_sum = weight_control * float(control_indices.size)
    numerator = 0.0
    case_weight_sum = 0.0
    for index in case_indices.tolist():
        g_case = _eval_censoring_survival(
            cens_times, g_vals, float(times[index]), strict_before=True
        )
        if g_case <= 1e-12:
            return None
        weight_case = 1.0 / g_case
        comparisons = float(risks[index]) - control_risks
        concordant = float(np.count_nonzero(comparisons > 0.0)) + 0.5 * float(
            np.count_nonzero(comparisons == 0.0)
        )
        numerator += weight_case * weight_control * concordant
        case_weight_sum += weight_case
    denominator = case_weight_sum * control_weight_sum
    if denominator <= 0.0 or not math.isfinite(denominator):
        return None
    value = numerator / denominator
    return float(value) if math.isfinite(value) else None


@dataclass(frozen=True, slots=True)
class SurvivalRecalibrator:
    """Frozen post-hoc survival recalibrator fit on a separate calibration split.

    Uses the complementary log-log proportional-hazards parameterization
    ``S(t | x) = exp(-exp(intercept + slope * eta(x)))`` at ``horizon_time``,
    where ``eta`` is the supplied risk score or ``log(-log(S_raw(t | x)))`` when
    ``predicted_survival`` is transformed. ``intercept`` is the fitted baseline
    log-cumulative-hazard offset. ``input_source`` records which predictor scale
    was used at fit time and constrains application to the same mode. Apply only
    to held-out evaluation data.
    """

    method: SurvivalRecalibrationMethod
    horizon_time: float
    intercept: float
    slope: float
    clip_eps: float
    n_fit_samples: int
    n_fit_events: int
    n_fit_events_by_horizon: int
    n_fit_censored_before_horizon: int
    observed_event_probability: float
    converged: bool
    l2_penalty: float = 0.0
    input_source: Literal["risk_scores", "predicted_survival"] = "risk_scores"

    def __post_init__(self) -> None:
        """Validate recalibrator method and numerical invariants."""
        if self.method not in ("intercept", "slope_intercept"):
            raise InputError(f"Unsupported survival recalibration method: {self.method!r}.")
        _ = validate_survival_horizon_time(self.horizon_time)
        _ = _validate_clip_eps(self.clip_eps)
        if not math.isfinite(self.intercept):
            raise InputError("SurvivalRecalibrator.intercept must be finite.")
        if not math.isfinite(self.slope) or self.slope <= 0.0:
            raise InputError("SurvivalRecalibrator.slope must be finite and positive.")
        if self.method == "intercept" and abs(self.slope - 1.0) > 1e-12:
            raise InputError("Intercept-only survival recalibration requires slope == 1.0.")
        if not math.isfinite(self.l2_penalty) or self.l2_penalty < 0.0:
            raise InputError("SurvivalRecalibrator.l2_penalty must be finite and non-negative.")
        if self.input_source not in ("risk_scores", "predicted_survival"):
            raise InputError(f"Unsupported input_source: {self.input_source!r}.")
        if self.n_fit_samples < 2:
            raise InputError("SurvivalRecalibrator.n_fit_samples must be >= 2.")
        if not (0.0 <= self.observed_event_probability <= 1.0):
            raise InputError("SurvivalRecalibrator.observed_event_probability must lie in [0, 1].")

    @property
    def baseline_log_cumulative_hazard(self) -> float:
        """Return the fitted baseline log-cumulative-hazard offset ``alpha``."""
        return self.intercept

    @property
    def alpha(self) -> float:
        """Alias for the fitted baseline log-cumulative-hazard offset."""
        return self.intercept

    @property
    def calibration_slope(self) -> float:
        """Alias for the fitted cloglog calibration slope."""
        return self.slope

    @property
    def calibration_intercept(self) -> float:
        """Alias for the fitted baseline log-cumulative-hazard offset."""
        return self.intercept

    def to_dict(self) -> dict[str, Any]:
        """Serialize recalibrator parameters and provenance to strict JSON."""
        return {
            "method": self.method,
            "horizon_time": self.horizon_time,
            "intercept": self.intercept,
            "baseline_log_cumulative_hazard": self.intercept,
            "slope": self.slope,
            "clip_eps": self.clip_eps,
            "n_fit_samples": self.n_fit_samples,
            "n_fit_events": self.n_fit_events,
            "n_fit_events_by_horizon": self.n_fit_events_by_horizon,
            "n_fit_censored_before_horizon": self.n_fit_censored_before_horizon,
            "observed_event_probability": self.observed_event_probability,
            "converged": self.converged,
            "l2_penalty": self.l2_penalty,
            "input_source": self.input_source,
        }


def fit_survival_recalibrator(
    times: Sequence[float] | NDArray[Any] | ArrayLike,
    events: Sequence[int] | Sequence[bool] | NDArray[Any] | ArrayLike,
    risk_scores: Sequence[float] | NDArray[Any] | ArrayLike,
    *,
    horizon_time: float,
    predicted_survival: Sequence[float] | NDArray[Any] | ArrayLike | None = None,
    method: SurvivalRecalibrationMethod = "intercept",
    clip_eps: float = 1e-6,
) -> SurvivalRecalibrator:
    """Fit a frozen post-hoc survival recalibrator on a calibration split.

    Uses the complementary log-log proportional-hazards model
    ``S(t | x) = exp(-exp(alpha + beta * eta(x)))`` at ``horizon_time``.
    ``eta`` equals ``risk_scores`` (higher means higher hazard), or
    ``log(-log(S_raw))`` when ``predicted_survival`` is supplied.
    ``method="intercept"`` fixes ``beta = 1`` and solves ``alpha`` so mean
    predicted event risk equals the Kaplan-Meier observed event risk at
    ``horizon_time``. ``method="slope_intercept"`` fits both parameters by
    damped Newton-Raphson on the IPCW-weighted Bernoulli cloglog likelihood at
    the horizon with small-penalty fallback.

    Fit strictly on a calibration split and apply only to held-out evaluation
    rows; no test labels or events are used by
    :func:`apply_survival_recalibrator`.

    Parameters
    ----------
    times : array_like
        1D finite non-negative follow-up times in a consistent time unit.
    events : array_like
        1D binary event indicators (``1`` event, ``0`` right-censored).
    risk_scores : array_like
        1D finite continuous risk scores where higher means higher hazard.
    horizon_time : float
        Positive finite evaluation horizon in the same time unit as ``times``.
    predicted_survival : array_like | None, optional
        1D predicted survival probabilities at ``horizon_time`` in ``[0, 1]``.
        When supplied, ``eta = log(-log(predicted_survival))`` is used and the
        recorded ``input_source`` is ``"predicted_survival"``; otherwise it is
        ``"risk_scores"``.
    method : {"intercept", "slope_intercept"}, optional
        Recalibration parameterization. Defaults to ``"intercept"``.
    clip_eps : float, optional
        Symmetrical probability clipping bound strictly in ``(0, 0.5)``.
        Defaults to ``1e-6``.

    Returns
    -------
    SurvivalRecalibrator
        Frozen recalibrator with fitted parameters and training provenance.
    """
    if method not in ("intercept", "slope_intercept"):
        raise InputError(f"Unsupported survival recalibration method: {method!r}.")
    tau = validate_survival_horizon_time(horizon_time)
    eps = _validate_clip_eps(clip_eps)
    times_arr, events_arr = validate_survival_time_events(times, events)
    n_samples = int(times_arr.size)
    risks = validate_survival_scores(risk_scores, name="risk_scores", expected_size=n_samples)
    if predicted_survival is not None:
        predicted = validate_survival_probabilities(predicted_survival, expected_size=n_samples)
        eta = _cloglog_eta_from_survival(predicted, eps)
        input_source: Literal["risk_scores", "predicted_survival"] = "predicted_survival"
    else:
        eta = risks
        input_source = "risk_scores"
    event_by_horizon = (times_arr <= tau) & events_arr
    followed_past = times_arr > tau
    n_events_by_horizon = int(np.count_nonzero(event_by_horizon))
    n_followed_past = int(np.count_nonzero(followed_past))
    n_censored_before = int(np.count_nonzero((times_arr < tau) & ~events_arr))
    km_risk = float(1.0 - compute_kaplan_meier_survival_at_horizon(times_arr, events_arr, tau))
    if n_events_by_horizon < 1 or n_followed_past < 1 or not (0.0 < km_risk < 1.0):
        raise InputError(
            "horizon_time lacks sufficient uncensored follow-up: need at least one "
            "observed event at or before horizon_time and at least one subject "
            "followed beyond horizon_time."
        )
    l2_used = 0.0
    converged = True
    if method == "intercept":
        alpha = _solve_cloglog_intercept(eta, km_risk)
        if alpha is None:
            raise InputError(
                "Failed to solve intercept-only survival recalibration at horizon_time."
            )
        slope = 1.0
    else:
        known_mask, y, weights, _raw_weights = _ipcw_horizon_weights(times_arr, events_arr, tau)
        eta_known = eta[known_mask]
        if eta_known.size < 2 or float(np.std(eta_known)) <= 1e-12:
            raise InputError(
                "risk_scores are constant at horizon_time; slope_intercept is unidentifiable."
            )
        fitted = _fit_cloglog_slope(eta_known, y, weights)
        if fitted is None:
            raise InputError(
                "Survival recalibration slope_intercept failed to converge; "
                "risk_scores may be degenerate at horizon_time."
            )
        alpha, slope, l2_used = fitted
        converged = True
        if slope <= 0.0:
            raise InputError(
                "Fitted survival calibration slope must be positive; risk_scores do not "
                "rank higher hazard at horizon_time."
            )
    return SurvivalRecalibrator(
        method=method,
        horizon_time=tau,
        intercept=alpha,
        slope=slope,
        clip_eps=eps,
        n_fit_samples=n_samples,
        n_fit_events=int(np.count_nonzero(events_arr)),
        n_fit_events_by_horizon=n_events_by_horizon,
        n_fit_censored_before_horizon=n_censored_before,
        observed_event_probability=km_risk,
        converged=converged,
        l2_penalty=l2_used,
        input_source=input_source,
    )


def apply_survival_recalibrator(
    recalibrator: SurvivalRecalibrator,
    risk_scores: Sequence[float] | NDArray[Any] | ArrayLike,
    *,
    predicted_survival: Sequence[float] | NDArray[Any] | ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Apply a frozen survival recalibrator to held-out risk scores or survival probabilities.

    Returns recalibrated survival probabilities at ``recalibrator.horizon_time``
    strictly in ``(0, 1)``. This function uses only the frozen parameters and
    never reads target labels or events.

    Parameters
    ----------
    recalibrator : SurvivalRecalibrator
        Recalibrator previously fit on a separate calibration split.
    risk_scores : array_like
        1D finite continuous risk scores aligned with the held-out rows.
    predicted_survival : array_like | None, optional
        1D predicted survival probabilities in ``[0, 1]`` aligned with
        ``risk_scores``. When supplied, ``eta = log(-log(S_raw))`` is used. The
        supplied input mode must match ``recalibrator.input_source`` or a
        ``ContractViolationError`` is raised.

    Returns
    -------
    numpy.ndarray
        1D float64 recalibrated survival probabilities strictly in ``(0, 1)``.
    """
    raw_recalibrator: Any = recalibrator
    if not isinstance(raw_recalibrator, SurvivalRecalibrator):
        raise ContractViolationError("recalibrator must be a SurvivalRecalibrator instance.")
    risks = validate_survival_scores(risk_scores, name="risk_scores")
    predicted: NDArray[np.float64] | None = None
    if predicted_survival is not None:
        predicted = validate_survival_probabilities(
            predicted_survival, expected_size=int(risks.size)
        )
    if recalibrator.input_source == "predicted_survival" and predicted is None:
        raise ContractViolationError(
            "Recalibrator was fit with predicted_survival; supply predicted_survival when applying."
        )
    if recalibrator.input_source == "risk_scores" and predicted is not None:
        raise ContractViolationError(
            "Recalibrator was fit with risk_scores; omit predicted_survival when applying."
        )
    if predicted is not None:
        eta = _cloglog_eta_from_survival(predicted, recalibrator.clip_eps)
    else:
        eta = risks
    lp = recalibrator.intercept + recalibrator.slope * eta
    survival = np.exp(-np.exp(np.clip(lp, -500.0, 500.0)))
    return np.asarray(
        np.clip(survival, recalibrator.clip_eps, 1.0 - recalibrator.clip_eps),
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True)
class SurvivalCalibrationBin:
    """Predictions and Kaplan-Meier observed event probability in one risk quantile bin."""

    bin_index: int
    n_samples: int
    n_events_by_horizon: int
    mean_predicted_event_probability: float | None
    km_observed_event_probability: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize one calibration bin to strict JSON-safe values."""
        return {
            "bin_index": self.bin_index,
            "n_samples": self.n_samples,
            "n_events_by_horizon": self.n_events_by_horizon,
            "mean_predicted_event_probability": _clean_json_float(
                self.mean_predicted_event_probability
            ),
            "km_observed_event_probability": _clean_json_float(self.km_observed_event_probability),
        }


@dataclass(frozen=True, slots=True)
class SurvivalCalibrationResult:
    """Horizon-specific right-censored survival calibration assessment."""

    n_samples: int
    n_events: int
    n_events_by_horizon: int
    n_censored_before_horizon: int
    censoring_fraction_before_horizon: float
    horizon_time: float
    observed_event_probability: float
    mean_predicted_event_probability: float
    oe_ratio: float | None
    calibration_in_the_large: float
    calibration_intercept: float | None
    calibration_slope: float | None
    ipcw_brier_score: float | None
    n_bins: int
    bins: tuple[SurvivalCalibrationBin, ...]
    findings: tuple[Finding, ...] = ()

    def __post_init__(self) -> None:
        """Freeze calibration bins into an immutable tuple."""
        object.__setattr__(self, "bins", tuple(self.bins))

    @property
    def calibration_difference(self) -> float:
        """Alias for calibration-in-the-large observed minus expected risk."""
        return self.calibration_in_the_large

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration metrics and quantile bins to strict JSON."""
        return {
            "n_samples": self.n_samples,
            "n_events": self.n_events,
            "n_events_by_horizon": self.n_events_by_horizon,
            "n_censored_before_horizon": self.n_censored_before_horizon,
            "censoring_fraction_before_horizon": _clean_json_float(
                self.censoring_fraction_before_horizon
            ),
            "horizon_time": self.horizon_time,
            "observed_event_probability": _clean_json_float(self.observed_event_probability),
            "mean_predicted_event_probability": _clean_json_float(
                self.mean_predicted_event_probability
            ),
            "oe_ratio": _clean_json_float(self.oe_ratio),
            "calibration_in_the_large": _clean_json_float(self.calibration_in_the_large),
            "calibration_intercept": _clean_json_float(self.calibration_intercept),
            "calibration_slope": _clean_json_float(self.calibration_slope),
            "ipcw_brier_score": _clean_json_float(self.ipcw_brier_score),
            "n_bins": self.n_bins,
            "bins": [item.to_dict() for item in self.bins],
            "findings": [finding.to_dict() for finding in self.findings],
        }


def evaluate_horizon_survival_calibration(
    times: Sequence[float] | NDArray[Any] | ArrayLike,
    events: Sequence[int] | Sequence[bool] | NDArray[Any] | ArrayLike,
    predicted_survival: Sequence[float] | NDArray[Any] | ArrayLike,
    *,
    horizon_time: float,
    n_bins: int = 5,
) -> SurvivalCalibrationResult:
    """Assess right-censored survival calibration at one positive horizon.

    Computes Kaplan-Meier observed event probability at ``horizon_time``, mean
    predicted event probability, O/E ratio, calibration-in-the-large difference
    and clamp-respecting cloglog intercept, IPCW-weighted cloglog calibration
    slope, Graf IPCW Brier score, and quantile risk bins comparing mean predicted
    event probability with Kaplan-Meier observed event probability per bin. When
    no horizon outcome is known (zero events at or before ``horizon_time`` and
    zero survivors beyond it), ``oe_ratio`` and the IPCW Brier score are ``None``.

    Parameters
    ----------
    times : array_like
        1D finite non-negative follow-up times.
    events : array_like
        1D binary event indicators (``1`` event, ``0`` right-censored).
    predicted_survival : array_like
        1D predicted survival probabilities at ``horizon_time`` in ``[0, 1]``.
    horizon_time : float
        Positive finite evaluation horizon in the same time unit as ``times``.
    n_bins : int, optional
        Number of quantile risk bins (``>= 1``). Defaults to ``5``.

    Returns
    -------
    SurvivalCalibrationResult
        Horizon calibration metrics, quantile bins, and diagnostic findings.
    """
    raw_bins: Any = n_bins
    if isinstance(raw_bins, bool | np.bool_) or not isinstance(raw_bins, int | np.integer):
        raise InputError(f"n_bins must be a positive integer, got {n_bins!r}.")
    bins_int = int(raw_bins.item() if isinstance(raw_bins, np.generic) else raw_bins)
    if bins_int < 1:
        raise InputError(f"n_bins must be a positive integer, got {n_bins!r}.")
    tau = validate_survival_horizon_time(horizon_time)
    times_arr, events_arr = validate_survival_time_events(times, events)
    n_samples = int(times_arr.size)
    predicted = validate_survival_probabilities(predicted_survival, expected_size=n_samples)

    event_by_horizon = (times_arr <= tau) & events_arr
    followed_past = times_arr > tau
    n_events_by_horizon = int(np.count_nonzero(event_by_horizon))
    n_known_horizon = n_events_by_horizon + int(np.count_nonzero(followed_past))
    observed = float(1.0 - compute_kaplan_meier_survival_at_horizon(times_arr, events_arr, tau))
    predicted_event = 1.0 - predicted
    mean_predicted = float(np.mean(predicted_event))
    oe_ratio = compute_survival_oe_ratio(observed, mean_predicted) if n_known_horizon > 0 else None
    calibration_difference = float(observed - mean_predicted)
    eta = _cloglog_eta_from_survival(predicted, 1e-6)
    calibration_intercept = _solve_cloglog_intercept(eta, observed)
    calibration_slope: float | None = None
    try:
        known_mask, y_known, weights, _raw_weights = _ipcw_horizon_weights(
            times_arr, events_arr, tau
        )
        fitted = _fit_cloglog_slope(eta[known_mask], y_known, weights)
        if fitted is not None:
            calibration_slope = fitted[1]
    except InputError:
        calibration_slope = None
    cens_times, g_vals = compute_kaplan_meier_censoring_jumps(times_arr, events_arr)
    ipcw_brier = compute_ipcw_brier_at_horizon(
        times_arr, events_arr, predicted, tau, cens_times, g_vals
    )

    order = np.argsort(predicted_event, kind="stable")
    groups = np.array_split(order, bins_int)
    calibration_bins: list[SurvivalCalibrationBin] = []
    for bin_index, raw_indices in enumerate(groups):
        indices = raw_indices.tolist()
        if not indices:
            calibration_bins.append(
                SurvivalCalibrationBin(
                    bin_index=bin_index,
                    n_samples=0,
                    n_events_by_horizon=0,
                    mean_predicted_event_probability=None,
                    km_observed_event_probability=None,
                )
            )
            continue
        idx = np.asarray(indices, dtype=np.int64)
        sub_times = times_arr[idx]
        sub_events = events_arr[idx]
        sub_observed = float(
            1.0 - compute_kaplan_meier_survival_at_horizon(sub_times, sub_events, tau)
        )
        calibration_bins.append(
            SurvivalCalibrationBin(
                bin_index=bin_index,
                n_samples=int(idx.size),
                n_events_by_horizon=int(np.count_nonzero((sub_times <= tau) & sub_events)),
                mean_predicted_event_probability=float(np.mean(predicted_event[idx])),
                km_observed_event_probability=sub_observed,
            )
        )

    n_events_total = int(np.count_nonzero(events_arr))
    n_censored_before = int(np.count_nonzero((times_arr < tau) & ~events_arr))
    censoring_fraction = float(n_censored_before / n_samples)
    findings: list[Finding] = []
    if oe_ratio is not None and (oe_ratio < _CALIBRATION_OE_LOW or oe_ratio > _CALIBRATION_OE_HIGH):
        findings.append(
            Finding(
                code="survival_miscalibration_oe",
                severity="warning",
                message=(
                    f"Observed/Expected event risk ratio ({oe_ratio:.2f}) falls outside "
                    f"[{_CALIBRATION_OE_LOW:.2f}, {_CALIBRATION_OE_HIGH:.2f}]."
                ),
            )
        )
    if calibration_slope is not None and (
        calibration_slope < _CALIBRATION_SLOPE_LOW or calibration_slope > _CALIBRATION_SLOPE_HIGH
    ):
        findings.append(
            Finding(
                code="survival_calibration_slope_extreme",
                severity="warning",
                message=(
                    f"Survival calibration slope ({calibration_slope:.2f}) falls outside "
                    f"[{_CALIBRATION_SLOPE_LOW:.2f}, {_CALIBRATION_SLOPE_HIGH:.2f}]."
                ),
            )
        )
    if censoring_fraction > _HIGH_CENSORING_FRACTION:
        findings.append(
            Finding(
                code="high_censoring_before_horizon",
                severity="warning",
                message=(
                    f"Censoring before horizon_time is {censoring_fraction:.3f} of rows; "
                    "verify independent censoring before using horizon calibration."
                ),
            )
        )
    return SurvivalCalibrationResult(
        n_samples=n_samples,
        n_events=n_events_total,
        n_events_by_horizon=n_events_by_horizon,
        n_censored_before_horizon=n_censored_before,
        censoring_fraction_before_horizon=censoring_fraction,
        horizon_time=tau,
        observed_event_probability=observed,
        mean_predicted_event_probability=mean_predicted,
        oe_ratio=oe_ratio,
        calibration_in_the_large=calibration_difference,
        calibration_intercept=calibration_intercept,
        calibration_slope=calibration_slope,
        ipcw_brier_score=ipcw_brier,
        n_bins=bins_int,
        bins=tuple(calibration_bins),
        findings=tuple(findings),
    )
