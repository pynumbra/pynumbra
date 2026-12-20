# SPDX-License-Identifier: Apache-2.0
"""Time-to-event survival evaluation: Kaplan-Meier, Harrell C, IPCW Brier & competing risks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "CompetingRisksResult",
    "KaplanMeierResult",
    "SurvivalMetrics",
    "compute_kaplan_meier",
    "evaluate_competing_risks",
    "evaluate_survival",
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
