# SPDX-License-Identifier: Apache-2.0
"""Time-to-event survival evaluation: Harrell's C-index and Graf IPCW Brier score."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError, InputError

__all__ = ["SurvivalMetrics", "evaluate_survival"]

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
