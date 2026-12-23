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

__all__ = [
    "DecisionCurveResult",
    "SurvivalDecisionCurveResult",
    "decision_curve_analysis",
    "evaluate_survival_decision_curve",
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


def _km_event_prob_at_horizon(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
    horizon: float,
) -> float:
    if times.size == 0:
        return 0.0
    ev_times = np.unique(times[events & (times <= horizon)])
    surv = 1.0
    for t_k in ev_times:
        n_risk = int(np.count_nonzero(times >= t_k))
        d_k = int(np.count_nonzero((times == t_k) & events))
        if n_risk > 0:
            surv *= 1.0 - (d_k / n_risk)
    return float(max(0.0, min(1.0, 1.0 - surv)))


@dataclass(frozen=True)
class SurvivalDecisionCurveResult:
    """Horizon-specific censored survival Decision Curve Analysis (Vickers et al. 2008).

    Uses Kaplan-Meier cumulative incidence ``1 - S_KM(horizon)`` overall and within
    screen-positive subgroups (``predicted_event_prob >= p_t``) to compute Net Benefit
    under right-censoring.
    """

    n_samples: int
    horizon: float
    km_event_rate: float
    thresholds: NDArray[np.float64]
    net_benefit_model: NDArray[np.float64]
    net_benefit_all: NDArray[np.float64]
    net_benefit_none: NDArray[np.float64]
    net_interventions_avoided_per_100: NDArray[np.float64]
    screen_positive_fraction: NDArray[np.float64]
    findings: tuple[Finding, ...] = ()

    def __post_init__(self) -> None:
        """Freeze internal NumPy arrays."""
        for attr in (
            "thresholds",
            "net_benefit_model",
            "net_benefit_all",
            "net_benefit_none",
            "net_interventions_avoided_per_100",
            "screen_positive_fraction",
        ):
            arr = np.array(getattr(self, attr), dtype=np.float64, copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, attr, arr)

    def to_dict(self) -> dict[str, Any]:
        """Serialize survival DCA curve to strict JSON."""
        return {
            "n_samples": self.n_samples,
            "horizon": self.horizon,
            "km_event_rate": self.km_event_rate,
            "thresholds": self.thresholds.tolist(),
            "net_benefit_model": self.net_benefit_model.tolist(),
            "net_benefit_all": self.net_benefit_all.tolist(),
            "net_benefit_none": self.net_benefit_none.tolist(),
            "net_interventions_avoided_per_100": self.net_interventions_avoided_per_100.tolist(),
            "screen_positive_fraction": self.screen_positive_fraction.tolist(),
            "findings": [f.to_dict() for f in self.findings],
        }


def evaluate_survival_decision_curve(
    event_times: ArrayLike,
    event_observed: ArrayLike,
    predicted_event_probs: ArrayLike,
    horizon: float,
    *,
    thresholds: Sequence[float] | NDArray[Any] | None = None,
) -> SurvivalDecisionCurveResult:
    """Compute horizon-specific right-censored survival Decision Curve Analysis.

    Parameters
    ----------
    event_times : array_like
        1D non-negative follow-up times.
    event_observed : array_like
        1D binary event indicators (``1`` = event, ``0`` = right-censored).
    predicted_event_probs : array_like
        1D predicted cumulative event probabilities ``1 - S(horizon)`` in ``[0, 1]``.
    horizon : float
        Positive finite time horizon ``tau`` (same time unit as ``event_times``).
    thresholds : Sequence[float] | ndarray | None, optional
        Decision probability thresholds strictly inside ``(0, 1)``. Defaults to
        19 evenly spaced thresholds from ``0.05`` to ``0.95``.
    """
    t_raw = np.asarray(event_times)
    e_raw = np.asarray(event_observed)
    p_raw = np.asarray(predicted_event_probs)
    if (
        t_raw.ndim != 1
        or e_raw.ndim != 1
        or p_raw.ndim != 1
        or t_raw.size == 0
        or not (t_raw.size == e_raw.size == p_raw.size)
    ):
        raise InputError(
            "event_times, event_observed, and predicted_event_probs must be non-empty 1D equal."
        )
    if type(horizon) is bool or not math.isfinite(float(horizon)) or float(horizon) <= 0.0:
        raise ContractViolationError(f"horizon must be finite and > 0, got {horizon!r}.")
    tau = float(horizon)

    times = np.asarray(t_raw, dtype=np.float64)
    if not np.all(np.isfinite(times)) or np.any(times < 0.0):
        raise InputError("event_times must be finite and non-negative.")
    if np.issubdtype(e_raw.dtype, np.bool_):
        events = e_raw.astype(np.bool_)
    else:
        ef = np.asarray(e_raw, dtype=np.float64)
        if not np.all(np.isfinite(ef)) or not np.all((ef == 0.0) | (ef == 1.0)):
            raise InputError("event_observed must contain only binary values {0, 1}.")
        events = ef == 1.0
    probs = np.asarray(p_raw, dtype=np.float64)
    if not np.all(np.isfinite(probs)) or np.any(probs < 0.0) or np.any(probs > 1.0):
        raise InputError("predicted_event_probs must be finite and within [0, 1].")

    if thresholds is None:
        thresh_arr = np.linspace(0.05, 0.95, 19, dtype=np.float64)
    else:
        thresh_arr = np.asarray(thresholds, dtype=np.float64)
        if thresh_arr.ndim != 1 or thresh_arr.size == 0:
            raise ContractViolationError("thresholds must be a non-empty 1D sequence.")
        if (
            not np.all(np.isfinite(thresh_arr))
            or np.any(thresh_arr <= 0.0)
            or np.any(thresh_arr >= 1.0)
        ):
            raise ContractViolationError("thresholds must lie strictly within (0.0, 1.0).")

    km_all = _km_event_prob_at_horizon(times, events, tau)
    nb_model = np.empty_like(thresh_arr)
    nb_all = np.empty_like(thresh_arr)
    nb_none = np.zeros_like(thresh_arr)
    avoided = np.empty_like(thresh_arr)
    sp_frac = np.empty_like(thresh_arr)

    for idx, pt_val in enumerate(thresh_arr):
        pt = float(pt_val)
        odds = pt / (1.0 - pt)
        pos_mask = probs >= pt
        frac = float(np.mean(pos_mask))
        sp_frac[idx] = frac
        if frac > 0.0:
            km_pos = _km_event_prob_at_horizon(times[pos_mask], events[pos_mask], tau)
            tp_rate = frac * km_pos
            fp_rate = frac * (1.0 - km_pos)
            nb_m = tp_rate - fp_rate * odds
        else:
            nb_m = 0.0
        nb_a = km_all - (1.0 - km_all) * odds
        nb_model[idx] = nb_m
        nb_all[idx] = nb_a
        avoided[idx] = 100.0 * (nb_m - nb_a) / odds

    findings: list[Finding] = []
    if float(np.max(times)) < tau:
        findings.append(
            Finding(
                code="survival_dca_horizon_beyond_followup",
                severity="warning",
                message=(
                    f"Maximum observed follow-up ({float(np.max(times)):g}) is shorter than "
                    f"horizon ({tau:g}); interpret KM event estimates cautiously."
                ),
            )
        )
    if np.any(nb_model < 0.0):
        findings.append(
            Finding(
                code="negative_net_benefit_thresholds",
                severity="warning",
                message=(
                    "Model achieves negative survival Net Benefit at one or more thresholds "
                    "(verify horizon calibration)."
                ),
            )
        )

    return SurvivalDecisionCurveResult(
        n_samples=int(times.size),
        horizon=tau,
        km_event_rate=km_all,
        thresholds=thresh_arr,
        net_benefit_model=nb_model,
        net_benefit_all=nb_all,
        net_benefit_none=nb_none,
        net_interventions_avoided_per_100=avoided,
        screen_positive_fraction=sp_frac,
        findings=tuple(findings),
    )
