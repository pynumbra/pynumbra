# SPDX-License-Identifier: Apache-2.0
"""Independent reference parity for right-censored survival estimators.

Harrell's C-index and horizon Kaplan-Meier survival are cross-validated against
``lifelines`` (``concordance_index`` and ``KaplanMeierFitter``). The Graf et al.
(1999) IPCW Brier score and cumulative/dynamic IPCW AUROC are checked against
an independent textbook implementation whose censoring survival curve
``G(t) = P(C > t)`` is estimated with ``lifelines.KaplanMeierFitter`` fitted to
the censoring indicator.

All cohorts are small synthetic, domain-agnostic arrays containing tied event
times, event/censoring ties, tied risk scores, and right-censoring.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from pynumbra.evaluation.survival import (
    compute_harrell_c_index,
    compute_ipcw_auroc_at_horizon,
    compute_ipcw_brier_at_horizon,
    compute_kaplan_meier_censoring_jumps,
    compute_kaplan_meier_survival_at_horizon,
)

lifelines = pytest.importorskip("lifelines")
lifelines_utils = pytest.importorskip("lifelines.utils")
pytestmark = pytest.mark.reference

_ATOL = 1e-12


def _assert_parity(actual: float | None, reference: float | None) -> None:
    if reference is None:
        assert actual is None
        return
    assert actual is not None
    np.testing.assert_allclose(actual, reference, atol=_ATOL, rtol=0.0)


def _tie_heavy_cohort() -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64]]:
    """Return a 10-row synthetic tie-heavy right-censored cohort."""
    times = np.array(
        [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0],
        dtype=np.float64,
    )
    events = np.array(
        [True, True, False, True, True, False, False, True, False, False],
        dtype=np.bool_,
    )
    risks = np.array(
        [0.9, 0.4, 0.5, 0.8, 0.8, 0.8, 0.7, 0.3, 0.6, 0.1],
        dtype=np.float64,
    )
    return times, events, risks


def _tie_heavy_survival_probs() -> NDArray[np.float64]:
    """Return fixed predicted survival probabilities aligned with ``_tie_heavy_cohort``."""
    return np.array(
        [0.82, 0.61, 0.57, 0.74, 0.48, 0.66, 0.53, 0.29, 0.44, 0.38],
        dtype=np.float64,
    )


def _lifelines_c_index(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
    risks: NDArray[np.float64],
) -> float:
    # lifelines orders predicted scores like survival time (higher = longer), so negate risks.
    return float(lifelines_utils.concordance_index(times, -risks, events))


def _lifelines_predict(kmf: Any, horizon: float) -> float:
    values = np.asarray(kmf.predict(horizon), dtype=np.float64).reshape(-1)
    return float(values[-1])


def _censoring_km_grid(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit reverse Kaplan-Meier censoring survival ``G(t) = P(C > t)`` with lifelines."""
    kmf = lifelines.KaplanMeierFitter().fit(times, event_observed=~events)
    survival = kmf.survival_function_
    grid_t = np.asarray(survival.index, dtype=np.float64)
    grid_g = np.asarray(survival.iloc[:, 0], dtype=np.float64)
    return grid_t, grid_g


def _reference_censoring_survival(
    grid_t: NDArray[np.float64],
    grid_g: NDArray[np.float64],
    query: float,
    *,
    left_limit: bool,
) -> float:
    """Evaluate a right-continuous KM censoring curve before or after jumps at ``query``.

    ``left_limit=True`` returns ``G(query-)`` strictly before any censoring jump
    at ``query``. ``left_limit=False`` returns the post-jump value ``G(query)``
    including censoring at ``query``.
    """
    side = "left" if left_limit else "right"
    position = int(np.searchsorted(grid_t, query, side=side)) - 1
    return 1.0 if position < 0 else float(grid_g[position])


def _reference_ipcw_brier(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
    survival_probs: NDArray[np.float64],
    horizon: float,
    grid_t: NDArray[np.float64],
    grid_g: NDArray[np.float64],
) -> float | None:
    """Evaluate the Graf et al. (1999) textbook IPCW Brier score at ``horizon``.

    Events with ``T_i <= horizon`` use the left-limit weight ``1 / G(T_i-)``;
    subjects still at risk past the horizon (``T_i > horizon``) use ``1 / G(horizon)``.
    An event occurring exactly at ``horizon`` is a known event outcome.
    """
    known = ((times <= horizon) & events) | (times > horizon)
    if not bool(np.any(known)):
        return None
    total = 0.0
    g_horizon: float | None = None
    for index in range(times.size):
        t_i = float(times[index])
        if t_i <= horizon and bool(events[index]):
            g_event = _reference_censoring_survival(grid_t, grid_g, t_i, left_limit=True)
            if g_event <= _ATOL:
                return None
            total += (0.0 - float(survival_probs[index])) ** 2 / g_event
        elif t_i > horizon:
            if g_horizon is None:
                g_horizon = _reference_censoring_survival(grid_t, grid_g, horizon, left_limit=False)
                if g_horizon <= _ATOL:
                    return None
            total += (1.0 - float(survival_probs[index])) ** 2 / g_horizon
    return total / float(times.size)


def _reference_ipcw_auroc(
    times: NDArray[np.float64],
    events: NDArray[np.bool_],
    risks: NDArray[np.float64],
    horizon: float,
    grid_t: NDArray[np.float64],
    grid_g: NDArray[np.float64],
) -> float | None:
    """Evaluate the textbook cumulative/dynamic IPCW AUROC at ``horizon``.

    Cases are observed events with ``T_i <= horizon`` weighted by ``1 / G(T_i-)``.
    Controls are subjects with ``T_j > horizon`` weighted by ``1 / G(horizon)``.
    Tied risk scores contribute ``0.5``; events exactly at ``horizon`` are cases.
    """
    case_indices = np.flatnonzero((times <= horizon) & events)
    control_indices = np.flatnonzero(times > horizon)
    if case_indices.size == 0 or control_indices.size == 0:
        return None
    g_horizon = _reference_censoring_survival(grid_t, grid_g, horizon, left_limit=False)
    if g_horizon <= _ATOL:
        return None
    control_weight = 1.0 / g_horizon
    control_risks = risks[control_indices]
    numerator = 0.0
    case_weight_sum = 0.0
    for index in case_indices.tolist():
        g_case = _reference_censoring_survival(grid_t, grid_g, float(times[index]), left_limit=True)
        if g_case <= _ATOL:
            return None
        case_weight = 1.0 / g_case
        comparisons = float(risks[index]) - control_risks
        concordant = float(np.count_nonzero(comparisons > 0.0)) + 0.5 * float(
            np.count_nonzero(comparisons == 0.0)
        )
        numerator += case_weight * control_weight * concordant
        case_weight_sum += case_weight
    denominator = case_weight_sum * control_weight * float(control_indices.size)
    if denominator <= 0.0 or not np.isfinite(denominator):
        return None
    value = numerator / denominator
    return float(value) if np.isfinite(value) else None


def test_harrell_c_index_parity_tie_heavy_fixture() -> None:
    """Harrell C parity on tied event times, event/censoring ties, and tied risks.

    Simultaneous events are non-comparable. At an event/censoring tie, the event
    row is compared with the censored row and is expected to carry the higher
    risk. Tied risk scores receive ``0.5``. lifelines expects predicted scores
    ordered like survival time, so the parity call negates PyNumbra risk scores.
    """
    times, events, risks = _tie_heavy_cohort()
    comparable, c_index = compute_harrell_c_index(times, events, risks)
    assert comparable == 28
    assert c_index is not None
    np.testing.assert_allclose(c_index, 5.0 / 7.0, atol=_ATOL, rtol=0.0)
    _assert_parity(c_index, _lifelines_c_index(times, events, risks))


def test_harrell_c_index_parity_randomized_right_censored_cohort() -> None:
    """Harrell C parity across randomized right-censored synthetic cohorts with integer ties."""
    rng = np.random.default_rng(20261226)
    for _ in range(8):
        n = 64
        times = rng.integers(0, 9, size=n).astype(np.float64)
        events = rng.random(n) < 0.65
        events[0] = True
        risks = rng.integers(0, 5, size=n).astype(np.float64)
        comparable, c_index = compute_harrell_c_index(times, events, risks)
        assert comparable > 0
        _assert_parity(c_index, _lifelines_c_index(times, events, risks))


def test_kaplan_meier_survival_at_horizon_parity_tie_heavy_fixture() -> None:
    """Kaplan-Meier horizon parity with events-before-censoring and right-continuous ties.

    Both estimators keep subjects censored at ``t`` in the risk set for events at
    ``t`` and return the post-jump survival when the horizon equals an event or
    censoring time. Horizons span exact event/censoring ties, intervals between
    steps, and follow-up beyond the maximum observed time.
    """
    times, events, _ = _tie_heavy_cohort()
    kmf = lifelines.KaplanMeierFitter().fit(times, event_observed=events)
    horizons = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 4.5, 5.0, 6.0)
    for horizon in horizons:
        _assert_parity(
            compute_kaplan_meier_survival_at_horizon(times, events, horizon),
            _lifelines_predict(kmf, horizon),
        )


def test_kaplan_meier_survival_at_horizon_parity_randomized_cohort() -> None:
    """Kaplan-Meier horizon parity across randomized right-censored synthetic cohorts."""
    rng = np.random.default_rng(20261227)
    for _ in range(6):
        n = 48
        times = rng.integers(0, 10, size=n).astype(np.float64)
        events = rng.random(n) < 0.6
        events[0] = True
        kmf = lifelines.KaplanMeierFitter().fit(times, event_observed=events)
        horizons = sorted({0.5, 4.5, 9.5, 11.0, *set(np.unique(times).tolist())})
        for horizon in horizons:
            horizon_value = float(horizon)
            _assert_parity(
                compute_kaplan_meier_survival_at_horizon(times, events, horizon_value),
                _lifelines_predict(kmf, horizon_value),
            )


def test_ipcw_metrics_parity_hand_derived_tie_fixture() -> None:
    """Exact hand-derived Graf IPCW Brier and AUROC with event/censoring ties.

    Six synthetic rows have events at times ``1, 2, 4`` and censoring at times
    ``1, 3, 4``. The reverse Kaplan-Meier censoring survival ``G(t) = P(C > t)``
    drops to ``5/6`` at ``t=1``, ``5/9`` at ``t=3``, and ``5/18`` at ``t=4``.
    At ``horizon=2.0``: event weights are ``1/G(1-)=1`` and ``1/G(2-)=6/5``,
    and the control weight is ``1/G(2)=6/5``. The textbook Brier score is
    ``0.64 + 0.3 + (0.09 + 0.49 + 0.36) * 6/5 = 2.068``, so ``2.068 / 6 = 517/1500``.
    The IPCW AUROC is ``49/66`` because the tied risk score ``0.9`` contributes
    ``0.5``. At the censoring-time horizon ``tau=3.0``, post-jump ``G(3)=5/9``
    gives Brier ``247/600`` (``(0.64 + 0.3 + (0.49 + 0.36) * 9/5) / 6``) while the
    censored row at ``t=3`` is neither a case nor a control, so AUROC is ``1.0``.
    Events at exactly ``horizon`` are cases, event rows use ``G(T_i-)`` while
    subjects with ``T_i > horizon`` use post-jump ``G(horizon)``, and the
    event/censoring tie at ``t=1`` follows events-before-censoring ordering.
    """
    times = np.array([1.0, 1.0, 2.0, 3.0, 4.0, 4.0], dtype=np.float64)
    events = np.array([True, False, True, False, True, False], dtype=np.bool_)
    risks = np.array([0.9, 0.8, 0.8, 0.9, 0.4, 0.2], dtype=np.float64)
    survival_probs = np.array([0.8, 0.6, 0.5, 0.7, 0.3, 0.4], dtype=np.float64)
    horizon = 2.0

    cens_times, g_vals = compute_kaplan_meier_censoring_jumps(times, events)
    brier = compute_ipcw_brier_at_horizon(
        times, events, survival_probs, horizon, cens_times, g_vals
    )
    auroc = compute_ipcw_auroc_at_horizon(times, events, risks, horizon, cens_times, g_vals)
    assert brier is not None
    assert auroc is not None
    np.testing.assert_allclose(brier, 517.0 / 1500.0, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(auroc, 49.0 / 66.0, atol=_ATOL, rtol=0.0)

    brier_at_censoring = compute_ipcw_brier_at_horizon(
        times, events, survival_probs, 3.0, cens_times, g_vals
    )
    auroc_at_censoring = compute_ipcw_auroc_at_horizon(
        times, events, risks, 3.0, cens_times, g_vals
    )
    assert brier_at_censoring is not None
    assert auroc_at_censoring is not None
    np.testing.assert_allclose(brier_at_censoring, 247.0 / 600.0, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(auroc_at_censoring, 1.0, atol=_ATOL, rtol=0.0)

    grid_t, grid_g = _censoring_km_grid(times, events)
    _assert_parity(
        brier,
        _reference_ipcw_brier(times, events, survival_probs, horizon, grid_t, grid_g),
    )
    _assert_parity(
        auroc,
        _reference_ipcw_auroc(times, events, risks, horizon, grid_t, grid_g),
    )
    _assert_parity(
        brier_at_censoring,
        _reference_ipcw_brier(times, events, survival_probs, 3.0, grid_t, grid_g),
    )
    _assert_parity(
        auroc_at_censoring,
        _reference_ipcw_auroc(times, events, risks, 3.0, grid_t, grid_g),
    )


def test_ipcw_metrics_parity_tie_heavy_cohort() -> None:
    """IPCW Brier/AUROC parity on a tie-heavy cohort across event/censoring horizons.

    Convention notes for the independent textbook reference (Graf et al., 1999)
    driven by ``lifelines`` reverse Kaplan-Meier censoring survival: known events
    with ``T_i <= horizon`` are weighted by ``1 / G(T_i-)`` (strictly before any
    censoring jump at ``T_i``); subjects with ``T_i > horizon`` and AUROC controls
    are weighted by ``1 / G(horizon)`` (including censoring at ``horizon``).
    Events exactly at ``horizon`` are cases. Tied risk scores contribute ``0.5``.
    At ``horizon=5.0`` the last observation is censored, so ``G(horizon)=0`` and
    no control exists: IPCW Brier remains defined from earlier events while IPCW
    AUROC is undefined (``None``) in both implementations.
    """
    times, events, risks = _tie_heavy_cohort()
    survival_probs = _tie_heavy_survival_probs()
    cens_times, g_vals = compute_kaplan_meier_censoring_jumps(times, events)
    grid_t, grid_g = _censoring_km_grid(times, events)
    horizons = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 4.5, 5.0, 6.0)

    brier_defined = 0
    auroc_defined = 0
    for horizon in horizons:
        reference_brier = _reference_ipcw_brier(
            times, events, survival_probs, horizon, grid_t, grid_g
        )
        brier = compute_ipcw_brier_at_horizon(
            times, events, survival_probs, horizon, cens_times, g_vals
        )
        _assert_parity(brier, reference_brier)
        if reference_brier is not None:
            brier_defined += 1

        reference_auroc = _reference_ipcw_auroc(times, events, risks, horizon, grid_t, grid_g)
        auroc = compute_ipcw_auroc_at_horizon(times, events, risks, horizon, cens_times, g_vals)
        _assert_parity(auroc, reference_auroc)
        if reference_auroc is not None:
            auroc_defined += 1

    assert brier_defined == len(horizons)
    assert auroc_defined == 7


def test_ipcw_metrics_parity_randomized_right_censored_cohort() -> None:
    """IPCW Brier/AUROC parity across randomized right-censored synthetic cohorts."""
    rng = np.random.default_rng(20261228)
    for _ in range(4):
        n = 48
        times = rng.integers(0, 10, size=n).astype(np.float64)
        events = rng.random(n) < 0.65
        events[0] = True
        risks = rng.integers(0, 5, size=n).astype(np.float64)
        survival_probs = rng.uniform(0.0, 1.0, size=n)
        cens_times, g_vals = compute_kaplan_meier_censoring_jumps(times, events)
        grid_t, grid_g = _censoring_km_grid(times, events)
        horizons = sorted({0.5, 2.5, 4.5, 9.5, 10.5, *set(np.unique(times).tolist())})
        for horizon in horizons:
            horizon_value = float(horizon)
            _assert_parity(
                compute_ipcw_brier_at_horizon(
                    times, events, survival_probs, horizon_value, cens_times, g_vals
                ),
                _reference_ipcw_brier(times, events, survival_probs, horizon_value, grid_t, grid_g),
            )
            _assert_parity(
                compute_ipcw_auroc_at_horizon(
                    times, events, risks, horizon_value, cens_times, g_vals
                ),
                _reference_ipcw_auroc(times, events, risks, horizon_value, grid_t, grid_g),
            )
