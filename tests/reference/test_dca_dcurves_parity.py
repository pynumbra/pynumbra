# SPDX-License-Identifier: Apache-2.0
"""Independent reference parity for binary and survival Decision Curve Analysis.

Cross-validates ``pynumbra.evaluation.decision.decision_curve_analysis`` and
``pynumbra.evaluation.decision.survival_decision_curve_analysis`` against
``dcurves.dca`` (Apache-2.0) on deterministic synthetic binary and
right-censored survival cohorts.

Verified ``dcurves`` 1.1.7 implementation conventions (inspected directly):

- **Threshold inequality:** Both PyNumbra and ``dcurves`` define screen-positive
  rows inclusively as ``risk >= threshold``.
- **Boundary risk rectification:** ``dcurves._rectify_model_risk_boundaries`` shifts
  exact ``0`` to ``0 - sys.float_info.epsilon`` and exact ``1`` to
  ``1 + sys.float_info.epsilon`` so thresholds ``0`` and ``1`` behave consistently.
  For thresholds strictly inside ``(0, 1)`` (enforced by PyNumbra), this shift
  does not change ``risk >= threshold``.
- **Interventions avoided scaling:** Passing ``nper=100`` to ``dcurves.dca``
  matches PyNumbra's ``net_interventions_avoided_per_100``.
- **Survival Kaplan-Meier estimator:** ``dcurves`` uses default
  ``lifelines.KaplanMeierFitter()`` (right-continuous, events-before-censoring),
  matching ``pynumbra.evaluation.survival.compute_kaplan_meier_survival_at_horizon``.
- **Zero screen-positive subgroup:** When no row satisfies ``risk >= threshold``,
  both PyNumbra and ``dcurves`` report ``net_benefit_model == 0.0``.
- **Intentional convention delta (insufficient subgroup follow-up):** When a
  non-empty screen-positive subgroup has maximum follow-up strictly below
  ``horizon_time``, ``dcurves`` returns ``NaN``/``None`` for that threshold's
  model net benefit and interventions avoided, whereas PyNumbra evaluates the
  right-continuous Kaplan-Meier tail flat past the last observed time and emits
  the ``subgroup_insufficient_horizon_followup`` warning finding.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from pynumbra.evaluation.decision import (
    decision_curve_analysis,
    survival_decision_curve_analysis,
)

dcurves: Any = pytest.importorskip("dcurves")
pd: Any = pytest.importorskip("pandas")
pytestmark = pytest.mark.reference

_ATOL = 1e-12


def _extract_dcurves_arrays(
    dca_df: Any,
    model_name: str,
    thresholds: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Extract threshold-aligned NB/NIA arrays from ``dcurves.dca`` output."""
    out: dict[str, NDArray[np.float64]] = {}
    for key in (model_name, "all", "none"):
        sub = dca_df[dca_df["model"] == key].sort_values("threshold")
        sub_t = np.asarray(sub["threshold"], dtype=np.float64)
        np.testing.assert_allclose(sub_t, thresholds, atol=_ATOL, rtol=0.0)
        out[key] = np.asarray(sub["net_benefit"], dtype=np.float64)
    model_sub = dca_df[dca_df["model"] == model_name].sort_values("threshold")
    nia = np.asarray(model_sub["net_intervention_avoided"], dtype=np.float64)
    return out[model_name], out["all"], out["none"], nia


def test_binary_dca_parity_exact_threshold_ties_and_boundaries() -> None:
    """Binary DCA parity with exact ``p == threshold`` ties, 0/1 risks, and empty positives."""
    y_true = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0], dtype=np.int64)
    # Include exact 0.0, exact 1.0, and values equal to evaluated thresholds (0.2, 0.5, 0.8).
    y_prob = np.array(
        [0.0, 0.15, 0.2, 0.2, 0.35, 0.5, 0.5, 0.5, 0.65, 0.8, 0.8, 1.0],
        dtype=np.float64,
    )
    # Threshold 0.90 selects only the exact 1.0 row (y=0); 0.95 selects only 1.0;
    # test zero screen-positive rows separately below.
    thresholds = np.array([0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95], dtype=np.float64)

    res = decision_curve_analysis(y_true, y_prob, thresholds=thresholds)
    df = pd.DataFrame({"outcome": y_true, "risk": y_prob})
    dc_df = dcurves.dca(
        data=df,
        outcome="outcome",
        modelnames=["risk"],
        thresholds=thresholds.tolist(),
        nper=100,
    )
    dc_model, dc_all, dc_none, dc_nia = _extract_dcurves_arrays(dc_df, "risk", thresholds)

    np.testing.assert_allclose(res.net_benefit_model, dc_model, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res.net_benefit_all, dc_all, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res.net_benefit_none, dc_none, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res.net_interventions_avoided_per_100, dc_nia, atol=_ATOL, rtol=0.0)

    # Zero screen-positive case (max(y_prob) < max(threshold)).
    y_prob_capped = np.minimum(y_prob, 0.75)
    res_zero = decision_curve_analysis(y_true, y_prob_capped, thresholds=thresholds)
    df_zero = pd.DataFrame({"outcome": y_true, "risk": y_prob_capped})
    dc_zero = dcurves.dca(
        data=df_zero,
        outcome="outcome",
        modelnames=["risk"],
        thresholds=thresholds.tolist(),
        nper=100,
    )
    z_model, z_all, z_none, z_nia = _extract_dcurves_arrays(dc_zero, "risk", thresholds)

    assert res_zero.net_benefit_model[-1] == 0.0
    assert z_model[-1] == 0.0
    np.testing.assert_allclose(res_zero.net_benefit_model, z_model, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res_zero.net_benefit_all, z_all, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res_zero.net_benefit_none, z_none, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(
        res_zero.net_interventions_avoided_per_100, z_nia, atol=_ATOL, rtol=0.0
    )


def test_binary_dca_parity_randomized_cohort() -> None:
    """Binary DCA parity on a seeded synthetic cohort over default thresholds."""
    rng = np.random.default_rng(20261229)
    n = 200
    y_prob = np.clip(rng.beta(2.0, 3.0, size=n), 0.0, 1.0)
    y_true = (rng.random(n) < y_prob).astype(np.int64)

    res = decision_curve_analysis(y_true, y_prob)
    df = pd.DataFrame({"outcome": y_true, "risk": y_prob})
    dc_df = dcurves.dca(
        data=df,
        outcome="outcome",
        modelnames=["risk"],
        thresholds=res.thresholds.tolist(),
        nper=100,
    )
    dc_model, dc_all, dc_none, dc_nia = _extract_dcurves_arrays(dc_df, "risk", res.thresholds)

    np.testing.assert_allclose(res.net_benefit_model, dc_model, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res.net_benefit_all, dc_all, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res.net_benefit_none, dc_none, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res.net_interventions_avoided_per_100, dc_nia, atol=_ATOL, rtol=0.0)


def test_survival_dca_parity_right_censored_with_ties_and_zero_positive() -> None:
    """Survival DCA parity with censoring before horizon, tied times, and empty positives."""
    # Tied event times (1.0, 2.0, 4.0), event/censoring ties (1.0, 2.0, 4.0),
    # censoring before horizon=3.0, and high-risk rows followed past horizon=3.0
    # so every non-empty screen-positive subgroup has max(time) >= horizon_time.
    times = np.array(
        [1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.5, 6.0, 6.0, 7.0],
        dtype=np.float64,
    )
    events = np.array(
        [1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0],
        dtype=np.int64,
    )
    pred_risk = np.array(
        [
            0.85,
            0.70,
            0.50,
            0.60,
            0.85,
            0.40,
            0.50,
            0.70,
            0.30,
            0.85,
            0.25,
            0.50,
            0.20,
            0.15,
            0.40,
            0.10,
        ],
        dtype=np.float64,
    )
    horizon = 3.0
    # Include exact ties (0.25, 0.50, 0.70, 0.85) and zero screen-positive threshold (0.95).
    thresholds = np.array([0.10, 0.25, 0.40, 0.50, 0.70, 0.85, 0.95], dtype=np.float64)

    res = survival_decision_curve_analysis(
        times,
        events,
        pred_risk,
        horizon_time=horizon,
        thresholds=thresholds,
    )
    assert all(f.code != "subgroup_insufficient_horizon_followup" for f in res.findings)
    df = pd.DataFrame({"time": times, "event": events, "risk": pred_risk})
    dc_df = dcurves.dca(
        data=df,
        outcome="event",
        modelnames=["risk"],
        thresholds=thresholds.tolist(),
        time=horizon,
        time_to_outcome_col="time",
        nper=100,
    )
    dc_model, dc_all, dc_none, dc_nia = _extract_dcurves_arrays(dc_df, "risk", thresholds)

    assert res.net_benefit_model[-1] == 0.0
    assert dc_model[-1] == 0.0
    np.testing.assert_allclose(res.net_benefit_model, dc_model, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res.net_benefit_all, dc_all, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res.net_benefit_none, dc_none, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res.net_interventions_avoided_per_100, dc_nia, atol=_ATOL, rtol=0.0)


def test_survival_dca_parity_zero_censoring_matches_binary() -> None:
    """With no censoring before horizon, survival DCA matches binary DCA and ``dcurves``."""
    y_true = np.array([1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1], dtype=np.int64)
    # Events occur strictly before horizon=5.0; non-events survive past horizon=5.0.
    # Include one non-event at risk=0.92 so every non-empty screen-positive subgroup
    # has max(time) >= horizon=5.0 (avoiding dcurves' NaN short-timeline guard).
    times = np.where(y_true == 1, 2.0, 6.0).astype(np.float64)
    pred_risk = np.array(
        [0.9, 0.7, 0.6, 0.5, 0.5, 0.3, 0.8, 0.2, 0.4, 0.92, 0.35, 0.75],
        dtype=np.float64,
    )
    thresholds = np.array([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float64)

    res_surv = survival_decision_curve_analysis(
        times,
        y_true,
        pred_risk,
        horizon_time=5.0,
        thresholds=thresholds,
    )
    res_bin = decision_curve_analysis(y_true, pred_risk, thresholds=thresholds)
    df = pd.DataFrame({"time": times, "event": y_true, "risk": pred_risk})
    dc_surv = dcurves.dca(
        data=df,
        outcome="event",
        modelnames=["risk"],
        thresholds=thresholds.tolist(),
        time=5.0,
        time_to_outcome_col="time",
        nper=100,
    )
    dc_model, dc_all, dc_none, dc_nia = _extract_dcurves_arrays(dc_surv, "risk", thresholds)

    np.testing.assert_allclose(res_surv.net_benefit_model, res_bin.net_benefit_model, atol=_ATOL)
    np.testing.assert_allclose(res_surv.net_benefit_model, dc_model, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res_surv.net_benefit_all, dc_all, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res_surv.net_benefit_none, dc_none, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(
        res_surv.net_interventions_avoided_per_100, dc_nia, atol=_ATOL, rtol=0.0
    )


def test_survival_dca_subgroup_short_followup_convention_delta() -> None:
    """Document intentional delta when a screen-positive subgroup ends before ``horizon_time``."""
    # Rows with risk >= 0.80 all end at t=2.0 < horizon=4.0.
    times = np.array([1.0, 2.0, 2.0, 3.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)
    events = np.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=np.int64)
    pred_risk = np.array([0.85, 0.90, 0.50, 0.40, 0.30, 0.60, 0.20, 0.10], dtype=np.float64)
    thresholds = np.array([0.30, 0.50, 0.80], dtype=np.float64)
    horizon = 4.0

    res = survival_decision_curve_analysis(
        times,
        events,
        pred_risk,
        horizon_time=horizon,
        thresholds=thresholds,
    )
    assert any(f.code == "subgroup_insufficient_horizon_followup" for f in res.findings)

    df = pd.DataFrame({"time": times, "event": events, "risk": pred_risk})
    dc_df = dcurves.dca(
        data=df,
        outcome="event",
        modelnames=["risk"],
        thresholds=thresholds.tolist(),
        time=horizon,
        time_to_outcome_col="time",
        nper=100,
    )
    dc_model, dc_all, dc_none, dc_nia = _extract_dcurves_arrays(dc_df, "risk", thresholds)

    # Thresholds with full horizon follow-up (0.30, 0.50) agree to machine precision.
    np.testing.assert_allclose(res.net_benefit_model[:2], dc_model[:2], atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res.net_benefit_all, dc_all, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(res.net_benefit_none, dc_none, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(
        res.net_interventions_avoided_per_100[:2], dc_nia[:2], atol=_ATOL, rtol=0.0
    )

    # At threshold 0.80 (subgroup max(t)=2.0 < 4.0), dcurves emits NaN while PyNumbra
    # carries the right-continuous KM estimate flat (S=0.5 -> risk=0.5) and warns.
    assert np.isnan(dc_model[2])
    assert np.isnan(dc_nia[2])
    expected_tail_nb = (2.0 / 8.0) * (0.5 - 0.5 * (0.80 / 0.20))
    np.testing.assert_allclose(res.net_benefit_model[2], expected_tail_nb, atol=_ATOL, rtol=0.0)
