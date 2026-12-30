# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

import pynumbra
import pynumbra.evaluation as evaluation
import pynumbra.evaluation.survival as survival_module
from pynumbra import (
    SiteSurvivalResult,
    SiteSurvivalSummary,
    SurvivalCalibrationBin,
    SurvivalCalibrationResult,
    SurvivalDecisionCurveResult,
    SurvivalRecalibrationMethod,
    SurvivalRecalibrator,
    apply_survival_recalibrator,
    decision_curve_analysis,
    evaluate_horizon_survival_calibration,
    evaluate_site_survival,
    evaluate_survival,
    fit_survival_recalibrator,
    survival_decision_curve_analysis,
)
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.evaluation.external import _bootstrap_c_index_ci
from pynumbra.evaluation.survival import (
    _cloglog_terms,
    _fit_cloglog_slope,
    _fit_cloglog_slope_once,
    _ipcw_horizon_weights,
    _solve_cloglog_intercept,
    compute_harrell_c_index,
    compute_ipcw_auroc_at_horizon,
    compute_ipcw_brier_at_horizon,
    compute_kaplan_meier_censoring_jumps,
    compute_survival_oe_ratio,
)


def _weibull_cohort(
    n: int,
    alpha: float,
    beta: float,
    seed: int,
    *,
    tau: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate exponential PH event times with independent right censoring."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    u = rng.uniform(1e-6, 1.0 - 1e-6, size=n)
    event_times = -np.log(u) / np.exp(alpha + beta * x)
    censor_times = rng.uniform(0.4, 5.0, size=n)
    times = np.minimum(event_times, censor_times)
    events = event_times <= censor_times
    true_survival = np.exp(-np.exp(alpha + beta * x) * tau)
    return times, events, x, true_survival


def _raw_survival(
    x: np.ndarray,
    *,
    source_alpha: float = -1.0,
    source_beta: float = 0.8,
    tau: float = 1.0,
) -> np.ndarray:
    return np.exp(-np.exp(source_alpha + source_beta * x) * tau)


def _recalibrator_kwargs(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "method": "intercept",
        "horizon_time": 1.0,
        "intercept": 0.0,
        "slope": 1.0,
        "clip_eps": 1e-6,
        "n_fit_samples": 10,
        "n_fit_events": 4,
        "n_fit_events_by_horizon": 2,
        "n_fit_censored_before_horizon": 1,
        "observed_event_probability": 0.25,
        "converged": True,
        "l2_penalty": 0.0,
        "input_source": "risk_scores",
    }
    kwargs.update(overrides)
    return kwargs


def test_track_b_public_exports_and_survival_recalibrator_properties() -> None:
    exported = (
        "SurvivalRecalibrator",
        "SurvivalRecalibrationMethod",
        "SurvivalCalibrationBin",
        "SurvivalCalibrationResult",
        "fit_survival_recalibrator",
        "apply_survival_recalibrator",
        "evaluate_horizon_survival_calibration",
        "SiteSurvivalSummary",
        "SiteSurvivalResult",
        "evaluate_site_survival",
        "SurvivalDecisionCurveResult",
        "survival_decision_curve_analysis",
    )
    for name in exported:
        assert hasattr(pynumbra, name)
        assert hasattr(evaluation, name)
        assert name in pynumbra.__all__
        assert name in evaluation.__all__
    assert SurvivalRecalibrationMethod is not None

    recalibrator = SurvivalRecalibrator(**_recalibrator_kwargs(method="slope_intercept", slope=0.5))
    assert recalibrator.alpha == 0.0
    assert recalibrator.baseline_log_cumulative_hazard == 0.0
    assert recalibrator.calibration_intercept == 0.0
    assert recalibrator.calibration_slope == 0.5
    decoded = json.loads(json.dumps(recalibrator.to_dict(), allow_nan=False))
    assert decoded["method"] == "slope_intercept"
    assert decoded["slope"] == 0.5
    assert decoded["input_source"] == "risk_scores"
    with pytest.raises(AttributeError):
        recalibrator.__setattr__("intercept", 2.0)


def test_fit_and_apply_intercept_recalibrator_matches_km_risk() -> None:
    times = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    events = np.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=int)
    scores = np.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    recalibrator = fit_survival_recalibrator(
        times,
        events,
        scores,
        horizon_time=4.5,
        method="intercept",
    )
    assert recalibrator.method == "intercept"
    assert recalibrator.slope == 1.0
    assert recalibrator.l2_penalty == 0.0
    assert recalibrator.converged is True
    assert recalibrator.n_fit_samples == 8
    assert recalibrator.n_fit_events == 4
    assert recalibrator.n_fit_events_by_horizon == 3
    assert recalibrator.n_fit_censored_before_horizon == 1
    assert 0.0 < recalibrator.observed_event_probability < 1.0
    assert math.isfinite(recalibrator.intercept)
    json.dumps(recalibrator.to_dict(), allow_nan=False)

    calibrated = apply_survival_recalibrator(recalibrator, scores)
    assert calibrated.shape == scores.shape
    assert np.all(np.isfinite(calibrated))
    assert np.all(calibrated > 0.0)
    assert np.all(calibrated < 1.0)
    assert np.all(np.diff(calibrated) < 0.0)
    mean_fit_event_risk = float(np.mean(1.0 - calibrated))
    assert mean_fit_event_risk == pytest.approx(recalibrator.observed_event_probability, abs=1e-10)

    held_out = np.array([0.25, -0.25, 2.0])
    forward = apply_survival_recalibrator(recalibrator, held_out)
    reverse = apply_survival_recalibrator(recalibrator, held_out[::-1])
    assert np.allclose(forward[::-1], reverse, atol=1e-15)

    predicted = np.linspace(0.1, 0.9, scores.size)
    pred_recalibrator = fit_survival_recalibrator(
        times,
        events,
        scores,
        horizon_time=4.5,
        predicted_survival=predicted,
    )
    pred_applied = apply_survival_recalibrator(
        pred_recalibrator, scores, predicted_survival=predicted
    )
    assert pred_applied.shape == predicted.shape
    assert np.all((pred_applied > 0.0) & (pred_applied < 1.0))


def test_external_ph_shift_recalibration_improves_oe_brier_and_preserves_c_index() -> None:
    tau = 1.0
    cal_times, cal_events, cal_x, _ = _weibull_cohort(500, 0.3, 0.4, seed=21, tau=tau)
    test_times, test_events, test_x, _ = _weibull_cohort(500, 0.3, 0.4, seed=22, tau=tau)
    raw_pred_test = _raw_survival(test_x, tau=tau)
    raw = evaluate_horizon_survival_calibration(
        test_times, test_events, raw_pred_test, horizon_time=tau, n_bins=5
    )
    assert raw.oe_ratio is not None
    assert raw.oe_ratio > 1.4
    assert raw.ipcw_brier_score is not None
    assert any(f.code == "survival_miscalibration_oe" for f in raw.findings)

    fitted = fit_survival_recalibrator(
        cal_times,
        cal_events,
        cal_x,
        horizon_time=tau,
        method="slope_intercept",
    )
    assert fitted.method == "slope_intercept"
    assert fitted.converged is True
    assert fitted.l2_penalty in (1e-8, 1e-4, 1e-2)
    assert 0.15 < fitted.slope < 0.8
    assert math.isfinite(fitted.intercept)
    calibrated_survival = apply_survival_recalibrator(fitted, test_x)
    assert np.all((calibrated_survival > 0.0) & (calibrated_survival < 1.0))
    calibrated = evaluate_horizon_survival_calibration(
        test_times, test_events, calibrated_survival, horizon_time=tau, n_bins=5
    )
    assert calibrated.oe_ratio is not None
    assert 0.8 <= calibrated.oe_ratio <= 1.25
    assert calibrated.ipcw_brier_score is not None
    assert calibrated.ipcw_brier_score < raw.ipcw_brier_score * 0.75
    assert abs(calibrated.oe_ratio - 1.0) < abs(raw.oe_ratio - 1.0)

    _, raw_c = compute_harrell_c_index(test_times, test_events, 1.0 - raw_pred_test)
    _, calibrated_c = compute_harrell_c_index(test_times, test_events, 1.0 - calibrated_survival)
    assert raw_c is not None
    assert calibrated_c is not None
    assert raw_c == pytest.approx(calibrated_c, abs=1e-12)

    intercept_only = fit_survival_recalibrator(
        cal_times,
        cal_events,
        cal_x,
        horizon_time=tau,
        method="intercept",
    )
    intercept_survival = apply_survival_recalibrator(intercept_only, test_x)
    intercept_cal = evaluate_horizon_survival_calibration(
        test_times, test_events, intercept_survival, horizon_time=tau, n_bins=5
    )
    assert intercept_only.slope == 1.0
    assert intercept_only.l2_penalty == 0.0
    assert intercept_cal.ipcw_brier_score is not None
    assert intercept_cal.ipcw_brier_score < raw.ipcw_brier_score
    assert intercept_cal.oe_ratio is not None
    assert abs(intercept_cal.oe_ratio - 1.0) < abs(raw.oe_ratio - 1.0)

    raw_pred_cal = _raw_survival(cal_x, tau=tau)
    pred_fitted = fit_survival_recalibrator(
        cal_times,
        cal_events,
        cal_x,
        horizon_time=tau,
        predicted_survival=raw_pred_cal,
        method="slope_intercept",
    )
    pred_calibrated = apply_survival_recalibrator(
        pred_fitted, test_x, predicted_survival=raw_pred_test
    )
    pred_cal = evaluate_horizon_survival_calibration(
        test_times, test_events, pred_calibrated, horizon_time=tau, n_bins=5
    )
    assert pred_cal.ipcw_brier_score is not None
    assert pred_cal.ipcw_brier_score < raw.ipcw_brier_score * 0.8

    pred_intercept = fit_survival_recalibrator(
        cal_times,
        cal_events,
        cal_x,
        horizon_time=tau,
        predicted_survival=raw_pred_cal,
        method="intercept",
    )
    pred_intercept_applied = apply_survival_recalibrator(
        pred_intercept, test_x, predicted_survival=raw_pred_test
    )
    assert np.all((pred_intercept_applied > 0.0) & (pred_intercept_applied < 1.0))


@pytest.mark.parametrize(
    ("overrides", "exc_type"),
    [
        ({"method": "bad"}, InputError),
        ({"method": "bad", "slope": np.nan}, InputError),
        ({"horizon_time": 0.0}, ContractViolationError),
        ({"horizon_time": True}, ContractViolationError),
        ({"horizon_time": float("nan")}, ContractViolationError),
        ({"clip_eps": 0.0}, InputError),
        ({"clip_eps": 0.5}, InputError),
        ({"clip_eps": True}, InputError),
        ({"clip_eps": "1e-6"}, InputError),
        ({"clip_eps": float("nan")}, InputError),
        ({"intercept": float("nan")}, InputError),
        ({"intercept": float("inf")}, InputError),
        ({"slope": 0.0}, InputError),
        ({"slope": -1.0}, InputError),
        ({"slope": float("nan")}, InputError),
        ({"method": "intercept", "slope": 2.0}, InputError),
        ({"l2_penalty": -1e-3}, InputError),
        ({"l2_penalty": float("nan")}, InputError),
        ({"n_fit_samples": 1}, InputError),
        ({"observed_event_probability": -0.1}, InputError),
        ({"observed_event_probability": 1.1}, InputError),
        ({"input_source": "other"}, InputError),
    ],
)
def test_survival_recalibrator_validation(
    overrides: dict[str, object], exc_type: type[Exception]
) -> None:
    with pytest.raises(exc_type):
        SurvivalRecalibrator(**_recalibrator_kwargs(**overrides))


def test_survival_recalibrator_fit_and_apply_validation() -> None:
    times = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    events = np.array([1, 0, 1, 1, 0, 0])
    scores = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])

    with pytest.raises(InputError):
        fit_survival_recalibrator(
            times,
            events,
            scores,
            horizon_time=3.5,
            method="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(ContractViolationError):
        fit_survival_recalibrator(times, events, scores, horizon_time=0.0)
    with pytest.raises(InputError):
        fit_survival_recalibrator(times, events, scores, horizon_time=3.5, clip_eps=0.9)
    with pytest.raises(InputError):
        fit_survival_recalibrator(
            times, events, scores, horizon_time=3.5, predicted_survival=[0.5, 0.5]
        )

    invalid_cohorts: list[tuple[list[float], list[float], list[float], float]] = [
        ([1.0, 2.0], [1.0], [0.1, 0.2], 1.5),
        ([1.0, 2.0, 3.0], [1.0, 0.5, 0.0], [0.1, 0.2, 0.3], 1.5),
        ([2.0, 3.0, 4.0], [1.0, 0.0, 0.0], [0.1, 0.2, 0.3], 1.0),
        ([0.5, 0.8, 0.9], [1.0, 1.0, 1.0], [0.1, 0.2, 0.3], 1.0),
        ([1.0, 2.0, 3.0], [1.0, 1.0, 0.0], [0.1, 0.2, 0.3], -0.5),
    ]
    for local_times, local_events, local_scores, horizon in invalid_cohorts:
        with pytest.raises((InputError, ContractViolationError)):
            fit_survival_recalibrator(local_times, local_events, local_scores, horizon_time=horizon)

    with pytest.raises(ContractViolationError):
        fit_survival_recalibrator(
            [1.0, 2.0, 3.0, 4.0],
            [1, 1, 0, 0],
            [True, False, True, False],
            horizon_time=2.5,
        )
    with pytest.raises(InputError):
        fit_survival_recalibrator(
            [1.0, 2.0, 3.0, 4.0],
            [1, 1, 0, 0],
            [0.1, float("nan"), 0.3, 0.4],
            horizon_time=2.5,
        )
    with pytest.raises(InputError):
        fit_survival_recalibrator(
            [1.0, 2.0, 3.0, 4.0],
            [1, 1, 0, 0],
            [0.1, 0.2],
            horizon_time=2.5,
        )
    with pytest.raises(InputError):
        fit_survival_recalibrator(
            [1.0, 2.0, 3.0, 4.0],
            [1, 1, 0, 0],
            [1.0, 1.0, 1.0, 1.0],
            horizon_time=2.5,
            method="slope_intercept",
        )
    with pytest.raises(InputError):
        fit_survival_recalibrator(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [1, 1, 1, 0, 0, 0],
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            horizon_time=5.5,
            method="slope_intercept",
        )

    fitted = fit_survival_recalibrator(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [1, 0, 1, 0, 0, 0],
        [1.5, 1.0, 0.5, 0.0, -0.5, -1.0],
        horizon_time=3.5,
        method="slope_intercept",
    )
    with pytest.raises(ContractViolationError):
        apply_survival_recalibrator(None, scores)  # type: ignore[arg-type]
    with pytest.raises(InputError):
        apply_survival_recalibrator(fitted, [])
    with pytest.raises(InputError):
        apply_survival_recalibrator(fitted, [0.1, float("inf")])
    with pytest.raises(ContractViolationError):
        apply_survival_recalibrator(fitted, [True, False])
    with pytest.raises(InputError):
        apply_survival_recalibrator(fitted, scores, predicted_survival=[0.5, 0.5, 0.5])
    with pytest.raises(ContractViolationError):
        apply_survival_recalibrator(fitted, scores, predicted_survival=[True] * scores.size)
    with pytest.raises(InputError):
        apply_survival_recalibrator(fitted, scores, predicted_survival=[1.2] * scores.size)

    clipped_high = SurvivalRecalibrator(**_recalibrator_kwargs(intercept=1000.0))
    clipped_low = SurvivalRecalibrator(**_recalibrator_kwargs(intercept=-1000.0))
    high_out = apply_survival_recalibrator(clipped_high, [0.0])
    low_out = apply_survival_recalibrator(clipped_low, [0.0])
    assert high_out[0] == pytest.approx(1e-6)
    assert low_out[0] == pytest.approx(1.0 - 1e-6)


def test_evaluate_horizon_survival_calibration_known_answer_censored() -> None:
    times = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    events = np.array([1, 0, 1, 0, 1, 0])
    predicted = np.array([0.9, 0.8, 0.7, 0.5, 0.4, 0.3])
    result = evaluate_horizon_survival_calibration(
        times, events, predicted, horizon_time=4.5, n_bins=3
    )
    assert result.n_samples == 6
    assert result.n_events == 3
    assert result.n_events_by_horizon == 2
    assert result.n_censored_before_horizon == 2
    assert result.censoring_fraction_before_horizon == pytest.approx(2.0 / 6.0)
    assert result.horizon_time == 4.5
    assert result.observed_event_probability == pytest.approx(0.375)
    assert result.mean_predicted_event_probability == pytest.approx(0.4)
    assert result.oe_ratio == pytest.approx(0.375 / 0.4)
    assert result.calibration_in_the_large == pytest.approx(-0.025)
    assert result.calibration_difference == pytest.approx(-0.025)
    assert result.calibration_intercept is not None
    assert math.isfinite(result.calibration_intercept)
    assert result.calibration_slope is not None
    assert result.ipcw_brier_score == pytest.approx(0.5027083333333332)
    assert result.n_bins == 3
    assert len(result.bins) == 3
    assert [b.n_samples for b in result.bins] == [2, 2, 2]
    assert [b.n_events_by_horizon for b in result.bins] == [1, 1, 0]
    assert [b.mean_predicted_event_probability for b in result.bins] == pytest.approx(
        [0.15, 0.4, 0.65]
    )
    assert [b.km_observed_event_probability for b in result.bins] == pytest.approx([0.5, 0.5, 0.0])
    codes = {f.code for f in result.findings}
    assert "survival_calibration_slope_extreme" in codes
    assert "high_censoring_before_horizon" in codes
    assert "survival_miscalibration_oe" not in codes
    decoded = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert decoded["n_samples"] == 6
    assert len(decoded["bins"]) == 3
    assert decoded["bins"][0]["n_samples"] == 2


def test_horizon_calibration_degenerate_targets_empty_bins_and_findings() -> None:
    censored_only = evaluate_horizon_survival_calibration(
        [1.0, 2.0, 3.0],
        [0, 0, 0],
        [0.8, 0.8, 0.8],
        horizon_time=2.0,
        n_bins=3,
    )
    assert censored_only.observed_event_probability == pytest.approx(0.0)
    assert censored_only.mean_predicted_event_probability == pytest.approx(0.2)
    assert censored_only.oe_ratio == pytest.approx(0.0)
    assert censored_only.calibration_intercept is None
    assert censored_only.calibration_slope is None
    codes = {f.code for f in censored_only.findings}
    assert "survival_miscalibration_oe" in codes
    assert "high_censoring_before_horizon" in codes

    all_events = evaluate_horizon_survival_calibration(
        [0.5, 0.8],
        [1, 1],
        [0.5, 0.5],
        horizon_time=1.0,
        n_bins=4,
    )
    assert all_events.observed_event_probability == pytest.approx(1.0)
    assert all_events.oe_ratio == pytest.approx(2.0)
    assert all_events.calibration_intercept is None
    assert all_events.calibration_slope is None
    assert len(all_events.bins) == 4
    assert [b.n_samples for b in all_events.bins] == [1, 1, 0, 0]
    assert all_events.bins[2].mean_predicted_event_probability is None
    assert all_events.bins[2].km_observed_event_probability is None
    assert any(f.code == "survival_miscalibration_oe" for f in all_events.findings)
    decoded = json.loads(json.dumps(all_events.to_dict(), allow_nan=False))
    assert decoded["bins"][2]["mean_predicted_event_probability"] is None

    high_censoring = evaluate_horizon_survival_calibration(
        [1.0, 0.5, 0.7, 3.0, 4.0, 5.0],
        [1, 0, 0, 1, 0, 0],
        [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
        horizon_time=2.5,
        n_bins=3,
    )
    high_codes = {f.code for f in high_censoring.findings}
    assert "high_censoring_before_horizon" in high_codes
    assert "survival_calibration_slope_extreme" in high_codes

    high_oe = evaluate_horizon_survival_calibration(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [0.99] * 8,
        horizon_time=4.5,
    )
    assert high_oe.oe_ratio is not None
    assert high_oe.oe_ratio > 1.25
    assert any(f.code == "survival_miscalibration_oe" for f in high_oe.findings)
    assert high_oe.calibration_slope is None
    json.dumps(high_oe.to_dict(), allow_nan=False)


def test_horizon_calibration_numpy_n_bins_and_input_validation() -> None:
    times = [1.0, 2.0, 3.0, 4.0]
    events = [1, 0, 1, 0]
    predicted = [0.8, 0.6, 0.5, 0.3]
    numpy_bins = evaluate_horizon_survival_calibration(
        times,
        events,
        predicted,
        horizon_time=2.5,
        n_bins=np.int64(2),  # type: ignore[arg-type]
    )
    assert numpy_bins.n_bins == 2
    assert len(numpy_bins.bins) == 2

    for bad_bins in (True, 2.5, "3", 0, -1):
        with pytest.raises(InputError):
            evaluate_horizon_survival_calibration(
                times,
                events,
                predicted,
                horizon_time=2.5,
                n_bins=bad_bins,  # type: ignore[arg-type]
            )
    for bad_horizon in (0.0, -1.0, float("nan"), "2.5", True):
        with pytest.raises(ContractViolationError):
            evaluate_horizon_survival_calibration(
                times,
                events,
                predicted,
                horizon_time=bad_horizon,  # type: ignore[arg-type]
            )
    prediction_errors: list[tuple[object, type[Exception]]] = [
        ([0.8, 0.6], InputError),
        ([[0.8, 0.6, 0.5, 0.3]], InputError),
        ([True, False, True, False], ContractViolationError),
        (["0.8", "0.6", "0.5", "0.3"], ContractViolationError),
        ([0.8, 0.6, float("nan"), 0.3], InputError),
        ([0.8, 0.6, -0.1, 0.3], InputError),
        ([0.8, 0.6, 0.5, 1.1], InputError),
    ]
    for bad_pred, exc_type in prediction_errors:
        with pytest.raises(exc_type):
            evaluate_horizon_survival_calibration(
                times,
                events,
                bad_pred,  # type: ignore[arg-type]
                horizon_time=2.5,
            )

    cohort_errors: list[tuple[object, object, type[Exception]]] = [
        ([], [], InputError),
        ([[1.0, 2.0]], [1.0, 0.0], ContractViolationError),
        ([1.0, 2.0], [1.0], InputError),
        ([True, False], [1, 0], ContractViolationError),
        (["a", "b"], [1, 0], ContractViolationError),
        ([1.0, -2.0], [1, 0], InputError),
        ([1.0, float("inf")], [1, 0], InputError),
        ([1.0, 2.0], [1, 0.5], InputError),
    ]
    for bad_times, bad_events, exc_type in cohort_errors:
        with pytest.raises(exc_type):
            evaluate_horizon_survival_calibration(
                bad_times,  # type: ignore[arg-type]
                bad_events,  # type: ignore[arg-type]
                [0.8, 0.2],
                horizon_time=1.5,
            )


def test_calibration_serialization_maps_nonfinite_values_to_none() -> None:
    bin_with_nonfinite = SurvivalCalibrationBin(
        bin_index=0,
        n_samples=2,
        n_events_by_horizon=1,
        mean_predicted_event_probability=float("nan"),
        km_observed_event_probability=float("inf"),
    )
    decoded_bin = json.loads(json.dumps(bin_with_nonfinite.to_dict(), allow_nan=False))
    assert decoded_bin["mean_predicted_event_probability"] is None
    assert decoded_bin["km_observed_event_probability"] is None

    result = SurvivalCalibrationResult(
        n_samples=2,
        n_events=1,
        n_events_by_horizon=1,
        n_censored_before_horizon=0,
        censoring_fraction_before_horizon=0.0,
        horizon_time=1.0,
        observed_event_probability=0.5,
        mean_predicted_event_probability=0.4,
        oe_ratio=float("inf"),
        calibration_in_the_large=float("nan"),
        calibration_intercept=None,
        calibration_slope=-float("inf"),
        ipcw_brier_score=float("nan"),
        n_bins=1,
        bins=(bin_with_nonfinite,),
    )
    decoded = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert decoded["oe_ratio"] is None
    assert decoded["calibration_in_the_large"] is None
    assert decoded["calibration_intercept"] is None
    assert decoded["calibration_slope"] is None
    assert decoded["ipcw_brier_score"] is None
    assert math.isnan(result.calibration_difference)


def _simpson_survival_cohort() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_a = np.linspace(-1.0, 1.0, 30)
    x_b = np.linspace(-1.0, 1.0, 30)
    x_c = np.linspace(-1.0, 1.0, 10)
    times_a = 2.0 - 0.8 * x_a
    times_b = 6.0 - 0.8 * x_b
    events_a = np.ones_like(x_a, dtype=int)
    events_b = np.ones_like(x_b, dtype=int)
    times_c = np.where(np.arange(10) >= 8, 3.0, 9.0)
    events_c = np.where(np.arange(10) >= 8, 1, 0)
    times = np.concatenate([times_a, times_b, times_c])
    events = np.concatenate([events_a, events_b, events_c])
    risks = np.concatenate([x_a - 3.0, x_b + 3.0, x_c])
    sites = np.array(["SiteA"] * 30 + ["SiteB"] * 30 + ["SiteC"] * 10)
    patient_ids = np.array([f"PAT_{index // 2}" for index in range(times.size)])
    return times, events, risks, sites, patient_ids


def test_evaluate_site_survival_simpson_shift_sparse_site_and_determinism() -> None:
    times, events, risks, sites, patient_ids = _simpson_survival_cohort()
    result = evaluate_site_survival(
        times,
        events,
        risks,
        sites,
        patient_ids=patient_ids,
        n_bootstrap=10,
        seed=11,
        simpson_gap_threshold=0.05,
        event_rate_spread_threshold=0.15,
        min_site_events=5,
    )
    assert isinstance(result, SiteSurvivalResult)
    assert result.n_samples == 70
    assert result.n_events == 62
    assert result.event_rate == pytest.approx(62.0 / 70.0)
    assert result.n_sites == 3
    assert result.horizon_time is None
    assert result.pooled_c_index is not None
    assert result.weighted_within_site_c_index is not None
    assert result.pooled_vs_within_site_gap is not None
    assert result.simpson_gap == result.pooled_vs_within_site_gap
    assert result.pooled_vs_within_site_gap >= 0.05
    assert result.weighted_within_site_c_index == pytest.approx(1.0)
    assert result.worst_site_c_index == pytest.approx(1.0)
    assert result.event_rate_spread == pytest.approx(0.8)
    assert result.pooled_c_index_ci is not None
    assert result.pooled_c_index_ci_low is not None
    assert result.pooled_c_index_ci_high is not None
    assert result.pooled_c_index_ci == (
        result.pooled_c_index_ci_low,
        result.pooled_c_index_ci_high,
    )
    assert result.pooled_c_index_ci_low <= result.pooled_c_index_ci_high
    assert result.pooled_ipcw_auroc is None
    assert result.pooled_ipcw_brier_score is None
    assert result.pooled_oe_ratio is None
    assert result.pooled_observed_event_probability is None

    assert [summary.site_id for summary in result.site_summaries] == [
        "SiteA",
        "SiteB",
        "SiteC",
    ]
    by_site = {summary.site_id: summary for summary in result.site_summaries}
    assert isinstance(by_site["SiteC"], SiteSurvivalSummary)
    assert by_site["SiteA"].n_events == 30
    assert by_site["SiteA"].event_rate == pytest.approx(1.0)
    assert by_site["SiteB"].event_rate == pytest.approx(1.0)
    assert by_site["SiteC"].n_events == 2
    assert by_site["SiteC"].event_rate == pytest.approx(0.2)
    assert by_site["SiteC"].c_index == pytest.approx(1.0)
    assert by_site["SiteA"].c_index_ci is not None
    assert by_site["SiteA"].c_index_ci == (
        by_site["SiteA"].c_index_ci_low,
        by_site["SiteA"].c_index_ci_high,
    )
    codes = [f.code for f in result.findings]
    assert "pooled_site_simpson_shift" in codes
    assert "site_event_rate_heterogeneity" in codes
    assert codes.count("sparse_event_site") == 1
    assert "SiteC" in next(f.message for f in result.findings if f.code == "sparse_event_site")

    decoded = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert decoded["n_sites"] == 3
    assert [row["site_id"] for row in decoded["site_summaries"]] == [
        "SiteA",
        "SiteB",
        "SiteC",
    ]
    repeated = evaluate_site_survival(
        times,
        events,
        risks,
        sites,
        patient_ids=patient_ids,
        n_bootstrap=10,
        seed=11,
        simpson_gap_threshold=0.05,
        event_rate_spread_threshold=0.15,
        min_site_events=5,
    )
    assert json.dumps(repeated.to_dict(), allow_nan=False) == json.dumps(
        result.to_dict(), allow_nan=False
    )


def _site_horizon_cohort() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    n_per_site = 70
    x_a = rng.normal(size=n_per_site)
    x_b = rng.normal(size=n_per_site)
    u_a = rng.uniform(1e-6, 1.0 - 1e-6, size=n_per_site)
    u_b = rng.uniform(1e-6, 1.0 - 1e-6, size=n_per_site)
    event_a = -np.log(u_a) / np.exp(-0.8 + 0.7 * x_a)
    event_b = -np.log(u_b) / np.exp(-0.6 + 0.7 * x_b)
    censor_a = rng.uniform(2.0, 4.0, size=n_per_site)
    censor_b = rng.uniform(2.0, 4.0, size=n_per_site)
    times = np.concatenate([np.minimum(event_a, censor_a), np.minimum(event_b, censor_b)])
    events = np.concatenate([event_a <= censor_a, event_b <= censor_b]).astype(int)
    risks = np.concatenate([x_a, x_b])
    predicted = np.concatenate(
        [
            np.exp(-np.exp(-0.8 + 0.7 * x_a) * 0.8),
            np.exp(-np.exp(-0.6 + 0.7 * x_b) * 0.8),
        ]
    )
    sites = np.array(["SiteA"] * n_per_site + ["SiteB"] * n_per_site)
    return times, events, risks, sites, predicted


def test_evaluate_site_survival_horizon_metrics_aliases_and_no_predicted_paths() -> None:
    times, events, risks, sites, predicted = _site_horizon_cohort()
    result = evaluate_site_survival(
        times,
        events,
        risks,
        sites,
        predicted_survival=predicted,
        horizon_time=0.8,
        n_bootstrap=10,
        seed=7,
        simpson_gap_threshold=2.0,
        event_rate_spread_threshold=1.0,
        min_site_events=0,
    )
    assert result.horizon_time == 0.8
    assert result.findings == ()
    assert result.pooled_ipcw_auroc is not None
    assert 0.0 <= result.pooled_ipcw_auroc <= 1.0
    assert result.pooled_ipcw_auroc_at_horizon == result.pooled_ipcw_auroc
    assert result.pooled_ipcw_brier_score is not None
    assert 0.0 <= result.pooled_ipcw_brier_score <= 1.0
    assert result.pooled_ipcw_brier_at_horizon == result.pooled_ipcw_brier_score
    assert result.pooled_oe_ratio is not None
    assert result.pooled_oe_ratio_at_horizon == result.pooled_oe_ratio
    assert result.pooled_observed_event_probability is not None
    assert result.pooled_mean_predicted_event_probability is not None
    for summary in result.site_summaries:
        assert summary.ipcw_auroc is not None
        assert summary.ipcw_brier_score is not None
        assert summary.oe_ratio is not None
        assert summary.observed_event_probability is not None
        assert summary.mean_predicted_event_probability is not None
        assert summary.ipcw_auroc_at_horizon == summary.ipcw_auroc
        assert summary.ipcw_brier_at_horizon == summary.ipcw_brier_score
        assert summary.oe_ratio_at_horizon == summary.oe_ratio
        assert summary.c_index_ci is not None
    decoded = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert decoded["horizon_time"] == 0.8
    assert all(row["ipcw_auroc"] is not None for row in decoded["site_summaries"])

    no_predictions = evaluate_site_survival(
        times,
        events,
        risks,
        sites,
        horizon_time=0.8,
        n_bootstrap=10,
        seed=7,
        simpson_gap_threshold=2.0,
        event_rate_spread_threshold=1.0,
        min_site_events=0,
    )
    assert no_predictions.pooled_ipcw_auroc is not None
    assert no_predictions.pooled_ipcw_brier_score is None
    assert no_predictions.pooled_oe_ratio is None
    assert no_predictions.pooled_observed_event_probability is not None
    assert no_predictions.pooled_mean_predicted_event_probability is None
    assert all(summary.ipcw_brier_score is None for summary in no_predictions.site_summaries)
    assert all(summary.oe_ratio is None for summary in no_predictions.site_summaries)
    json.dumps(no_predictions.to_dict(), allow_nan=False)


def test_evaluate_site_survival_all_censored_and_numpy_scalar_thresholds() -> None:
    result = evaluate_site_survival(
        [1.0, 2.0, 3.0, 4.0],
        [0, 0, 0, 0],
        [1.0, 2.0, 3.0, 4.0],
        ["SiteA", "SiteA", "SiteB", "SiteB"],
        n_bootstrap=10,
        seed=0,
        min_site_events=0,
    )
    assert result.n_events == 0
    assert result.pooled_c_index is None
    assert result.pooled_c_index_ci_low is None
    assert result.pooled_c_index_ci_high is None
    assert result.pooled_c_index_ci is None
    assert result.weighted_within_site_c_index is None
    assert result.worst_site_c_index is None
    assert result.pooled_vs_within_site_gap is None
    assert result.event_rate_spread == pytest.approx(0.0)
    assert all(summary.c_index is None for summary in result.site_summaries)
    assert all(summary.c_index_ci is None for summary in result.site_summaries)
    assert all(summary.ipcw_auroc_at_horizon is None for summary in result.site_summaries)
    assert all(summary.ipcw_brier_at_horizon is None for summary in result.site_summaries)
    assert all(summary.oe_ratio_at_horizon is None for summary in result.site_summaries)
    json.dumps(result.to_dict(), allow_nan=False)

    scalar_result = evaluate_site_survival(
        [1.0, 2.0, 3.0, 4.0],
        [1, 0, 1, 0],
        [0.9, 0.2, 0.8, 0.1],
        ["SiteA", "SiteA", "SiteB", "SiteB"],
        n_bootstrap=10,
        ci_level=np.float64(0.9),
        seed=0,
        simpson_gap_threshold=np.float64(0.05),
        event_rate_spread_threshold=np.float64(0.2),
        min_site_events=np.int64(1),  # type: ignore[arg-type]
    )
    assert scalar_result.n_sites == 2
    assert scalar_result.findings == ()


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"n_bootstrap": True}, ContractViolationError),
        ({"n_bootstrap": 9}, ContractViolationError),
        ({"n_bootstrap": 10.0}, ContractViolationError),
        ({"seed": True}, ContractViolationError),
        ({"seed": -1}, ContractViolationError),
        ({"seed": 1.0}, ContractViolationError),
        ({"ci_level": True}, ContractViolationError),
        ({"ci_level": "0.9"}, ContractViolationError),
        ({"ci_level": float("nan")}, ContractViolationError),
        ({"ci_level": 0.0}, ContractViolationError),
        ({"ci_level": 1.0}, ContractViolationError),
        ({"simpson_gap_threshold": True}, InputError),
        ({"simpson_gap_threshold": "0.1"}, InputError),
        ({"simpson_gap_threshold": -0.1}, InputError),
        ({"simpson_gap_threshold": float("nan")}, InputError),
        ({"event_rate_spread_threshold": True}, InputError),
        ({"event_rate_spread_threshold": "0.1"}, InputError),
        ({"event_rate_spread_threshold": -0.1}, InputError),
        ({"event_rate_spread_threshold": float("nan")}, InputError),
        ({"min_site_events": True}, InputError),
        ({"min_site_events": 2.5}, InputError),
        ({"min_site_events": -1}, InputError),
    ],
)
def test_evaluate_site_survival_scalar_validation(
    kwargs: dict[str, object], exc_type: type[Exception]
) -> None:
    base: dict[str, object] = {"n_bootstrap": 10, "seed": 0}
    base.update(kwargs)
    with pytest.raises(exc_type):
        evaluate_site_survival(
            [1.0, 2.0, 3.0, 4.0],
            [1, 0, 1, 0],
            [0.9, 0.2, 0.8, 0.1],
            ["SiteA", "SiteA", "SiteB", "SiteB"],
            **base,  # type: ignore[arg-type]
        )


def test_evaluate_site_survival_input_validation() -> None:
    times = [1.0, 2.0, 3.0, 4.0]
    events = [1, 0, 1, 0]
    risks = [0.9, 0.2, 0.8, 0.1]
    sites = ["SiteA", "SiteA", "SiteB", "SiteB"]

    with pytest.raises(InputError):
        evaluate_site_survival(
            times,
            events,
            [0.1, float("nan"), 0.3, 0.4],
            sites,
            n_bootstrap=10,
        )
    with pytest.raises(InputError):
        evaluate_site_survival(times, events, risks, ["SiteA", "SiteB"], n_bootstrap=10)
    with pytest.raises(InputError):
        evaluate_site_survival(
            times,
            events,
            risks,
            [["SiteA", "SiteA", "SiteB", "SiteB"]],  # type: ignore[arg-type]
            n_bootstrap=10,
        )
    for bad_sites in (
        ["SiteA", " ", "SiteB", "SiteB"],
        ["SiteA", None, "SiteB", "SiteB"],
        ["SiteA", "SiteA", "SiteA", "SiteA"],
    ):
        with pytest.raises(InputError):
            evaluate_site_survival(times, events, risks, bad_sites, n_bootstrap=10)
    with pytest.raises(InputError):
        evaluate_site_survival(
            times, events, risks, sites, patient_ids=["PAT_1", "PAT_2"], n_bootstrap=10
        )
    with pytest.raises(InputError):
        evaluate_site_survival(
            times,
            events,
            risks,
            sites,
            patient_ids=["PAT_1", "", "PAT_2", "PAT_3"],
            n_bootstrap=10,
        )
    with pytest.raises(InputError):
        evaluate_site_survival(
            times, events, risks, sites, predicted_survival=[0.8, 0.7, 0.6, 0.5], n_bootstrap=10
        )
    with pytest.raises(ContractViolationError):
        evaluate_site_survival(times, events, risks, sites, horizon_time=0.0, n_bootstrap=10)
    with pytest.raises(InputError):
        evaluate_site_survival(
            times,
            events,
            risks,
            sites,
            predicted_survival=[0.8, 0.7],
            horizon_time=2.5,
            n_bootstrap=10,
        )
    with pytest.raises(InputError):
        evaluate_site_survival(
            times,
            events,
            risks,
            sites,
            predicted_survival=[0.8, 0.7, 0.6, 1.2],
            horizon_time=2.5,
            n_bootstrap=10,
        )


def test_site_survival_serialization_and_aliases_with_nonfinite_values() -> None:
    times, events, risks, sites, patient_ids = _simpson_survival_cohort()
    result = evaluate_site_survival(
        times,
        events,
        risks,
        sites,
        patient_ids=patient_ids,
        horizon_time=3.5,
        predicted_survival=np.linspace(0.9, 0.1, times.size),
        n_bootstrap=10,
        seed=3,
        simpson_gap_threshold=0.05,
        event_rate_spread_threshold=0.15,
        min_site_events=5,
    )
    replaced = replace(
        result,
        pooled_c_index=float("nan"),
        pooled_c_index_ci_low=float("inf"),
        pooled_c_index_ci_high=-float("inf"),
        pooled_oe_ratio=float("nan"),
        pooled_observed_event_probability=float("nan"),
        pooled_mean_predicted_event_probability=float("inf"),
    )
    decoded = json.loads(json.dumps(replaced.to_dict(), allow_nan=False))
    assert decoded["pooled_c_index"] is None
    assert decoded["pooled_c_index_ci_low"] is None
    assert decoded["pooled_c_index_ci_high"] is None
    assert decoded["pooled_oe_ratio"] is None
    assert decoded["pooled_observed_event_probability"] is None
    assert decoded["pooled_mean_predicted_event_probability"] is None
    assert replaced.simpson_gap == replaced.pooled_vs_within_site_gap
    no_ci = replace(result, pooled_c_index_ci_low=None, pooled_c_index_ci_high=None)
    assert no_ci.pooled_c_index_ci is None
    json.dumps(no_ci.to_dict(), allow_nan=False)

    summary = replace(
        result.site_summaries[0],
        event_rate=float("nan"),
        c_index=float("inf"),
        c_index_ci_low=float("nan"),
        c_index_ci_high=float("inf"),
        ipcw_auroc=float("nan"),
        ipcw_brier_score=float("inf"),
        oe_ratio=float("nan"),
        observed_event_probability=float("nan"),
        mean_predicted_event_probability=float("inf"),
    )
    decoded_summary = json.loads(json.dumps(summary.to_dict(), allow_nan=False))
    for key in (
        "event_rate",
        "c_index",
        "c_index_ci_low",
        "c_index_ci_high",
        "ipcw_auroc",
        "ipcw_brier_score",
        "oe_ratio",
        "observed_event_probability",
        "mean_predicted_event_probability",
    ):
        assert decoded_summary[key] is None
    assert summary.c_index_ci is not None
    ipcw_auroc = summary.ipcw_auroc_at_horizon
    assert ipcw_auroc is not None
    assert math.isnan(ipcw_auroc)
    ipcw_brier = summary.ipcw_brier_at_horizon
    assert ipcw_brier is not None
    assert math.isinf(ipcw_brier)
    oe_ratio = summary.oe_ratio_at_horizon
    assert oe_ratio is not None
    assert math.isnan(oe_ratio)
    no_ci_summary = replace(summary, c_index_ci_low=None, c_index_ci_high=None)
    assert no_ci_summary.c_index_ci is None
    json.dumps(no_ci_summary.to_dict(), allow_nan=False)

    minimal_summary = SiteSurvivalSummary(
        site_id="SiteA",
        n_samples=2,
        n_events=1,
        event_rate=0.5,
        c_index=0.5,
        c_index_ci_low=None,
        c_index_ci_high=None,
    )
    assert minimal_summary.c_index_ci is None
    json.dumps(minimal_summary.to_dict(), allow_nan=False)


def test_survival_decision_curve_zero_censoring_parity_with_binary_dca() -> None:
    rng = np.random.default_rng(12)
    n_samples = 120
    risk = rng.uniform(0.02, 0.98, size=n_samples)
    binary_labels = (rng.uniform(size=n_samples) < risk).astype(int)
    times = np.where(binary_labels == 1, 1.5, 3.5)
    events = np.ones(n_samples, dtype=int)
    thresholds = np.linspace(0.05, 0.95, 19)
    survival_result = survival_decision_curve_analysis(
        times, events, risk, horizon_time=2.5, thresholds=thresholds
    )
    binary_result = decision_curve_analysis(binary_labels, risk, thresholds=thresholds)
    assert isinstance(survival_result, SurvivalDecisionCurveResult)
    assert survival_result.n_samples == n_samples
    assert survival_result.n_events == n_samples
    assert survival_result.horizon_time == 2.5
    assert survival_result.censoring_fraction_before_horizon == 0.0
    assert survival_result.observed_event_probability == pytest.approx(float(binary_labels.mean()))
    assert np.allclose(
        survival_result.net_benefit_model,
        binary_result.net_benefit_model,
        atol=1e-12,
    )
    assert np.allclose(
        survival_result.net_benefit_all,
        binary_result.net_benefit_all,
        atol=1e-12,
    )
    assert np.allclose(
        survival_result.net_benefit_none,
        binary_result.net_benefit_none,
        atol=1e-12,
    )
    assert np.allclose(
        survival_result.net_interventions_avoided_per_100,
        binary_result.net_interventions_avoided_per_100,
        atol=1e-10,
    )
    assert survival_result.findings == ()
    assert survival_result.positive_threshold_range is not None
    low, high = survival_result.positive_threshold_range
    assert low <= high
    json.dumps(survival_result.to_dict(), allow_nan=False)
    with pytest.raises(ValueError, match="read-only"):
        survival_result.net_benefit_model[0] = 99.0

    default_thresholds = survival_decision_curve_analysis(times, events, risk, horizon_time=2.5)
    assert default_thresholds.thresholds.shape == (19,)
    assert default_thresholds.thresholds[0] == pytest.approx(0.05)
    assert default_thresholds.thresholds[-1] == pytest.approx(0.95)
    assert np.allclose(default_thresholds.thresholds, thresholds)
    json.dumps(default_thresholds.to_dict(), allow_nan=False)


def test_survival_decision_curve_censored_known_answer() -> None:
    times = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    events = [1, 0, 1, 0, 1, 0]
    risk = [0.9, 0.8, 0.7, 0.4, 0.3, 0.2]
    result = survival_decision_curve_analysis(
        times, events, risk, horizon_time=4.5, thresholds=[0.5, 0.75]
    )
    assert result.n_samples == 6
    assert result.n_events == 3
    assert result.observed_event_probability == pytest.approx(0.375)
    assert result.censoring_fraction_before_horizon == pytest.approx(2.0 / 6.0)
    assert result.net_benefit_model == pytest.approx([0.5, -1.0 / 3.0])
    assert result.net_benefit_all == pytest.approx([-0.25, -1.5])
    assert result.net_benefit_none == pytest.approx([0.0, 0.0])
    assert result.net_interventions_avoided_per_100 == pytest.approx(
        [75.0, 100.0 * (7.0 / 6.0) / 3.0]
    )
    assert result.positive_threshold_range == (0.5, 0.5)
    assert result.positive_threshold_min == 0.5
    assert result.positive_threshold_max == 0.5
    assert {f.code for f in result.findings} == {
        "high_censoring_before_horizon",
        "subgroup_insufficient_horizon_followup",
    }
    decoded = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert decoded["net_benefit_model"] == pytest.approx([0.5, -1.0 / 3.0])


def test_survival_decision_curve_failure_warnings_and_none_range() -> None:
    fails_none = survival_decision_curve_analysis(
        [1.0, 2.0, 3.0, 4.0],
        [1, 1, 0, 0],
        [0.1, 0.1, 0.1, 0.1],
        horizon_time=2.5,
        thresholds=[0.9],
    )
    assert fails_none.net_benefit_model[0] == pytest.approx(0.0)
    assert fails_none.net_benefit_all[0] == pytest.approx(-4.0)
    assert fails_none.positive_threshold_range is None
    assert fails_none.positive_threshold_min is None
    assert fails_none.positive_threshold_max is None
    assert {f.code for f in fails_none.findings} == {"model_fails_to_beat_treat_none"}

    fails_all = survival_decision_curve_analysis(
        [1.0, 2.0, 3.0, 4.0],
        [1, 1, 0, 0],
        [0.9, 0.1, 0.9, 0.1],
        horizon_time=2.5,
        thresholds=[0.05],
    )
    assert fails_all.net_benefit_model == pytest.approx(fails_all.net_benefit_all)
    assert fails_all.positive_threshold_range == (0.05, 0.05)
    assert {f.code for f in fails_all.findings} == {"model_fails_to_beat_treat_all"}

    fails_both = survival_decision_curve_analysis(
        [1.0, 2.0, 3.0, 4.0],
        [1, 1, 0, 0],
        [0.1, 0.1, 0.1, 0.1],
        horizon_time=2.5,
        thresholds=[0.5],
    )
    assert {f.code for f in fails_both.findings} == {
        "model_fails_to_beat_treat_none",
        "model_fails_to_beat_treat_all",
    }


def test_survival_numeric_validators_reject_strings_and_objects() -> None:
    times = [1.0, 2.0, 3.0, 4.0]
    events = [1, 1, 0, 0]
    scores = [0.5, 0.4, 0.3, 0.2]
    object_array = np.array([object() for _ in range(4)], dtype=object)
    with pytest.raises(ContractViolationError):
        fit_survival_recalibrator(
            times,
            events,
            ["0.5", "0.4", "0.3", "0.2"],  # type: ignore[arg-type]
            horizon_time=2.5,
        )
    with pytest.raises(ContractViolationError):
        fit_survival_recalibrator(
            times,
            events,
            object_array,
            horizon_time=2.5,  # type: ignore[arg-type]
        )
    with pytest.raises(ContractViolationError):
        evaluate_horizon_survival_calibration(
            times,
            events,
            object_array,
            horizon_time=2.5,  # type: ignore[arg-type]
        )
    with pytest.raises(ContractViolationError):
        survival_decision_curve_analysis(
            times,
            events,
            object_array,
            horizon_time=2.5,  # type: ignore[arg-type]
        )
    with pytest.raises(ContractViolationError):
        survival_decision_curve_analysis(
            times,
            events,
            scores,
            horizon_time=2.5,
            thresholds=object_array,  # type: ignore[arg-type]
        )


def test_survival_helper_edge_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    assert compute_survival_oe_ratio(0.2, 0.0) is None
    assert compute_survival_oe_ratio(0.2, float("inf")) is None
    assert compute_survival_oe_ratio(float("nan"), 0.2) is None
    assert compute_survival_oe_ratio(0.4, 0.2) == pytest.approx(2.0)

    assert _solve_cloglog_intercept(np.array([], dtype=np.float64), 0.2) is None
    assert _solve_cloglog_intercept(np.array([0.0]), 1.0) is None
    extreme_target = _solve_cloglog_intercept(np.array([0.0, 1000.0]), 1.0 - 1e-16)
    assert extreme_target is not None
    hazard, event_prob, first_event, info_event = _cloglog_terms(np.array([-1000.0, 0.0, 1000.0]))
    assert hazard.shape == event_prob.shape == first_event.shape == info_event.shape

    assert (
        _fit_cloglog_slope_once(
            np.array([0.0, 1.0]),
            np.array([0.0, 1.0]),
            np.array([1.0, 0.0]),
            l2_penalty=0.0,
        )
        is None
    )
    zero_iteration = _fit_cloglog_slope_once(
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
        np.ones(2),
        l2_penalty=1e-8,
        max_iter=0,
    )
    assert zero_iteration is not None

    def nonconverging_once(*args: object, **kwargs: object) -> tuple[float, float, bool]:
        return 0.0, 1.0, False

    monkeypatch.setattr(survival_module, "_fit_cloglog_slope_once", nonconverging_once)
    assert _fit_cloglog_slope(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.ones(2)) is None

    def zero_censoring_survival(*args: object, **kwargs: object) -> float:
        return 0.0

    monkeypatch.setattr(survival_module, "_eval_censoring_survival", zero_censoring_survival)
    with pytest.raises(InputError):
        _ipcw_horizon_weights(np.array([1.0, 2.0]), np.array([True, False]), 1.5)

    def nan_censoring_survival(*args: object, **kwargs: object) -> float:
        return float("nan")

    monkeypatch.setattr(survival_module, "_eval_censoring_survival", nan_censoring_survival)
    with pytest.raises(InputError):
        _ipcw_horizon_weights(np.array([1.0, 2.0]), np.array([True, False]), 1.5)
    monkeypatch.undo()

    sample_times = np.array([1.0, 3.0])
    sample_events = np.array([True, False])
    sample_risks = np.array([2.0, 1.0])
    assert (
        compute_ipcw_auroc_at_horizon(
            sample_times,
            sample_events,
            sample_risks,
            2.0,
            np.array([2.0]),
            np.array([0.0]),
        )
        is None
    )
    assert (
        compute_ipcw_auroc_at_horizon(
            sample_times,
            sample_events,
            sample_risks,
            2.0,
            np.array([0.5, 2.0]),
            np.array([0.0, 1.0]),
        )
        is None
    )
    assert (
        compute_ipcw_auroc_at_horizon(
            sample_times,
            sample_events,
            sample_risks,
            2.0,
            np.array([2.0]),
            np.array([float("nan")]),
        )
        is None
    )

    empty_calibration = evaluate_horizon_survival_calibration(
        [1.0, 2.0, 3.0],
        [0, 0, 0],
        [0.8, 0.7, 0.6],
        horizon_time=5.0,
        n_bins=2,
    )
    assert empty_calibration.calibration_slope is None
    assert empty_calibration.observed_event_probability == pytest.approx(0.0)
    assert empty_calibration.oe_ratio is None
    assert empty_calibration.ipcw_brier_score is None
    assert "survival_miscalibration_oe" not in {f.code for f in empty_calibration.findings}
    json.dumps(empty_calibration.to_dict(), allow_nan=False)

    monkeypatch.setattr(survival_module, "_solve_cloglog_intercept", lambda *a, **k: None)
    with pytest.raises(InputError):
        fit_survival_recalibrator(
            [1.0, 2.0, 3.0, 4.0],
            [1, 1, 0, 0],
            [0.1, 0.2, 0.3, 0.4],
            horizon_time=2.5,
        )
    monkeypatch.setattr(survival_module, "_fit_cloglog_slope", lambda *a, **k: None)
    with pytest.raises(InputError):
        fit_survival_recalibrator(
            [1.0, 2.0, 3.0, 4.0],
            [1, 1, 0, 0],
            [0.1, 0.2, 0.3, 0.4],
            horizon_time=2.5,
            method="slope_intercept",
        )

    def failing_weights(*args: object, **kwargs: object) -> tuple[object, ...]:
        raise InputError("forced IPCW failure")

    monkeypatch.setattr(survival_module, "_ipcw_horizon_weights", failing_weights)
    fallback_calibration = evaluate_horizon_survival_calibration(
        [1.0, 2.0, 3.0, 4.0],
        [1, 1, 0, 0],
        [0.8, 0.6, 0.5, 0.4],
        horizon_time=2.5,
        n_bins=2,
    )
    assert fallback_calibration.calibration_slope is None

    assert _bootstrap_c_index_ci(
        np.array([], dtype=np.float64),
        np.array([], dtype=np.bool_),
        np.array([], dtype=np.float64),
        [],
        n_bootstrap=10,
        ci_level=0.95,
        seed=0,
    ) == (None, None)
    assert _bootstrap_c_index_ci(
        np.array([1.0, 1.0]),
        np.array([True, True]),
        np.array([1.0, 2.0]),
        ["PAT", "PAT"],
        n_bootstrap=10,
        ci_level=0.95,
        seed=0,
    ) == (None, None)


def test_survival_decision_curve_input_validation() -> None:
    times = [1.0, 2.0, 3.0, 4.0]
    events = [1, 1, 0, 0]
    risk = [0.8, 0.2, 0.7, 0.1]

    for bad_horizon in (0.0, -1.0, float("nan"), "2.5", True):
        with pytest.raises(ContractViolationError):
            survival_decision_curve_analysis(
                times,
                events,
                risk,
                horizon_time=bad_horizon,  # type: ignore[arg-type]
            )
    prediction_errors: list[tuple[object, type[Exception]]] = [
        ([0.8, 0.2], InputError),
        ([[0.8, 0.2, 0.7, 0.1]], InputError),
        ([True, False, True, False], ContractViolationError),
        (["0.8", "0.2", "0.7", "0.1"], ContractViolationError),
        ([0.8, 0.2, float("nan"), 0.1], InputError),
        ([0.8, 0.2, 0.7, 1.1], InputError),
    ]
    for bad_pred, exc_type in prediction_errors:
        with pytest.raises(exc_type):
            survival_decision_curve_analysis(
                times,
                events,
                bad_pred,  # type: ignore[arg-type]
                horizon_time=2.5,
            )
    threshold_errors: list[tuple[object, type[Exception]]] = [
        (0.5, ContractViolationError),
        ([], ContractViolationError),
        ([[0.2, 0.5]], ContractViolationError),
        ([True, False], ContractViolationError),
        (["0.2", "0.5"], ContractViolationError),
        ([0.0, 0.5], ContractViolationError),
        ([0.2, 1.0], ContractViolationError),
        ([0.2, float("nan")], ContractViolationError),
    ]
    for bad_thresholds, exc_type in threshold_errors:
        with pytest.raises(exc_type):
            survival_decision_curve_analysis(
                times,
                events,
                risk,
                horizon_time=2.5,
                thresholds=bad_thresholds,  # type: ignore[arg-type]
            )
    with pytest.raises(InputError):
        survival_decision_curve_analysis(
            [1.0, 2.0, 3.0, 4.0],
            [1, 0.5, 0, 0],
            risk,
            horizon_time=2.5,
        )
    with pytest.raises(InputError):
        survival_decision_curve_analysis(
            [1.0, -2.0],
            [1, 0],
            [0.8, 0.2],
            horizon_time=2.5,
        )


def test_ipcw_brier_and_horizon_calibration_return_none_without_known_outcomes() -> None:
    times = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    events = np.array([False, False, False], dtype=np.bool_)
    probs = np.array([0.8, 0.7, 0.6], dtype=np.float64)
    cens_times, g_vals = compute_kaplan_meier_censoring_jumps(times, events)
    assert compute_ipcw_brier_at_horizon(times, events, probs, 5.0, cens_times, g_vals) is None

    exact_times = np.array([1.0, 2.0], dtype=np.float64)
    exact_events = np.array([False, False], dtype=np.bool_)
    exact_cens, exact_g = compute_kaplan_meier_censoring_jumps(exact_times, exact_events)
    assert (
        compute_ipcw_brier_at_horizon(
            exact_times,
            exact_events,
            np.array([0.8, 0.7], dtype=np.float64),
            2.0,
            exact_cens,
            exact_g,
        )
        is None
    )

    calibration = evaluate_horizon_survival_calibration(
        times, events, probs, horizon_time=5.0, n_bins=2
    )
    assert calibration.observed_event_probability == pytest.approx(0.0)
    assert calibration.oe_ratio is None
    assert calibration.ipcw_brier_score is None
    assert "survival_miscalibration_oe" not in {f.code for f in calibration.findings}
    decoded = json.loads(json.dumps(calibration.to_dict(), allow_nan=False))
    assert decoded["oe_ratio"] is None
    assert decoded["ipcw_brier_score"] is None

    survival = evaluate_survival(
        [1.0, 2.0, 3.0],
        [0, 0, 0],
        [0.9, 0.8, 0.7],
        survival_probs_by_horizon={5.0: [0.8, 0.7, 0.6]},
    )
    assert survival.ipcw_brier_by_horizon[5.0] is None
    warning = next(
        finding for finding in survival.findings if finding.code == "ipcw_horizon_beyond_support"
    )
    assert "no known horizon outcome" in warning.message
    json.dumps(survival.to_dict(), allow_nan=False)


def test_evaluate_site_survival_zero_known_outcomes_and_site_followup_warning() -> None:
    times = [0.5, 0.8, 1.0, 1.0, 3.0, 3.5]
    events = [0, 0, 0, 1, 1, 0]
    risks = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    sites = ["SiteA", "SiteA", "SiteA", "SiteB", "SiteB", "SiteB"]
    predicted = [0.7, 0.6, 0.5, 0.7, 0.6, 0.5]
    result = evaluate_site_survival(
        times,
        events,
        risks,
        sites,
        patient_ids=["PAT_1", "PAT_2", "PAT_3", "PAT_4", "PAT_4", "PAT_5"],
        predicted_survival=predicted,
        horizon_time=2.5,
        n_bootstrap=10,
        seed=1,
        min_site_events=0,
    )
    site_a = next(summary for summary in result.site_summaries if summary.site_id == "SiteA")
    assert site_a.ipcw_auroc is None
    assert site_a.ipcw_brier_score is None
    assert site_a.oe_ratio is None
    warnings = [
        finding
        for finding in result.findings
        if finding.code == "site_insufficient_horizon_followup"
    ]
    assert len(warnings) == 1
    assert "SiteA" in warnings[0].message
    assert "2.5" in warnings[0].message
    assert "PAT_" not in warnings[0].message
    payload = json.dumps(result.to_dict(), allow_nan=False)
    assert "PAT_" not in payload
    decoded_a = next(
        row for row in json.loads(payload)["site_summaries"] if row["site_id"] == "SiteA"
    )
    assert decoded_a["ipcw_auroc"] is None
    assert decoded_a["ipcw_brier_score"] is None
    assert decoded_a["oe_ratio"] is None

    without_predictions = evaluate_site_survival(
        times,
        events,
        risks,
        sites,
        horizon_time=2.5,
        n_bootstrap=10,
        seed=1,
        min_site_events=0,
    )
    site_a_no_pred = next(
        summary for summary in without_predictions.site_summaries if summary.site_id == "SiteA"
    )
    assert site_a_no_pred.ipcw_auroc is None
    assert site_a_no_pred.ipcw_brier_score is None
    assert site_a_no_pred.oe_ratio is None
    assert "site_insufficient_horizon_followup" in {
        finding.code for finding in without_predictions.findings
    }


def test_evaluate_site_survival_early_events_still_warns_on_short_followup() -> None:
    result = evaluate_site_survival(
        [0.5, 0.8, 1.0, 3.0, 4.0],
        [1, 1, 1, 1, 0],
        [0.9, 0.8, 0.7, 0.6, 0.5],
        ["SiteA", "SiteA", "SiteB", "SiteB", "SiteB"],
        horizon_time=2.5,
        n_bootstrap=10,
        seed=2,
        min_site_events=0,
    )
    warnings = [
        finding
        for finding in result.findings
        if finding.code == "site_insufficient_horizon_followup"
    ]
    assert len(warnings) == 1
    assert "SiteA" in warnings[0].message
    site_a = next(summary for summary in result.site_summaries if summary.site_id == "SiteA")
    assert site_a.n_events == 2
    assert site_a.ipcw_auroc is None


def test_survival_decision_curve_warns_on_short_followup_screen_positive_subgroup() -> None:
    result = survival_decision_curve_analysis(
        [0.5, 0.8, 1.0, 3.0, 3.2, 3.5, 4.0, 4.2],
        [0, 0, 1, 1, 1, 1, 1, 1],
        [0.95, 0.95, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        horizon_time=2.0,
        thresholds=[0.5, 0.9],
    )
    assert result.censoring_fraction_before_horizon == pytest.approx(0.25)
    codes = [finding.code for finding in result.findings]
    assert "high_censoring_before_horizon" not in codes
    warnings = [
        finding
        for finding in result.findings
        if finding.code == "subgroup_insufficient_horizon_followup"
    ]
    assert len(warnings) == 1
    assert "at 2 evaluated threshold(s)" in warnings[0].message
    json.dumps(result.to_dict(), allow_nan=False)


def test_recalibrator_input_source_guard() -> None:
    times = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    events = [1, 0, 1, 1, 0, 0]
    scores = [1.5, 1.0, 0.5, 0.0, -0.5, -1.0]
    probs = np.linspace(0.2, 0.8, 6)
    risk_fit = fit_survival_recalibrator(times, events, scores, horizon_time=3.5)
    pred_fit = fit_survival_recalibrator(
        times, events, scores, horizon_time=3.5, predicted_survival=probs
    )
    assert risk_fit.input_source == "risk_scores"
    assert pred_fit.input_source == "predicted_survival"
    assert json.loads(json.dumps(risk_fit.to_dict(), allow_nan=False))["input_source"] == (
        "risk_scores"
    )
    assert json.loads(json.dumps(pred_fit.to_dict(), allow_nan=False))["input_source"] == (
        "predicted_survival"
    )
    with pytest.raises(ContractViolationError):
        apply_survival_recalibrator(pred_fit, scores)
    with pytest.raises(ContractViolationError):
        apply_survival_recalibrator(risk_fit, scores, predicted_survival=probs)
    both_fit = fit_survival_recalibrator(
        times, events, scores, horizon_time=3.5, predicted_survival=probs
    )
    assert both_fit.input_source == "predicted_survival"
    applied = apply_survival_recalibrator(both_fit, scores, predicted_survival=probs)
    assert applied.shape == probs.shape


def test_evaluate_site_survival_cross_site_patient_overlap_guard() -> None:
    times = [1.0, 2.0, 3.0, 4.0, 1.5, 2.5, 3.5, 4.5]
    events = [1, 0, 1, 1, 1, 1, 0, 1]
    risks = [0.9, 0.7, 0.5, 0.2, 0.8, 0.6, 0.4, 0.1]
    sites = ["SiteA", "SiteA", "SiteA", "SiteA", "SiteB", "SiteB", "SiteB", "SiteB"]
    pids = ["LEAK_PAT_99", "P2", "P3", "P4", "LEAK_PAT_99", "P5", "P6", "P7"]

    with pytest.raises(ContractViolationError, match="overlap") as exc_info:
        evaluate_site_survival(times, events, risks, sites, patient_ids=pids, n_bootstrap=10)
    assert "LEAK_PAT_99" not in str(exc_info.value)

    res = evaluate_site_survival(
        times,
        events,
        risks,
        sites,
        patient_ids=pids,
        allow_patient_overlap=True,
        n_bootstrap=10,
        seed=3,
    )
    overlap_findings = [f for f in res.findings if f.code == "cross_site_patient_overlap"]
    assert len(overlap_findings) == 1
    assert overlap_findings[0].severity == "error"
    assert "1 patient(s)" in overlap_findings[0].message
    assert "1 site pair(s)" in overlap_findings[0].message
    assert "LEAK_PAT_99" not in overlap_findings[0].message

    with pytest.raises(ContractViolationError, match="allow_patient_overlap"):
        evaluate_site_survival(
            times,
            events,
            risks,
            sites,
            patient_ids=pids,
            allow_patient_overlap=1,  # type: ignore[arg-type]
            n_bootstrap=10,
        )
