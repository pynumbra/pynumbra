# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json

import numpy as np
import pytest

from pynumbra.analysis import (
    CalibrationResult,
    ProbabilityRecalibrator,
    SelectiveClassificationPoint,
    SelectiveClassificationResult,
    calibration_metrics,
    fit_probability_recalibrator,
    selective_classification_curve,
)
from pynumbra.core._metrics import binary_predictive_entropy, logit, sigmoid
from pynumbra.errors import InputError


def _binary_nll(y: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> float:
    pc = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def test_tripod_calibration_well_calibrated_and_drift_findings() -> None:
    rng = np.random.default_rng(101)
    n = 4000
    eta = rng.normal(0.0, 1.5, size=n)
    p_true = sigmoid(eta)
    y = rng.binomial(1, p_true).astype(np.int64)

    res = calibration_metrics(p_true, y, n_bins=10)
    assert isinstance(res, CalibrationResult)
    assert res.observed_rate == pytest.approx(float(np.mean(y)))
    assert res.expected_rate == pytest.approx(float(np.mean(p_true)))
    assert res.oe_ratio == pytest.approx(1.0, abs=0.05)
    assert res.calibration_intercept == pytest.approx(0.0, abs=0.10)
    assert res.calibration_slope == pytest.approx(1.0, abs=0.10)
    assert res.converged is True
    assert res.findings == ()

    decoded = json.loads(json.dumps(res.to_dict(), allow_nan=False))
    assert decoded["converged"] is True
    assert decoded["oe_ratio"] == pytest.approx(res.oe_ratio)

    # Shifted mean triggers calibration_mean_drift.
    p_low = sigmoid(eta - 1.5)
    drift = calibration_metrics(p_low, y, n_bins=10)
    assert drift.oe_ratio > 1.25
    assert any(f.code == "calibration_mean_drift" for f in drift.findings)

    # Over-confident logits (2.5x true log-odds) have slope ~ 0.4 < 0.70.
    p_over = sigmoid(2.5 * eta)
    mis = calibration_metrics(p_over, y, n_bins=10)
    assert mis.calibration_slope < 0.70
    assert any(f.code == "calibration_slope_misaligned" for f in mis.findings)

    # Single-class cohort returns NaN intercept/slope serialized as null in strict JSON.
    single = calibration_metrics(np.array([0.2, 0.4, 0.6]), np.array([0, 0, 0]), n_bins=5)
    assert np.isnan(single.calibration_intercept)
    assert np.isnan(single.calibration_slope)
    single_json = json.loads(json.dumps(single.to_dict(), allow_nan=False))
    assert single_json["calibration_intercept"] is None
    assert single_json["calibration_slope"] is None


def test_fit_probability_recalibrator_intercept_platt_and_temperature() -> None:
    rng = np.random.default_rng(77)
    n_cal = 1500
    n_test = 1500
    eta_cal = rng.normal(0.0, 1.4, size=n_cal)
    y_cal = rng.binomial(1, sigmoid(eta_cal)).astype(np.int64)
    eta_test = rng.normal(0.0, 1.4, size=n_test)
    y_test = rng.binomial(1, sigmoid(eta_test)).astype(np.int64)

    # Intercept shift only: exact mean matching on the calibration split.
    p_cal_shift = sigmoid(eta_cal - 1.2)
    p_test_shift = sigmoid(eta_test - 1.2)
    recal_int = fit_probability_recalibrator(p_cal_shift, y_cal, method="intercept")
    assert isinstance(recal_int, ProbabilityRecalibrator)
    assert recal_int.method == "intercept"
    assert recal_int.intercept == pytest.approx(1.2, abs=0.15)
    assert recal_int.slope == 1.0
    p_cal_adj = recal_int.transform(p_cal_shift)
    assert float(np.mean(p_cal_adj)) == pytest.approx(float(np.mean(y_cal)), abs=1e-7)
    assert _binary_nll(y_test, recal_int.transform(p_test_shift)) < _binary_nll(
        y_test, p_test_shift
    )

    # Over-confident shifted logits: Platt reduces held-out NLL substantially.
    p_cal_platt = sigmoid(2.5 * eta_cal - 1.0)
    p_test_platt = sigmoid(2.5 * eta_test - 1.0)
    recal_platt = fit_probability_recalibrator(p_cal_platt, y_cal, method="platt")
    assert recal_platt.slope == pytest.approx(0.4, abs=0.08)
    assert _binary_nll(y_test, recal_platt.transform(p_test_platt)) < _binary_nll(
        y_test, p_test_platt
    )

    # Over-confident centered logits: temperature scaling recovers T ~ 2.5 and reduces NLL.
    p_cal_temp = sigmoid(2.5 * eta_cal)
    p_test_temp = sigmoid(2.5 * eta_test)
    recal_temp = fit_probability_recalibrator(p_cal_temp, y_cal, method="temperature")
    assert recal_temp.temperature == pytest.approx(2.5, abs=0.35)
    assert _binary_nll(y_test, recal_temp.transform(p_test_temp)) < _binary_nll(y_test, p_test_temp)

    decoded = json.loads(json.dumps(recal_platt.to_dict(), allow_nan=False))
    assert decoded["method"] == "platt"
    assert decoded["n_fit_samples"] == n_cal

    # Validation guards.
    with pytest.raises(InputError, match="Unsupported recalibration method"):
        fit_probability_recalibrator(p_cal_shift, y_cal, method="isotonic")  # type: ignore[arg-type]
    with pytest.raises(InputError, match="Both classes"):
        fit_probability_recalibrator(np.array([0.2, 0.8]), np.array([1, 1]))
    with pytest.raises(InputError, match="in \\[0, 1\\]"):
        fit_probability_recalibrator(np.array([-0.1, 0.8]), np.array([0, 1]))
    with pytest.raises(InputError, match="eps"):
        fit_probability_recalibrator(np.array([0.2, 0.8]), np.array([0, 1]), eps=0.5)
    with pytest.raises(InputError, match="strictly positive"):
        ProbabilityRecalibrator(
            method="temperature",
            intercept=0.0,
            slope=1.0,
            temperature=0.0,
            n_fit_samples=10,
            n_fit_positive=5,
        )


def test_selective_classification_curve_triage_and_findings() -> None:
    # Informative uncertainty: low-entropy cases are correct, high-entropy cases err.
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1], dtype=np.int64)
    p = np.array([0.05, 0.08, 0.06, 0.04, 0.96, 0.94, 0.92, 0.95, 0.55, 0.45], dtype=np.float64)
    res = selective_classification_curve(
        y, p, uncertainties=None, threshold=0.5, coverages=(0.4, 0.8, 1.0)
    )
    assert isinstance(res, SelectiveClassificationResult)
    assert isinstance(res.points[0], SelectiveClassificationPoint)
    assert res.points[0].selective_error == pytest.approx(0.0)
    assert res.points[-1].selective_error == pytest.approx(0.2)
    assert res.points[0].accuracy == pytest.approx(1.0)
    assert res.points[0].npv == pytest.approx(1.0)
    assert res.points[0].deferred_positive_rate is not None
    assert res.points[-1].deferred_positive_rate is None
    assert res.aurc < 0.15
    assert res.findings == ()
    # Sanity check binary_predictive_entropy peaks at p=0.5.
    ent = binary_predictive_entropy(np.array([0.05, 0.5, 0.95]))
    assert ent[1] > ent[0]

    decoded = json.loads(json.dumps(res.to_dict(), allow_nan=False))
    assert len(decoded["points"]) == 3

    # Rule-out-only: at partial coverage all retained predictions are negative (PPV is None).
    y_ro = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    p_ro = np.array([0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.55, 0.60, 0.65, 0.70])
    ro_res = selective_classification_curve(y_ro, p_ro, threshold=0.5, coverages=(0.4, 1.0))
    assert ro_res.points[0].ppv is None
    assert ro_res.points[0].npv == pytest.approx(1.0)
    assert any(f.code == "selective_abstention_rule_out_only" for f in ro_res.findings)

    # Uninformative uncertainty: lowest-coverage errors are worse than full coverage.
    y_bad = np.array([1, 1, 0, 0], dtype=np.int64)
    p_bad = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    u_bad = np.array([0.01, 0.02, 0.90, 0.95], dtype=np.float64)
    bad_res = selective_classification_curve(
        y_bad, p_bad, uncertainties=u_bad, threshold=0.5, coverages=(0.5, 1.0)
    )
    assert bad_res.points[0].selective_error == pytest.approx(1.0)
    assert bad_res.points[-1].selective_error == pytest.approx(0.5)
    assert any(f.code == "selective_abstention_uninformative" for f in bad_res.findings)

    # Validation guards.
    with pytest.raises(InputError, match="threshold"):
        selective_classification_curve(y, p, threshold=1.0)
    with pytest.raises(InputError, match="coverages"):
        selective_classification_curve(y, p, coverages=())
    with pytest.raises(InputError, match="coverages"):
        selective_classification_curve(y, p, coverages=(1.2,))
    with pytest.raises(InputError, match="uncertainties"):
        selective_classification_curve(y, p, uncertainties=np.array([0.1]))
    with pytest.raises(InputError, match="length"):
        selective_classification_curve(y[:-1], p)

    # Also verify logit helper round-trip.
    arr = np.array([0.2, 0.5, 0.8], dtype=np.float64)
    np.testing.assert_allclose(sigmoid(logit(arr)), arr, atol=1e-12)
