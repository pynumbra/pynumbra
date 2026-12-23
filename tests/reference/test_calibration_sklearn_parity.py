# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from pynumbra.analysis import calibration_metrics, fit_probability_recalibrator
from pynumbra.core._metrics import logit, sigmoid

linear_model = pytest.importorskip("sklearn.linear_model")
pytestmark = pytest.mark.reference


def test_sklearn_logistic_regression_parity_for_slope_and_platt() -> None:
    rng = np.random.default_rng(2026)
    n = 1500
    eta_true = rng.normal(0.0, 1.3, size=n)
    y = rng.binomial(1, sigmoid(eta_true)).astype(np.int64)
    # Apply known miscalibration: over-confident slope (1/0.65) and negative offset (-0.7).
    probs = sigmoid(eta_true / 0.65 - 0.7)
    x_logit = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))

    clf = linear_model.LogisticRegression(C=1e8, solver="lbfgs", tol=1e-10, max_iter=1000)
    clf.fit(x_logit[:, None], y)
    sk_intercept = float(clf.intercept_[0])
    sk_slope = float(clf.coef_[0, 0])
    sk_probs = clf.predict_proba(x_logit[:, None])[:, 1]

    cal = calibration_metrics(probs, y, n_bins=10, eps=1e-6)
    assert cal.converged is True
    assert cal.calibration_slope == pytest.approx(sk_slope, abs=1e-4)

    recal = fit_probability_recalibrator(probs, y, method="platt", eps=1e-6)
    assert recal.intercept == pytest.approx(sk_intercept, abs=1e-4)
    assert recal.slope == pytest.approx(sk_slope, abs=1e-4)
    np.testing.assert_allclose(recal.transform(probs), sk_probs, atol=1e-5)
