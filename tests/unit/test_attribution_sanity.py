# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json

import numpy as np
import pytest

from pynumbra.analysis import (
    AttributionSanityResult,
    DeletionFaithfulnessPoint,
    DeletionFaithfulnessResult,
    compare_attribution_randomization,
    evaluate_deletion_faithfulness,
)
from pynumbra.core.findings import Finding
from pynumbra.errors import InputError


def test_signed_passes_while_unsigned_detects_zero_baseline_input_artifact() -> None:
    rng = np.random.default_rng(123)
    x = np.zeros((16, 16), dtype=np.float64)
    x[4:12, 4:12] = rng.uniform(1.0, 3.0, size=(8, 8))

    g_tr = rng.normal(0.0, 1.0, size=x.shape)
    g_rd = rng.normal(0.0, 1.0, size=x.shape)
    ig_tr = x * g_tr
    ig_rd = x * g_rd

    res = compare_attribution_randomization(ig_tr, ig_rd, input_array=x, baseline=0.0)
    assert isinstance(res, AttributionSanityResult)
    assert res.passed_signed_check is True
    assert abs(res.signed_spearman_rho) < 0.30
    assert res.unsigned_spearman_rho > 0.70
    assert res.unsigned_vs_input_delta_rho is not None
    assert res.unsigned_vs_input_delta_rho > 0.70
    assert res.unsigned_input_artifact_detected is True
    assert all(isinstance(f, Finding) for f in res.findings)
    assert any(f.code == "unsigned_magnitude_input_artifact" for f in res.findings)

    decoded = json.loads(json.dumps(res.to_dict(), allow_nan=False))
    assert decoded["unsigned_input_artifact_detected"] is True
    assert decoded["control_name"] == "full_model_randomization"


def test_signed_randomization_failure_and_clean_pass() -> None:
    rng = np.random.default_rng(5)
    a_tr = rng.normal(size=(8, 8))
    a_same = a_tr + rng.normal(scale=0.01, size=(8, 8))

    fail_res = compare_attribution_randomization(a_tr, a_same, control_name="top_layer_reset")
    assert fail_res.passed_signed_check is False
    assert fail_res.signed_spearman_rho > 0.90
    assert fail_res.unsigned_input_artifact_detected is False
    assert any(f.code == "signed_attribution_randomization_failure" for f in fail_res.findings)

    # Independent Gaussian maps with non-zero baseline pass both signed and unsigned checks.
    a_rd = rng.normal(size=(16, 16))
    a_clean = rng.normal(size=(16, 16))
    x = rng.normal(size=(16, 16))
    pass_res = compare_attribution_randomization(a_clean, a_rd, input_array=x, baseline=2.0)
    assert pass_res.passed_signed_check is True
    assert pass_res.unsigned_input_artifact_detected is False
    assert pass_res.findings == ()

    # Constant arrays yield safe 0.0 Spearman correlations rather than NaN.
    const = np.ones((4, 4), dtype=np.float64)
    const_res = compare_attribution_randomization(const, const)
    assert const_res.signed_spearman_rho == 0.0
    assert const_res.unsigned_spearman_rho == 0.0
    assert const_res.passed_signed_check is True
    assert const_res.unsigned_input_artifact_detected is False


def test_compare_attribution_randomization_rejects_invalid_inputs() -> None:
    arr = np.arange(9, dtype=np.float64).reshape(3, 3)
    with pytest.raises(InputError, match="control_name"):
        compare_attribution_randomization(arr, arr, control_name="  ")
    with pytest.raises(InputError, match="signed_pass_threshold"):
        compare_attribution_randomization(arr, arr, signed_pass_threshold=0.0)
    with pytest.raises(InputError, match="unsigned_artifact_threshold"):
        compare_attribution_randomization(arr, arr, unsigned_artifact_threshold=1.5)
    with pytest.raises(InputError, match="same shape"):
        compare_attribution_randomization(arr, arr.ravel())
    with pytest.raises(InputError, match="at least 3 elements"):
        compare_attribution_randomization(np.array([1.0, 2.0]), np.array([2.0, 1.0]))
    bad = arr.copy()
    bad[0, 0] = np.nan
    with pytest.raises(InputError, match="finite"):
        compare_attribution_randomization(bad, arr)
    with pytest.raises(InputError, match="match attribution shape"):
        compare_attribution_randomization(arr, arr, input_array=np.zeros((2, 2)))
    with pytest.raises(InputError, match="not broadcastable"):
        compare_attribution_randomization(arr, arr, input_array=arr, baseline=np.zeros((2, 2)))


def test_deletion_faithfulness_linear_known_answer_and_immutability() -> None:
    w = np.zeros(50, dtype=np.float32)
    w[:5] = 10.0
    x = np.ones(50, dtype=np.float32)
    x_orig = x.copy()
    attr = (w * x).astype(np.float64)
    attr_orig = attr.copy()

    def predict(arr: np.ndarray) -> float:
        # Mutating caller buffer inside predict_fn must not affect original input_array.
        val = float(np.dot(w, arr))
        arr[:] = -999.0
        return val

    res1 = evaluate_deletion_faithfulness(
        predict_fn=predict,
        input_array=x,
        attribution=attr,
        fractions=(0.10, 0.20),
        baseline=0.0,
        n_random_trials=8,
        seed=0,
    )
    res2 = evaluate_deletion_faithfulness(
        predict_fn=predict,
        input_array=x,
        attribution=attr,
        fractions=(0.10, 0.20),
        baseline=0.0,
        n_random_trials=8,
        seed=0,
    )

    assert isinstance(res1, DeletionFaithfulnessResult)
    assert isinstance(res1.points[0], DeletionFaithfulnessPoint)
    assert res1.baseline_score == pytest.approx(50.0)
    assert res1.points[0].top_attribution_abs_drop == pytest.approx(50.0)
    assert res1.points[0].faithfulness_ratio > 3.0
    assert len(res1.findings) == 0
    assert res1.to_dict() == res2.to_dict()
    np.testing.assert_array_equal(x, x_orig)
    np.testing.assert_array_equal(attr, attr_orig)

    decoded = json.loads(json.dumps(res1.to_dict(), allow_nan=False))
    assert len(decoded["points"]) == 2


def test_deletion_faithfulness_inverted_attribution_emits_warning() -> None:
    w = np.zeros(40, dtype=np.float32)
    w[:4] = 5.0
    x = np.ones(40, dtype=np.float32)
    # Attribution puts highest mass exclusively on zero-weight irrelevant entries.
    bad_attr = np.zeros(40, dtype=np.float64)
    bad_attr[-4:] = 10.0

    res = evaluate_deletion_faithfulness(
        predict_fn=lambda arr: float(np.dot(w, arr)),
        input_array=x,
        attribution=bad_attr,
        fractions=(0.10,),
        baseline=0.0,
        n_random_trials=10,
        seed=3,
    )
    assert res.points[0].top_attribution_abs_drop == pytest.approx(0.0)
    assert any(f.code == "deletion_faithfulness_below_random" for f in res.findings)


def test_evaluate_deletion_faithfulness_rejects_invalid_inputs() -> None:
    x = np.ones(10, dtype=np.float32)
    attr = np.ones(10, dtype=np.float64)
    fn = lambda arr: float(np.sum(arr))  # noqa: E731

    with pytest.raises(InputError, match="n_random_trials"):
        evaluate_deletion_faithfulness(fn, x, attr, n_random_trials=0)
    with pytest.raises(InputError, match="n_random_trials"):
        evaluate_deletion_faithfulness(fn, x, attr, n_random_trials=True)  # type: ignore[arg-type]
    with pytest.raises(InputError, match="seed"):
        evaluate_deletion_faithfulness(fn, x, attr, seed=False)  # type: ignore[arg-type]
    with pytest.raises(InputError, match="at least one value"):
        evaluate_deletion_faithfulness(fn, x, attr, fractions=())
    with pytest.raises(InputError, match="0 < fraction < 1"):
        evaluate_deletion_faithfulness(fn, x, attr, fractions=(0.0,))
    with pytest.raises(InputError, match="0 < fraction < 1"):
        evaluate_deletion_faithfulness(fn, x, attr, fractions=(1.0,))
    with pytest.raises(InputError, match="must not be empty"):
        evaluate_deletion_faithfulness(fn, np.array([]), np.array([]))
    with pytest.raises(InputError, match="same shape"):
        evaluate_deletion_faithfulness(fn, x, attr[:-1])
    with pytest.raises(InputError, match="not broadcastable"):
        evaluate_deletion_faithfulness(fn, x, attr, baseline=np.zeros((2, 2)))
    bad_attr = attr.copy()
    bad_attr[0] = np.inf
    with pytest.raises(InputError, match="finite"):
        evaluate_deletion_faithfulness(fn, x, bad_attr)
    with pytest.raises(InputError, match="non-finite baseline"):
        evaluate_deletion_faithfulness(lambda _a: float("nan"), x, attr)
