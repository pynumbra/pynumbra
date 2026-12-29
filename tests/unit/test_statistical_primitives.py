# SPDX-License-Identifier: Apache-2.0
"""Analytical unit tests and blocked-extras smoke check for pure-NumPy statistical primitives."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pytest

from pynumbra.core._metrics import (
    PairedAurocDiffResult,
    PairedBrierDiffResult,
    benjamini_hochberg_fdr,
    brier_score,
    kruskal_wallis_eta_squared,
    label_stratified_site_rank_eta_squared,
    mann_whitney_u_two_sided_pvalue,
    paired_bootstrap_auroc_diff,
    paired_bootstrap_brier_diff,
    step_auprc,
    stratified_mann_whitney_pvalue,
)
from pynumbra.errors import InputError
from pynumbra.evaluation.classification import evaluate_classification


def test_benjamini_hochberg_fdr_exact_values_ties_and_nan_exclusion() -> None:
    # Hand-derived with m = 4 finite tests (NaN excluded from m):
    # Sorted p: [0.01 (idx 0), 0.04 (idx 1), 0.04 (idx 4), 0.20 (idx 3)]
    # Ranks:    [1, 2, 3, 4]
    # Raw m*p/r:[0.04, 0.08, 0.16/3 = 0.053333..., 0.20]
    # Rev cmin: [0.04, 0.053333..., 0.053333..., 0.20]
    p_vals = np.array([0.01, 0.04, np.nan, 0.20, 0.04], dtype=np.float64)
    q_vals = benjamini_hochberg_fdr(p_vals)

    expected = np.array([0.04, 0.16 / 3.0, np.nan, 0.20, 0.16 / 3.0], dtype=np.float64)
    np.testing.assert_allclose(q_vals, expected, rtol=1e-12, atol=1e-12, equal_nan=True)
    # Ties share identical q-values, and p <= q <= 1.0 holds everywhere finite.
    assert q_vals[1] == q_vals[4]
    fin = np.isfinite(p_vals)
    assert np.all(q_vals[fin] >= p_vals[fin] - 1e-15)
    assert np.all(q_vals[fin] <= 1.0)

    # Cap at 1.0.
    capped = benjamini_hochberg_fdr([0.6, 0.9])
    np.testing.assert_allclose(capped, [0.9, 0.9], rtol=1e-12)

    # Empty and all-NaN return all-NaN arrays.
    assert benjamini_hochberg_fdr([]).shape == (0,)
    all_nan = benjamini_hochberg_fdr([np.nan, np.nan])
    assert all_nan.shape == (2,)
    assert np.all(np.isnan(all_nan))


def test_benjamini_hochberg_fdr_rejections() -> None:
    with pytest.raises(InputError, match="booleans"):
        benjamini_hochberg_fdr([True, False])
    with pytest.raises(InputError, match="booleans"):
        benjamini_hochberg_fdr(np.array([0.1, True], dtype=object))
    # CA-003 regressions: mixed numeric+bool lists and numeric strings/bytes must be rejected.
    with pytest.raises(InputError, match="booleans"):
        benjamini_hochberg_fdr([0.1, True])
    with pytest.raises(InputError, match="booleans"):
        benjamini_hochberg_fdr([0.1, np.bool_(False)])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="strings or bytes"):
        benjamini_hochberg_fdr(["0.1", "0.5"])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="strings or bytes"):
        benjamini_hochberg_fdr([b"0.1", b"0.5"])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="strings or bytes"):
        benjamini_hochberg_fdr(np.array(["0.1", "0.5"]))
    with pytest.raises(InputError, match="strings or bytes"):
        benjamini_hochberg_fdr(np.array([0.1, "0.5"], dtype=object))
    with pytest.raises(InputError, match="strings or bytes"):
        benjamini_hochberg_fdr("0.1")  # type: ignore[arg-type]
    with pytest.raises(InputError, match="strings or bytes"):
        benjamini_hochberg_fdr(["a", "b"])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="1D"):
        benjamini_hochberg_fdr([[0.1, 0.2]])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="infinite"):
        benjamini_hochberg_fdr([0.1, float("inf")])
    with pytest.raises(InputError, match=r"\[0\.0, 1\.0\]"):
        benjamini_hochberg_fdr([-0.01, 0.5])
    with pytest.raises(InputError, match=r"\[0\.0, 1\.0\]"):
        benjamini_hochberg_fdr([0.2, 1.01])


def test_mann_whitney_u_two_sided_pvalue_analytical() -> None:
    # Complete separation: y=[0,0,0,1,1,1], scores=[1,2,3,4,5,6]
    # n0=3, n1=3, N=6, R1=4+5+6=15, U=15-6=9, mu=4.5, var=9*7/12=5.25
    y = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    s = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    var = 5.25
    expected_no_cc = math.erfc((4.5 / math.sqrt(var)) / math.sqrt(2.0))
    expected_cc = math.erfc((4.0 / math.sqrt(var)) / math.sqrt(2.0))

    assert mann_whitney_u_two_sided_pvalue(y, s, use_continuity=False) == pytest.approx(
        expected_no_cc, rel=1e-12
    )
    assert mann_whitney_u_two_sided_pvalue(y, s, use_continuity=True) == pytest.approx(
        expected_cc, rel=1e-12
    )
    # Reversing score order gives identical two-sided p-value.
    assert mann_whitney_u_two_sided_pvalue(y, -s, use_continuity=True) == pytest.approx(
        expected_cc, rel=1e-12
    )

    # Tie correction check: scores=[1, 2, 2, 2, 5, 6] -> tie group of size t=3, sum(t^3-t)=24
    # ranks: [1, 3, 3, 3, 5, 6], R1=3+5+6=14, U=14-6=8, mu=4.5
    # var = (9/12) * (7 - 24/30) = 0.75 * 6.2 = 4.65
    s_tied = np.array([1.0, 2.0, 2.0, 2.0, 5.0, 6.0], dtype=np.float64)
    var_tied = 0.75 * (7.0 - 24.0 / 30.0)
    expected_tied = math.erfc((3.5 / math.sqrt(var_tied)) / math.sqrt(2.0))
    assert mann_whitney_u_two_sided_pvalue(y, s_tied, use_continuity=False) == pytest.approx(
        expected_tied, rel=1e-12
    )

    # All values tied -> exact 1.0 cleanly.
    assert mann_whitney_u_two_sided_pvalue(y, np.full(6, 7.0)) == 1.0

    # Rejections.
    with pytest.raises(InputError, match="use_continuity"):
        mann_whitney_u_two_sided_pvalue(y, s, use_continuity=1)  # type: ignore[arg-type]
    with pytest.raises(InputError, match="both classes"):
        mann_whitney_u_two_sided_pvalue(np.zeros(4, dtype=np.int64), np.arange(4.0))
    with pytest.raises(InputError, match="length"):
        mann_whitney_u_two_sided_pvalue(y, s[:-1])
    with pytest.raises(InputError, match="booleans"):
        mann_whitney_u_two_sided_pvalue(y, np.array([True, False] * 3))
    with pytest.raises(InputError, match="finite"):
        mann_whitney_u_two_sided_pvalue(y, [1.0, np.nan, 3.0, 4.0, 5.0, 6.0])


def test_stratified_mann_whitney_van_elteren_combining_and_cancellation() -> None:
    y_one = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    s_one = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    sites_one = np.array(["A"] * 6)

    # Single site matches unstratified non-continuity-corrected MWU exactly.
    p_single = stratified_mann_whitney_pvalue(y_one, s_one, sites_one)
    p_ref = mann_whitney_u_two_sided_pvalue(y_one, s_one, use_continuity=False)
    assert p_single == pytest.approx(p_ref, rel=1e-12)

    # Opposite-sign equal-sized sites cancel completely -> p = 1.0.
    y_two = np.concatenate([y_one, y_one])
    s_opp = np.concatenate([s_one, -s_one])
    sites_two = np.array(["A"] * 6 + ["B"] * 6)
    assert stratified_mann_whitney_pvalue(y_two, s_opp, sites_two) == pytest.approx(1.0, abs=1e-12)

    # Consistent multi-site effects combine -> strictly smaller p-value than single site.
    s_con = np.concatenate([s_one, s_one + 100.0])  # Large site offset ignored within-site.
    p_comb = stratified_mann_whitney_pvalue(y_two, s_con, sites_two)
    expected_z = (2.0 * (4.5 / 7.0)) / math.sqrt(2.0 * (5.25 / 49.0))
    assert p_comb == pytest.approx(math.erfc(expected_z / math.sqrt(2.0)), rel=1e-12)
    assert p_comb < p_single

    # NaN excluded per site; no qualifying site -> NaN; all-tied site -> 1.0.
    assert math.isnan(stratified_mann_whitney_pvalue(y_one, s_one, sites_one, min_site_samples=10))
    assert math.isnan(stratified_mann_whitney_pvalue(y_one, np.full(6, np.nan), sites_one))
    assert stratified_mann_whitney_pvalue(y_one, np.full(6, 5.0), sites_one) == 1.0

    # Length / parameter rejections.
    with pytest.raises(InputError, match="min_site_samples"):
        stratified_mann_whitney_pvalue(y_one, s_one, sites_one, min_site_samples=1)
    with pytest.raises(InputError, match="length"):
        stratified_mann_whitney_pvalue(y_one, s_one[:-1], sites_one)
    with pytest.raises(InputError, match="non-empty strings"):
        stratified_mann_whitney_pvalue(y_one, s_one, [" "] * 6)


def test_kruskal_wallis_eta_squared_and_label_stratified_variant() -> None:
    # Two perfectly separated groups of size m=10 (n=20, k=2):
    # Analytical: H = 3*m^2 / (2*m + 1) = 300/21, eta2_H = (H - 1) / 18
    vals = np.arange(1, 21, dtype=np.float64)
    grps = np.array(["A"] * 10 + ["B"] * 10)
    h_stat, eta2 = kruskal_wallis_eta_squared(vals, grps)
    expected_h = 300.0 / 21.0
    expected_eta2 = (expected_h - 1.0) / 18.0
    assert h_stat == pytest.approx(expected_h, rel=1e-12)
    assert eta2 == pytest.approx(expected_eta2, rel=1e-12)

    # NaN entries are excluded cleanly.
    vals_nan = np.concatenate([vals, [np.nan]])
    grps_nan = np.concatenate([grps, ["C"]])
    h_nan, eta2_nan = kruskal_wallis_eta_squared(vals_nan, grps_nan)
    assert h_nan == pytest.approx(expected_h, rel=1e-12)
    assert eta2_nan == pytest.approx(expected_eta2, rel=1e-12)

    # Tie-corrected KW check: values=[1,1,2,2,3,3] across groups A,B,C -> ties t=2 three times
    # sum(t^3-t) = 18, n=6, k=3, tie_denom = 1 - 18/210 = 192/210
    # ranks: [1.5, 1.5, 3.5, 3.5, 5.5, 5.5]
    # R_A=3, R_B=7, R_C=11 -> sum R_g^2 / 2 = (9 + 49 + 121)/2 = 89.5
    # H_raw = (12/42)*89.5 - 21 = 4.571428571428573
    t_vals = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0], dtype=np.float64)
    t_grps = np.array(["A", "A", "B", "B", "C", "C"])
    h_raw = (12.0 / 42.0) * 89.5 - 21.0
    h_exp = h_raw / (1.0 - 18.0 / 210.0)
    h_t, eta2_t = kruskal_wallis_eta_squared(t_vals, t_grps)
    assert h_t == pytest.approx(h_exp, rel=1e-12)
    assert eta2_t == pytest.approx(min(1.0, max(0.0, (h_exp - 2.0) / 3.0)), rel=1e-12)

    # All tied -> (0.0, 0.0).
    assert kruskal_wallis_eta_squared([4.0, 4.0, 4.0, 4.0], ["A", "A", "B", "B"]) == (0.0, 0.0)

    # n == k -> eta2_H is NaN.
    h_eq, eta2_eq = kruskal_wallis_eta_squared([1.0, 2.0], ["A", "B"])
    assert math.isfinite(h_eq)
    assert math.isnan(eta2_eq)

    # Rejections.
    with pytest.raises(InputError, match="length matching"):
        kruskal_wallis_eta_squared([1.0, 2.0], ["A"])
    with pytest.raises(InputError, match="at least 2 non-empty groups"):
        kruskal_wallis_eta_squared([1.0, 2.0], ["A", "A"])
    with pytest.raises(InputError, match="None"):
        kruskal_wallis_eta_squared([1.0, 2.0], ["A", None])
    with pytest.raises(InputError, match="empty string"):
        kruskal_wallis_eta_squared([1.0, 2.0], ["A", " "])
    # CA-002 regressions: non-finite numeric entries in groups must raise InputError.
    with pytest.raises(InputError, match="non-finite"):
        kruskal_wallis_eta_squared([1.0, 2.0, 3.0], [0.0, 1.0, np.nan])
    with pytest.raises(InputError, match="non-finite"):
        kruskal_wallis_eta_squared([1.0, 2.0, 3.0], [0.0, 1.0, float("inf")])
    with pytest.raises(InputError, match="non-finite"):
        kruskal_wallis_eta_squared([1.0, 2.0, 3.0], np.array([0.0, 1.0, -np.inf]))

    # Label-stratified site rank eta2: pure site shift has high eta2 even within each class;
    # pure label shift has eta2 = 0 within each class.
    y_bin = np.array([0] * 10 + [1] * 10 + [0] * 10 + [1] * 10, dtype=np.int64)
    site_arr = np.array(["S1"] * 20 + ["S2"] * 20)
    pure_site = np.where(site_arr == "S1", 1.0, 100.0) + np.tile(np.linspace(0, 0.1, 20), 2)
    pure_bio = np.where(y_bin == 1, 100.0, 1.0) + np.tile(np.linspace(0, 0.1, 20), 2)
    eta_site = label_stratified_site_rank_eta_squared(pure_site, y_bin, site_arr)
    eta_bio = label_stratified_site_rank_eta_squared(pure_bio, y_bin, site_arr)
    assert eta_site == pytest.approx(expected_eta2, rel=1e-12)
    assert eta_bio == pytest.approx(0.0, abs=1e-12)

    assert math.isnan(
        label_stratified_site_rank_eta_squared(pure_site, y_bin, site_arr, min_stratum_samples=20)
    )
    with pytest.raises(InputError, match="length"):
        label_stratified_site_rank_eta_squared(pure_site, y_bin[:-1], site_arr)


def test_paired_bootstrap_auroc_diff_invariants_clustering_and_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(123)
    n_patients = 40
    # 3 repeated rows per patient.
    pids = np.repeat(np.array([f"PAT_SECRET_{i:03d}" for i in range(n_patients)]), 3)
    y_pat = rng.integers(0, 2, size=n_patients)
    y = np.repeat(y_pat, 3).astype(np.int64)

    score_strong = y + rng.normal(0.0, 0.5, size=y.size)
    score_weak = y + rng.normal(0.0, 1.8, size=y.size)

    # Identical inputs -> exact delta=0, CI=[0,0], Phipson-Smyth p=1.0.
    ident = paired_bootstrap_auroc_diff(
        y, score_strong, score_strong, patient_ids=pids, n_bootstrap=100, seed=7
    )
    assert isinstance(ident, PairedAurocDiffResult)
    assert ident.delta_auroc == 0.0
    assert ident.ci_low == 0.0
    assert ident.ci_high == 0.0
    assert ident.two_sided_p_value == 1.0
    assert ident.clustered is True
    assert ident.n_clusters == n_patients
    assert ident.n_samples == y.size

    # Strong > weak reliably; deterministic across repeated calls with same seed.
    res_a = paired_bootstrap_auroc_diff(
        y, score_strong, score_weak, patient_ids=pids, n_bootstrap=200, ci_level=0.95, seed=11
    )
    res_b = paired_bootstrap_auroc_diff(
        y, score_strong, score_weak, patient_ids=pids, n_bootstrap=200, ci_level=0.95, seed=11
    )
    assert res_a == res_b
    assert res_a.delta_auroc > 0.0
    assert res_a.ci_low <= res_a.delta_auroc <= res_a.ci_high
    assert res_a.two_sided_p_value <= 0.05
    assert 0.0 < res_a.two_sided_p_value <= 1.0

    # Strict JSON-safe serialization with zero raw patient IDs.
    encoded = json.dumps(res_a.to_dict(), allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["clustered"] is True
    assert decoded["n_clusters"] == n_patients
    assert "PAT_SECRET_" not in encoded

    # Unclustered mode resamples individual rows.
    uncl = paired_bootstrap_auroc_diff(
        y, score_strong, score_weak, patient_ids=None, n_bootstrap=100, seed=11
    )
    assert uncl.clustered is False
    assert uncl.n_clusters == y.size

    # Degenerate single-class bootstrap draws are skipped and tracked honestly.
    degen = paired_bootstrap_auroc_diff(
        np.array([0, 1], dtype=np.int64),
        np.array([0.0, 1.0], dtype=np.float64),
        np.array([1.0, 0.0], dtype=np.float64),
        n_bootstrap=200,
        seed=0,
    )
    assert 0 < degen.n_valid_draws < degen.n_bootstrap
    assert degen.delta_auroc == 1.0

    # All-degenerate draw case: force every replicate to pick only class-0 rows.
    class _SingleClassRng:
        def integers(self, _low: int, _high: int, size: int) -> np.ndarray:
            return np.zeros(size, dtype=np.int64)

    monkeypatch.setattr(np.random, "default_rng", lambda _seed: _SingleClassRng())
    zero_valid = paired_bootstrap_auroc_diff(
        np.array([0, 0, 1, 1], dtype=np.int64),
        np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64),
        np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float64),
        n_bootstrap=10,
        seed=0,
    )
    assert zero_valid.n_valid_draws == 0
    assert math.isnan(zero_valid.ci_low)
    assert math.isnan(zero_valid.ci_high)
    assert math.isnan(zero_valid.two_sided_p_value)
    assert zero_valid.to_dict()["ci_low"] is None
    assert zero_valid.to_dict()["ci_high"] is None
    assert zero_valid.to_dict()["two_sided_p_value"] is None

    # Validation rejections.
    with pytest.raises(InputError, match="empty"):
        mann_whitney_u_two_sided_pvalue([], [])
    with pytest.raises(InputError, match="binary"):
        mann_whitney_u_two_sided_pvalue(np.array(["a", "b"]), [1.0, 2.0])
    with pytest.raises(InputError, match="binary"):
        mann_whitney_u_two_sided_pvalue([0, 2], [1.0, 2.0])
    assert mann_whitney_u_two_sided_pvalue(
        np.array([False, True]), np.array([1.0, 2.0])
    ) == pytest.approx(1.0)
    with pytest.raises(InputError, match="length"):
        paired_bootstrap_auroc_diff(y, score_strong[:-1], score_weak)
    with pytest.raises(InputError, match="n_bootstrap"):
        paired_bootstrap_auroc_diff(y, score_strong, score_weak, n_bootstrap=5)
    with pytest.raises(InputError, match="ci_level"):
        paired_bootstrap_auroc_diff(y, score_strong, score_weak, ci_level=1.0)
    with pytest.raises(InputError, match="ci_level"):
        paired_bootstrap_auroc_diff(y, score_strong, score_weak, ci_level=True)  # type: ignore[arg-type]
    with pytest.raises(InputError, match="seed"):
        paired_bootstrap_auroc_diff(y, score_strong, score_weak, seed=False)  # type: ignore[arg-type]
    with pytest.raises(InputError, match="patient_ids"):
        paired_bootstrap_auroc_diff(y, score_strong, score_weak, patient_ids=pids[:-1])


def test_step_auprc_tie_parity_and_single_class_rejection() -> None:
    # Hand-derived with ties:
    # y=[1, 0, 1, 0, 1], scores=[0.9, 0.7, 0.7, 0.2, 0.2]
    # Sorted desc thresholds:
    #   s=0.9: tp=1, fp=0 -> prec=1.0, rec=1/3 -> d=1/3 * 1.0 = 1/3
    #   s=0.7: tp=2, fp=1 -> prec=2/3, rec=2/3 -> d=1/3 * 2/3 = 2/9
    #   s=0.2: tp=3, fp=2 -> prec=3/5, rec=1.0 -> d=1/3 * 3/5 = 1/5
    # Exact AP = 1/3 + 2/9 + 1/5 = (15 + 10 + 9) / 45 = 34/45
    y = np.array([1, 0, 1, 0, 1], dtype=np.int64)
    scores = np.array([0.9, 0.7, 0.7, 0.2, 0.2], dtype=np.float64)
    ap = step_auprc(y, scores)
    assert ap == pytest.approx(34.0 / 45.0, rel=1e-12)
    cls_res = evaluate_classification(y, scores)
    assert cls_res.auprc == pytest.approx(ap, rel=1e-15)

    # All-tied scores yield exact prevalence.
    y_tied = np.array([0, 0, 1, 0, 1], dtype=np.int64)
    s_tied = np.full(5, 0.5, dtype=np.float64)
    assert step_auprc(y_tied, s_tied) == pytest.approx(0.4, rel=1e-12)
    assert evaluate_classification(y_tied, s_tied).auprc == pytest.approx(0.4, rel=1e-15)

    with pytest.raises(InputError, match="Both positive"):
        step_auprc(np.zeros(4, dtype=np.int64), np.linspace(0.1, 0.4, 4))


def test_brier_score_analytical_and_rejections() -> None:
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    p = np.array([0.1, 0.3, 0.7, 0.9], dtype=np.float64)
    # MSE = (0.01 + 0.09 + 0.09 + 0.01) / 4 = 0.05
    assert brier_score(y, p) == pytest.approx(0.05, rel=1e-12)
    assert brier_score(y, y.astype(np.float64)) == 0.0
    assert brier_score(y, 1.0 - y.astype(np.float64)) == 1.0
    # Single-class cohort is valid for Brier score.
    assert brier_score([0, 0], [0.1, 0.2]) == pytest.approx(0.025, rel=1e-12)

    with pytest.raises(InputError, match="booleans"):
        brier_score([0, 1], [False, True])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="strings or bytes"):
        brier_score([0, 1], ["0.2", "0.8"])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="finite"):
        brier_score([0, 1], [0.2, np.nan])
    with pytest.raises(InputError, match="infinite"):
        brier_score([0, 1], [0.2, float("inf")])
    with pytest.raises(InputError, match=r"\[0\.0, 1\.0\]"):
        brier_score([0, 1], [-0.01, 0.5])
    with pytest.raises(InputError, match=r"\[0\.0, 1\.0\]"):
        brier_score([0, 1], [0.2, 1.01])
    with pytest.raises(InputError, match="length"):
        brier_score([0, 1], [0.5])
    # CA-001 regressions: reject complex numbers and string/bytes binary labels.
    with pytest.raises(InputError, match="complex"):
        brier_score([0, 1], [0.2 + 0.5j, 0.8])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="complex"):
        brier_score([0, 1], np.array([0.2 + 0.0j, 0.8]))  # type: ignore[arg-type]
    with pytest.raises(InputError, match="complex"):
        brier_score([0, 1], np.array([0.2 + 0.5j, 0.8], dtype=object))
    with pytest.raises(InputError, match="complex"):
        brier_score([0 + 0j, 1 + 1j], [0.2, 0.8])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="complex"):
        brier_score(np.array([0 + 0j, 1], dtype=object), [0.2, 0.8])
    with pytest.raises(InputError, match="strings"):
        brier_score(["0", "1"], [0.2, 0.8])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="strings"):
        brier_score([b"0", b"1"], [0.2, 0.8])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="strings"):
        brier_score(np.array([0, "1"], dtype=object), [0.2, 0.8])


def test_paired_bootstrap_brier_diff_invariants_clustering_and_json() -> None:
    rng = np.random.default_rng(42)
    n_patients = 40
    pids = np.repeat(np.array([f"PAT_BRIER_{i:03d}" for i in range(n_patients)]), 3)
    y_pat = rng.integers(0, 2, size=n_patients)
    y = np.repeat(y_pat, 3).astype(np.int64)

    probs_good = np.clip(np.where(y == 1, 0.85, 0.15) + rng.normal(0.0, 0.05, y.size), 0.0, 1.0)
    probs_bad = np.clip(np.where(y == 1, 0.45, 0.55) + rng.normal(0.0, 0.08, y.size), 0.0, 1.0)

    # Identical models -> exact delta=0, CI=[0,0], Phipson-Smyth p=1.0.
    ident = paired_bootstrap_brier_diff(
        y, probs_good, probs_good, patient_ids=pids, n_bootstrap=100, seed=5
    )
    assert isinstance(ident, PairedBrierDiffResult)
    assert ident.brier_a == pytest.approx(brier_score(y, probs_good), rel=1e-12)
    assert ident.brier_b == pytest.approx(brier_score(y, probs_good), rel=1e-12)
    assert ident.delta_brier == 0.0
    assert ident.ci_low == 0.0
    assert ident.ci_high == 0.0
    assert ident.two_sided_p_value == 1.0
    assert ident.n_valid_draws == 100
    assert ident.clustered is True
    assert ident.n_clusters == n_patients

    # Good model has strictly lower Brier -> negative delta_brier, CI < 0.
    res_a = paired_bootstrap_brier_diff(
        y, probs_good, probs_bad, patient_ids=pids, n_bootstrap=200, ci_level=0.95, seed=9
    )
    res_b = paired_bootstrap_brier_diff(
        y, probs_good, probs_bad, patient_ids=pids, n_bootstrap=200, ci_level=0.95, seed=9
    )
    assert res_a == res_b
    assert res_a.delta_brier == pytest.approx(res_a.brier_a - res_a.brier_b, rel=1e-12)
    assert res_a.delta_brier < 0.0
    assert res_a.ci_low <= res_a.delta_brier <= res_a.ci_high < 0.0
    assert 0.0 < res_a.two_sided_p_value <= 0.05

    # Strict JSON-safe serialization with zero raw patient IDs.
    encoded = json.dumps(res_a.to_dict(), allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["clustered"] is True
    assert decoded["n_clusters"] == n_patients
    assert decoded["delta_brier"] == pytest.approx(res_a.delta_brier, rel=1e-12)
    assert "PAT_BRIER_" not in encoded

    # Unclustered mode resamples individual rows.
    uncl = paired_bootstrap_brier_diff(
        y, probs_good, probs_bad, patient_ids=None, n_bootstrap=50, seed=9
    )
    assert uncl.clustered is False
    assert uncl.n_clusters == y.size

    # Validation rejections.
    with pytest.raises(InputError, match="booleans"):
        paired_bootstrap_brier_diff([0, 1], [True, False], [0.2, 0.8])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="finite"):
        paired_bootstrap_brier_diff([0, 1], [0.2, np.nan], [0.2, 0.8])
    with pytest.raises(InputError, match=r"\[0\.0, 1\.0\]"):
        paired_bootstrap_brier_diff([0, 1], [0.2, 1.2], [0.2, 0.8])
    with pytest.raises(InputError, match="length"):
        paired_bootstrap_brier_diff(y, probs_good[:-1], probs_bad)
    with pytest.raises(InputError, match="n_bootstrap"):
        paired_bootstrap_brier_diff(y, probs_good, probs_bad, n_bootstrap=9)
    with pytest.raises(InputError, match="ci_level"):
        paired_bootstrap_brier_diff(y, probs_good, probs_bad, ci_level=0.0)
    with pytest.raises(InputError, match="ci_level"):
        paired_bootstrap_brier_diff(y, probs_good, probs_bad, ci_level=1.0)
    with pytest.raises(InputError, match="patient_ids"):
        paired_bootstrap_brier_diff(y, probs_good, probs_bad, patient_ids=pids[:-1])
    # CA-001 & CA-003 regressions: complex/string inputs and negative seed rejected.
    with pytest.raises(InputError, match="complex"):
        paired_bootstrap_brier_diff(
            [0, 1],
            [0.2 + 0.5j, 0.8],  # type: ignore[arg-type]
            [0.3, 0.7],
            n_bootstrap=10,
        )
    with pytest.raises(InputError, match="complex"):
        paired_bootstrap_brier_diff(
            [0 + 0j, 1 + 1j],  # type: ignore[arg-type]
            [0.2, 0.8],
            [0.3, 0.7],
            n_bootstrap=10,
        )
    with pytest.raises(InputError, match="strings"):
        paired_bootstrap_brier_diff(
            ["0", "1"],  # type: ignore[arg-type]
            [0.2, 0.8],
            [0.3, 0.7],
            n_bootstrap=10,
        )
    with pytest.raises(InputError, match="seed"):
        paired_bootstrap_brier_diff(y, probs_good, probs_bad, n_bootstrap=10, seed=-1)
    with pytest.raises(InputError, match="seed"):
        paired_bootstrap_auroc_diff(y, probs_good, probs_bad, n_bootstrap=10, seed=-1)


def test_pure_numpy_blocked_extras_subprocess_smoke() -> None:
    script = """
import sys
blocked = (
    "scipy",
    "sklearn",
    "pandas",
    "torch",
    "lifelines",
    "dcurves",
    "nibabel",
    "SimpleITK",
)
class Blocker:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in blocked:
            raise ImportError(f"Blocked optional package: {fullname}")
        return None
sys.meta_path.insert(0, Blocker())

import numpy as np
from pynumbra.core.splits import CaseRecord, nested_splits
from pynumbra.core._metrics import (
    benjamini_hochberg_fdr,
    brier_score,
    kruskal_wallis_eta_squared,
    label_stratified_site_rank_eta_squared,
    mann_whitney_u_two_sided_pvalue,
    paired_bootstrap_auroc_diff,
    paired_bootstrap_brier_diff,
    step_auprc,
    stratified_mann_whitney_pvalue,
)
from pynumbra.core.tabular import FeatureTable
from pynumbra.analysis.signal_audit import audit_feature_signals
from pynumbra.analysis.fusion import evaluate_stacked_late_fusion

recs = [
    CaseRecord(case_id=f"c{i}", patient_id=f"p{i}", label=i % 2, site_id=("A" if i < 6 else "B"))
    for i in range(12)
]
plan = nested_splits(recs, outer_strategy="leave_site_out", n_inner_splits=2, stratify=True, seed=0)
assert len(plan.folds) == 2

y = np.array([0, 1] * 12, dtype=np.int64)
sites = np.array(["A"] * 12 + ["B"] * 12)
s1 = y + np.linspace(0.0, 0.2, 24)
s2 = np.linspace(0.0, 1.0, 24)
assert benjamini_hochberg_fdr([0.01, 0.05]).shape == (2,)
assert 0.0 <= mann_whitney_u_two_sided_pvalue(y, s1) <= 1.0
assert 0.0 <= stratified_mann_whitney_pvalue(y, s1, sites) <= 1.0
h, eta2 = kruskal_wallis_eta_squared(s1, sites)
assert h >= 0.0 and 0.0 <= eta2 <= 1.0
assert 0.0 <= label_stratified_site_rank_eta_squared(s1, y, sites) <= 1.0
diff = paired_bootstrap_auroc_diff(y, s1, s2, n_bootstrap=20, seed=0)
assert diff.n_valid_draws > 0
assert 0.0 <= step_auprc(y, s1) <= 1.0
p1 = np.clip(0.5 + 0.3 * (y - 0.5), 0.0, 1.0)
p2 = np.full(24, 0.5)
assert 0.0 <= brier_score(y, p1) <= 1.0
bdiff = paired_bootstrap_brier_diff(y, p1, p2, n_bootstrap=20, seed=0)
assert bdiff.n_valid_draws == 20 and bdiff.delta_brier < 0.0

table = FeatureTable(
    modality="synth",
    sample_ids=tuple(f"s{i}" for i in range(24)),
    patient_ids=tuple(f"p{i}" for i in range(24)),
    feature_names=("f0", "f1"),
    values=np.column_stack([s1, s2]),
)
res = audit_feature_signals(
    table,
    y,
    sites,
    feature_groups={"base": ["f1"], "cand": ["f0", "f1"]},
    baseline_group="base",
    compare_pooled_vs_lso=True,
    n_inner_splits=2,
    n_bootstrap=20,
    min_site_samples=4,
    min_stratum_samples=2,
    seed=0,
)
assert len(res.group_comparisons) == 3
t_b = FeatureTable(
    modality="base",
    sample_ids=tuple(f"s{i}" for i in range(24)),
    patient_ids=tuple(f"p{i}" for i in range(24)),
    feature_names=("f0",),
    values=s1[:, None],
)
t_c = FeatureTable(
    modality="cand",
    sample_ids=tuple(f"s{i}" for i in range(24)),
    patient_ids=tuple(f"p{i}" for i in range(24)),
    feature_names=("f1",),
    values=s2[:, None],
)
fres = evaluate_stacked_late_fusion(
    {"base": t_b, "cand": t_c},
    y,
    baseline_block="base",
    site_ids=sites,
    n_inner_splits=2,
    n_bootstrap=20,
    seed=0,
)
assert fres.n_outer_folds_evaluated == 2
for mod in blocked:
    assert mod not in sys.modules, f"{mod} unexpectedly imported"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
