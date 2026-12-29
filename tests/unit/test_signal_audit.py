# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json

import numpy as np
import pytest

import pynumbra
from pynumbra.analysis import (
    FeatureSignalRecord,
    GroupComparisonRecord,
    GroupSignalRecord,
    SignalAuditResult,
    audit_feature_signals,
    default_balanced_ridge_scorer,
    find_exact_duplicate_features,
)
from pynumbra.artifacts.report import build_audit_report
from pynumbra.core._metrics import benjamini_hochberg_fdr
from pynumbra.core.findings import Finding
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import InputError
from pynumbra.evaluation.classification import evaluate_classification


def _make_table(
    values: np.ndarray,
    feature_names: tuple[str, ...],
    *,
    modality: str = "synthetic",
) -> FeatureTable:
    n = values.shape[0]
    return FeatureTable(
        modality=modality,
        sample_ids=tuple(f"S{i:04d}" for i in range(n)),
        patient_ids=tuple(f"P{i:04d}" for i in range(n)),
        feature_names=feature_names,
        values=values,
    )


def test_planted_biology_vs_scanner_shortcut_and_duplicates() -> None:
    rng = np.random.default_rng(42)
    n_per_site = 120
    # Deliberately imbalanced site prevalence (70% vs 30%).
    # Label-conditioned site separability must NOT misflag clean signal as a site shortcut.
    y_a = rng.binomial(1, 0.70, size=n_per_site)
    y_b = rng.binomial(1, 0.30, size=n_per_site)
    y = np.concatenate([y_a, y_b]).astype(np.int64)
    sites = np.array(["SiteA"] * n_per_site + ["SiteB"] * n_per_site)

    f_bio = rng.normal(0.0, 1.0, size=len(y)) + 2.2 * y
    f_shortcut = np.where(sites == "SiteA", 5.0, -5.0) + rng.normal(0.0, 0.4, size=len(y))
    f_shape = rng.normal(10.0, 2.0, size=len(y)) + 0.8 * y

    mat = np.column_stack([f_bio, f_shortcut, f_shape, f_shape.copy(), f_shape.copy()])
    names = ("f_bio", "f_shortcut", "seq1_shape", "seq2_shape", "seq3_shape")
    table = _make_table(mat, names)

    res = audit_feature_signals(
        table,
        y,
        sites,
        feature_groups={
            "CleanBio": ["f_bio"],
            "ShapeDup": ["seq1_shape", "seq2_shape", "seq3_shape"],
            "ShapeDupSubset": ["seq2_shape", "seq3_shape"],
            "ShortcutOnly": ["f_shortcut"],
        },
        perturbation_stability={"f_bio": 0.96, "f_shortcut": 0.70},
    )

    assert isinstance(res, SignalAuditResult)
    assert res.n_samples == 240
    assert res.n_sites == 2

    by_name = {r.feature_name: r for r in res.feature_reports}
    assert isinstance(by_name["f_bio"], FeatureSignalRecord)
    assert by_name["f_bio"].within_site_auroc > 0.90
    assert by_name["f_bio"].direction_in_positive == "higher"
    assert by_name["f_bio"].all_sites_agree is True
    # Raw site separability is elevated by 70%/30% prevalence shift,
    # while conditional site separability stays clean (~0.50).
    assert by_name["f_bio"].raw_site_separability_auroc > 0.62
    assert by_name["f_bio"].conditional_site_separability_auroc < 0.60
    assert by_name["f_bio"].shortcut_tier == "clean_biological"
    assert by_name["f_bio"].perturbation_stability == pytest.approx(0.96)
    assert by_name["f_bio"].duplicate_of is None

    assert by_name["f_shortcut"].within_site_auroc < 0.62
    assert by_name["f_shortcut"].conditional_site_separability_auroc > 0.98
    assert by_name["f_shortcut"].shortcut_tier == "scanner_shortcut_risk"

    assert by_name["seq2_shape"].duplicate_of == "seq1_shape"
    assert by_name["seq3_shape"].duplicate_of == "seq1_shape"
    assert len(res.duplicate_groups) == 1
    assert set(res.duplicate_groups[0]) == {"seq1_shape", "seq2_shape", "seq3_shape"}

    groups_by_name = {g.group_name: g for g in res.group_reports}
    assert isinstance(groups_by_name["ShapeDup"], GroupSignalRecord)
    assert groups_by_name["ShapeDup"].n_features == 3
    assert groups_by_name["ShapeDup"].n_unique_features == 1
    # Even when canonical seq1_shape is omitted, duplicate subset collapses to 1 unique column.
    assert groups_by_name["ShapeDupSubset"].n_features == 2
    assert groups_by_name["ShapeDupSubset"].n_unique_features == 1
    assert groups_by_name["CleanBio"].pooled_lso_auroc > 0.90

    assert all(isinstance(f, Finding) for f in res.findings)
    finding_codes = {f.code for f in res.findings}
    assert "duplicate_features_detected" in finding_codes
    assert "scanner_shortcut_risk" in finding_codes

    payload = res.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["n_samples"] == 240
    assert len(decoded["feature_reports"]) == 5


def test_auroc_parity_with_evaluate_classification_including_ties() -> None:
    y = np.array([0, 0, 1, 1, 0, 1] * 10, dtype=np.int64)
    sites = np.array(["SiteA"] * 30 + ["SiteB"] * 30)
    # Scores include exact ties across classes and sites.
    scores = np.array([1.0, 2.0, 2.0, 3.0, 2.0, 4.0] * 10, dtype=np.float64)
    table = _make_table(scores[:, None], ("tied_score",))

    expected_a = evaluate_classification(y[:30], scores[:30]).auroc
    expected_b = evaluate_classification(y[30:], scores[30:]).auroc
    assert expected_a is not None
    assert expected_b is not None
    expected_mean = 0.5 * (expected_a + expected_b)

    res = audit_feature_signals(table, y, sites, min_site_samples=10, min_stratum_samples=5)
    rec = res.feature_reports[0]
    assert rec.within_site_auroc == pytest.approx(max(expected_mean, 1.0 - expected_mean))
    assert rec.direction_in_positive == "higher"


def test_simpson_paradox_alert_on_site_offset_inversion() -> None:
    rng = np.random.default_rng(7)
    n_per_site = 100
    y_a = rng.binomial(1, 0.80, size=n_per_site)
    y_b = rng.binomial(1, 0.20, size=n_per_site)
    y = np.concatenate([y_a, y_b]).astype(np.int64)
    sites = np.array(["SiteA"] * n_per_site + ["SiteB"] * n_per_site)

    f_sig = rng.normal(0.0, 1.0, size=len(y)) + 1.0 * y
    table = _make_table(f_sig[:, None], ("f_sig",))

    def offset_inverted_scorer(
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        x_va: np.ndarray,
    ) -> np.ndarray:
        offset = float(np.mean(y_tr)) * 6.0
        return x_va[:, 0] + offset

    res = audit_feature_signals(
        table,
        y,
        sites,
        feature_groups={"InvertedOffset": ["f_sig"]},
        fit_predict_fn=offset_inverted_scorer,
        simpson_gap_threshold=0.05,
    )
    g = res.group_reports[0]
    assert g.weighted_within_site_auroc > 0.70
    assert g.simpson_gap >= 0.05
    assert any(f.code == "pooled_lso_simpson_shift" for f in res.findings)


def test_site_direction_flip_and_moderate_shift_tier() -> None:
    rng = np.random.default_rng(19)
    n_per_site = 80
    y = np.tile(np.array([0, 1], dtype=np.int64), n_per_site)
    sites = np.array(["SiteA"] * n_per_site + ["SiteB"] * n_per_site)

    # Opposite sign of association in SiteA (+1.8*y) vs SiteB (-1.8*y).
    f_flip = np.where(sites == "SiteA", 1.8 * y, -1.8 * y) + rng.normal(0.0, 0.8, size=len(y))
    # Moderate site shift (conditional site separability between 0.65 and 0.75).
    f_mod = np.where(sites == "SiteA", 0.65, 0.0) + rng.normal(0.0, 1.0, size=len(y))
    table = _make_table(np.column_stack([f_flip, f_mod]), ("f_flip", "f_mod"))

    res = audit_feature_signals(
        table,
        y,
        sites,
        moderate_shift_threshold=0.60,
        shortcut_risk_threshold=0.90,
    )
    by_name = {r.feature_name: r for r in res.feature_reports}
    assert by_name["f_flip"].all_sites_agree is False
    assert any(f.code == "site_direction_flip" and f.severity == "info" for f in res.findings)
    assert by_name["f_mod"].shortcut_tier == "moderate_site_shift"


def test_find_exact_duplicate_features_nan_alignment_and_tolerance() -> None:
    mat = np.array(
        [
            [1.0, 1.0 + 1e-12, 1.0, 1.0],
            [np.nan, np.nan, 2.0, np.nan],
            [3.0, 3.0, 3.0, 3.0 + 1e-3],
        ],
        dtype=np.float64,
    )
    dup_map, dup_groups = find_exact_duplicate_features(mat, ("a", "b", "c", "d"), atol=1e-10)
    assert dup_map == {"b": "a"}
    assert dup_groups == (("a", "b"),)

    # Misaligned NaN in column 'c' must never match 'a'.
    assert "c" not in dup_map
    # Larger difference in 'd' does not match at atol=1e-10.
    assert "d" not in dup_map

    with pytest.raises(InputError, match="atol"):
        find_exact_duplicate_features(mat, ("a", "b", "c", "d"), atol=-1.0)
    with pytest.raises(InputError, match="atol"):
        find_exact_duplicate_features(mat, ("a", "b", "c", "d"), atol=True)  # type: ignore[arg-type]
    with pytest.raises(InputError, match="match length"):
        find_exact_duplicate_features(mat, ("a", "b"))
    with pytest.raises(InputError, match="duplicate entries"):
        find_exact_duplicate_features(mat[:, :2], ("a", "a"))
    with pytest.raises(InputError, match="non-empty strings"):
        find_exact_duplicate_features(mat[:, :2], ("a", " "))


def test_default_balanced_ridge_scorer_handles_all_nan_and_constant_columns() -> None:
    x_tr = np.array(
        [
            [np.nan, 5.0, 1.0],
            [np.nan, 5.0, 2.0],
            [np.nan, 5.0, 5.0],
            [np.nan, 5.0, 6.0],
        ],
        dtype=np.float64,
    )
    y_tr = np.array([0, 0, 1, 1], dtype=np.int64)
    x_va = np.array([[np.nan, 5.0, 1.0], [np.nan, 5.0, np.nan]], dtype=np.float64)

    preds = default_balanced_ridge_scorer(x_tr, y_tr, x_va, alpha=1.0)
    assert preds.shape == (2,)
    assert np.all(np.isfinite(preds))
    assert preds[0] < preds[1]

    # When all columns are constant / all-NaN, scorer returns exact zeros.
    zeros = default_balanced_ridge_scorer(x_tr[:, :2], y_tr, x_va[:, :2])
    np.testing.assert_array_equal(zeros, np.zeros(2, dtype=np.float64))

    with pytest.raises(InputError, match="alpha"):
        default_balanced_ridge_scorer(x_tr, y_tr, x_va, alpha=-0.5)


def test_audit_feature_signals_rejects_invalid_inputs_and_json_nan() -> None:
    rng = np.random.default_rng(0)
    table = _make_table(rng.normal(size=(40, 2)), ("f0", "f1"))
    y = np.array([0, 1] * 20, dtype=np.int64)
    sites = np.array(["A"] * 20 + ["B"] * 20)

    with pytest.raises(InputError, match="FeatureTable"):
        audit_feature_signals(table.values, y, sites)  # type: ignore[arg-type]
    with pytest.raises(InputError, match="length matching"):
        audit_feature_signals(table, y[:-1], sites)
    with pytest.raises(InputError, match="length matching"):
        audit_feature_signals(table, y, sites[:-1])
    bad_y = y.copy()
    bad_y[0] = 2
    with pytest.raises(InputError, match="binary"):
        audit_feature_signals(table, bad_y, sites)
    with pytest.raises(InputError, match="both classes"):
        audit_feature_signals(table, np.zeros(40, dtype=np.int64), sites)
    with pytest.raises(InputError, match="at least 2 distinct sites"):
        audit_feature_signals(table, y, ["A"] * 40)
    with pytest.raises(InputError, match="non-empty strings"):
        audit_feature_signals(table, y, [" "] * 20 + ["B"] * 20)
    with pytest.raises(InputError, match="Thresholds"):
        audit_feature_signals(
            table, y, sites, moderate_shift_threshold=0.80, shortcut_risk_threshold=0.70
        )
    with pytest.raises(InputError, match="simpson_gap_threshold"):
        audit_feature_signals(table, y, sites, simpson_gap_threshold=-0.1)
    with pytest.raises(InputError, match="min_site_samples"):
        audit_feature_signals(table, y, sites, min_site_samples=1)
    with pytest.raises(InputError, match="perturbation_stability"):
        audit_feature_signals(table, y, sites, perturbation_stability={"f0": float("nan")})
    with pytest.raises(InputError, match="returned shape"):
        audit_feature_signals(
            table,
            y,
            sites,
            feature_groups={"G": ["f0"]},
            fit_predict_fn=lambda _xt, _yt, _xv: np.zeros(1, dtype=np.float64),
        )

    # When min_site_samples > per-site group size, weighted_within_site_auroc is NaN in dataclass
    # but serialized as null in strict JSON.
    res = audit_feature_signals(
        table,
        y,
        sites,
        feature_groups={"G": ["f0"]},
        min_site_samples=20,
        min_stratum_samples=5,
    )
    assert res.group_reports[0].pooled_lso_auroc >= 0.0
    # Strict JSON serialization succeeds with allow_nan=False even with high min_site_samples.
    res_nan = audit_feature_signals(
        table,
        y,
        np.array(["A"] * 10 + ["B"] * 10 + ["C"] * 20),
        feature_groups={"G": ["f0"]},
        min_site_samples=25,
        min_stratum_samples=5,
    )
    assert json.loads(json.dumps(res_nan.to_dict(), allow_nan=False))["n_sites"] == 3


def test_signal_audit_fdr_duplicate_non_inflation_eta2_and_findings() -> None:
    assert pynumbra.GroupComparisonRecord is GroupComparisonRecord

    rng = np.random.default_rng(2026)
    n_per_site = 100
    y_a = rng.binomial(1, 0.70, size=n_per_site)
    y_b = rng.binomial(1, 0.30, size=n_per_site)
    y = np.concatenate([y_a, y_b]).astype(np.int64)
    sites = np.array(["SiteA"] * n_per_site + ["SiteB"] * n_per_site)

    f_bio = rng.normal(0.0, 1.0, size=len(y)) + 2.0 * y
    f_shortcut = np.where(sites == "SiteA", 6.0, -6.0) + 0.15 * y + rng.normal(0.0, 0.5, len(y))
    f_noise = rng.normal(0.0, 1.0, size=len(y))

    # Add 5 exact duplicates of f_noise; BH-FDR test count m MUST remain 3 (not 8).
    mat = np.column_stack([f_bio, f_shortcut, f_noise] + [f_noise.copy() for _ in range(5)])
    names = ("f_bio", "f_shortcut", "f_noise", *(f"f_noise_dup{i}" for i in range(5)))
    table = FeatureTable(
        modality="synth",
        sample_ids=tuple(f"S{i:04d}" for i in range(len(y))),
        patient_ids=tuple(f"SECRET_PAT_{i:04d}" for i in range(len(y))),
        feature_names=names,
        values=mat,
    )

    res = audit_feature_signals(table, y, sites)
    by_name = {r.feature_name: r for r in res.feature_reports}

    # Verify BH-FDR matches manual calculation over ONLY the 3 canonical features.
    canon_names = ("f_bio", "f_shortcut", "f_noise")
    canon_p = np.array([by_name[n].within_site_p_value for n in canon_names], dtype=np.float64)
    expected_q = benjamini_hochberg_fdr(canon_p)
    for cname, q_exp in zip(canon_names, expected_q, strict=True):
        q_val = by_name[cname].fdr_q_value
        p_val = by_name[cname].within_site_p_value
        assert q_val is not None
        assert p_val is not None
        assert q_val == pytest.approx(float(q_exp), rel=1e-12)
        assert q_val >= p_val - 1e-15

    # Duplicates inherit exact canonical q-value.
    for i in range(5):
        assert by_name[f"f_noise_dup{i}"].duplicate_of == "f_noise"
        assert by_name[f"f_noise_dup{i}"].fdr_q_value == by_name["f_noise"].fdr_q_value

    # Rank eta2 decomposition cleanly separates biology from site shortcut.
    bio_rec = by_name["f_bio"]
    assert bio_rec.within_site_p_value is not None
    assert bio_rec.label_rank_eta2 is not None
    assert bio_rec.site_rank_eta2 is not None
    assert bio_rec.raw_site_rank_eta2 is not None
    assert bio_rec.within_site_p_value < 1e-6
    assert bio_rec.label_rank_eta2 > 0.35
    assert bio_rec.site_rank_eta2 < 0.05
    assert bio_rec.raw_site_rank_eta2 > bio_rec.site_rank_eta2

    sc_rec = by_name["f_shortcut"]
    assert sc_rec.site_rank_eta2 is not None
    assert sc_rec.label_rank_eta2 is not None
    assert sc_rec.site_rank_eta2 > 0.50
    assert sc_rec.site_rank_eta2 > sc_rec.label_rank_eta2
    assert sc_rec.shortcut_tier == "scanner_shortcut_risk"
    assert any(f.code == "site_rank_effect_dominates" for f in res.findings)

    # Privacy check: zero raw patient IDs in JSON or Findings.
    serialized = json.dumps(res.to_dict(), allow_nan=False)
    assert "SECRET_PAT_" not in serialized
    for finding in res.findings:
        assert "SECRET_PAT_" not in finding.message


def test_signal_audit_baseline_group_paired_bootstrap_and_pooled_vs_lso() -> None:
    rng = np.random.default_rng(99)
    n_patients = 80
    # 2 rows per patient across 2 sites (no cross-site patient leakage).
    pids = np.repeat(np.array([f"PRIVATE_ID_{i:03d}" for i in range(n_patients)]), 2)
    y_pat = np.array([i % 2 for i in range(n_patients)], dtype=np.int64)
    y = np.repeat(y_pat, 2)
    sites = np.repeat(np.array(["SiteA"] * (n_patients // 2) + ["SiteB"] * (n_patients // 2)), 2)

    f_strong = 2.0 * y + rng.normal(0.0, 0.8, size=len(y))
    f_weak = 0.25 * y + rng.normal(0.0, 1.0, size=len(y))
    f_weak2 = 0.20 * y + rng.normal(0.0, 1.0, size=len(y))

    table = FeatureTable(
        modality="synth",
        sample_ids=tuple(f"CASE_{i:04d}" for i in range(len(y))),
        patient_ids=tuple(pids.tolist()),
        feature_names=("f_strong", "f_weak", "f_weak2"),
        values=np.column_stack([f_strong, f_weak, f_weak2]),
    )

    res = audit_feature_signals(
        table,
        y,
        sites,
        feature_groups={
            "WeakBase": ["f_weak"],
            "WeakAlt": ["f_weak2"],
            "StrongCand": ["f_strong"],
        },
        baseline_group="WeakBase",
        compare_pooled_vs_lso=True,
        n_inner_splits=4,
        n_bootstrap=150,
        ci_level=0.95,
        seed=17,
    )
    assert res.baseline_group == "WeakBase"
    groups = {g.group_name: g for g in res.group_reports}
    for g in groups.values():
        assert g.pooled_cv_auroc is not None
        assert g.lso_vs_pooled_delta == pytest.approx(
            g.pooled_lso_auroc - g.pooled_cv_auroc, abs=1e-12
        )

    # 3 lso_vs_pooled_cv + 2 candidate_vs_baseline comparisons.
    cand_comps = {
        (c.group_a, c.group_b): c
        for c in res.group_comparisons
        if c.comparison_kind == "candidate_vs_baseline"
    }
    lso_cv_comps = {
        c.group_a: c for c in res.group_comparisons if c.comparison_kind == "lso_vs_pooled_cv"
    }
    assert set(cand_comps.keys()) == {("WeakAlt", "WeakBase"), ("StrongCand", "WeakBase")}
    assert set(lso_cv_comps.keys()) == {"WeakBase", "WeakAlt", "StrongCand"}

    strong_cmp = cand_comps[("StrongCand", "WeakBase")]
    assert isinstance(strong_cmp, GroupComparisonRecord)
    assert strong_cmp.clustered is True
    assert strong_cmp.n_clusters == n_patients
    assert strong_cmp.delta_auroc > 0.25
    assert strong_cmp.ci_low > 0.0
    assert strong_cmp.two_sided_p_value < 0.05

    weak_cmp = cand_comps[("WeakAlt", "WeakBase")]
    if weak_cmp.ci_low <= 0.0 <= weak_cmp.ci_high:
        assert any(f.code == "group_comparison_not_significant" for f in res.findings)

    # Strict JSON serialization + zero raw patient_id leakage + AuditReport compatibility.
    payload = res.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    assert "PRIVATE_ID_" not in encoded
    for finding in res.findings:
        assert "PRIVATE_ID_" not in finding.message

    report = build_audit_report(
        report_id="signal_audit_test",
        title="Signal Audit Statistical Inference Test",
        signal_audit=res,
        task_type="classification",
    )
    report_json = json.dumps(report.to_dict(), allow_nan=False)
    assert "PRIVATE_ID_" not in report_json
    assert report.sections["signal_audit"]["baseline_group"] == "WeakBase"
    assert len(report.sections["signal_audit"]["group_comparisons"]) == 5


def test_signal_audit_new_validations_and_cv_fallback_warning() -> None:
    rng = np.random.default_rng(5)
    mat = rng.normal(size=(16, 2))
    # Only 2 positive patients while n_inner_splits=4 -> triggers explicit stratification fallback.
    pids = tuple(f"P{i // 2:02d}" for i in range(16))
    y = np.array([1, 1, 1, 1] + [0] * 12, dtype=np.int64)
    sites = np.array(["A"] * 8 + ["B"] * 8)
    table = FeatureTable(
        modality="synth",
        sample_ids=tuple(f"S{i:02d}" for i in range(16)),
        patient_ids=pids,
        feature_names=("f0", "f1"),
        values=mat,
    )

    res = audit_feature_signals(
        table,
        y,
        sites,
        feature_groups={"G0": ["f0"], "G1": ["f1"]},
        baseline_group="G0",
        compare_pooled_vs_lso=True,
        n_inner_splits=4,
        n_bootstrap=30,
        min_site_samples=4,
        min_stratum_samples=2,
        seed=0,
    )
    assert any(f.code == "pooled_cv_stratification_fallback" for f in res.findings)

    # Validation rejections on new keyword-only arguments.
    with pytest.raises(InputError, match="baseline_group"):
        audit_feature_signals(table, y, sites, baseline_group="Missing")
    with pytest.raises(InputError, match="baseline_group"):
        audit_feature_signals(
            table, y, sites, feature_groups={"G0": ["f0"]}, baseline_group="Missing"
        )
    with pytest.raises(InputError, match="baseline_group"):
        audit_feature_signals(table, y, sites, feature_groups={"G0": ["f0"]}, baseline_group=" ")
    with pytest.raises(InputError, match="compare_pooled_vs_lso"):
        audit_feature_signals(table, y, sites, compare_pooled_vs_lso=1)  # type: ignore[arg-type]
    with pytest.raises(InputError, match="n_inner_splits"):
        audit_feature_signals(table, y, sites, n_inner_splits=1)
    with pytest.raises(InputError, match="n_bootstrap"):
        audit_feature_signals(table, y, sites, n_bootstrap=5)
    with pytest.raises(InputError, match="ci_level"):
        audit_feature_signals(table, y, sites, ci_level=0.0)
    with pytest.raises(InputError, match="seed"):
        audit_feature_signals(table, y, sites, seed=True)  # type: ignore[arg-type]
    with pytest.raises(InputError, match="patient_ids"):
        audit_feature_signals(table, y, sites, patient_ids=pids[:-1])
    with pytest.raises(InputError, match="patient_ids"):
        audit_feature_signals(table, y, sites, patient_ids=(" ",) * 16)

    # Non-evaluable baseline group emits group_comparison_skipped warning.
    res_skip = audit_feature_signals(
        table,
        y,
        sites,
        feature_groups={"Empty": ["does_not_exist"], "G0": ["f0"]},
        baseline_group="Empty",
        min_site_samples=4,
        min_stratum_samples=2,
    )
    assert any(f.code == "group_comparison_skipped" for f in res_skip.findings)

    # Shared valid OOF mask yielding single class skips comparison cleanly with warning.
    call_count = {"n": 0}

    def disjoint_site_nan_scorer(_xt: np.ndarray, _yt: np.ndarray, xv: np.ndarray) -> np.ndarray:
        call_count["n"] += 1
        # Make G0 NaN on SiteA and G1 NaN on SiteB -> empty intersection!
        if call_count["n"] in (1, 4):
            return np.full(xv.shape[0], np.nan, dtype=np.float64)
        return np.linspace(0.0, 1.0, xv.shape[0], dtype=np.float64)

    res_disjoint = audit_feature_signals(
        table,
        np.array([0, 1] * 8, dtype=np.int64),
        sites,
        feature_groups={"G0": ["f0"], "G1": ["f1"]},
        baseline_group="G0",
        fit_predict_fn=disjoint_site_nan_scorer,
        min_site_samples=4,
        min_stratum_samples=2,
    )
    assert any(f.code == "group_comparison_skipped" for f in res_disjoint.findings)


def test_signal_audit_strips_table_patient_ids_and_prevents_pooled_cv_leakage() -> None:
    # CA-001 regression: FeatureTable preserves unstripped "P0" and " P0 ";
    # pooled CV grouping and paired bootstrap clustering must both normalize whitespace.
    pids = (*(["P0"] * 5), *([" P0 "] * 5), *(f"P{i}" for i in range(1, 11)))
    y = np.array([i % 2 for i in range(len(pids))], dtype=np.int64)
    sites = np.array(["SiteA"] * 10 + ["SiteB"] * 10)
    rng = np.random.default_rng(7)
    # Encode row index in feature column so instrumented scorer can inspect exact rows.
    f0 = np.arange(len(pids), dtype=np.float64) + 0.01 * rng.normal(size=len(pids))
    table = FeatureTable(
        modality="synth",
        sample_ids=tuple(f"S{i:03d}" for i in range(len(pids))),
        patient_ids=pids,
        feature_names=("f0",),
        values=f0[:, None],
    )

    p0_rows = set(range(10))
    call_idx = {"n": 0}

    def check_no_split_scorer(x_tr: np.ndarray, _y_tr: np.ndarray, x_va: np.ndarray) -> np.ndarray:
        call_idx["n"] += 1
        tr_rows = {round(v) for v in x_tr[:, 0].tolist()}
        va_rows = {round(v) for v in x_va[:, 0].tolist()}
        # First 2 calls are LSO (SiteA/SiteB); next 2 calls are 2-fold pooled CV.
        if call_idx["n"] > 2:
            p0_in_tr = len(tr_rows & p0_rows)
            p0_in_va = len(va_rows & p0_rows)
            assert (p0_in_tr == 0 and p0_in_va == 10) or (p0_in_tr == 10 and p0_in_va == 0)
        return np.linspace(0.0, 1.0, x_va.shape[0], dtype=np.float64)

    res = audit_feature_signals(
        table,
        y,
        sites,
        feature_groups={"G": ["f0"]},
        compare_pooled_vs_lso=True,
        n_inner_splits=2,
        n_bootstrap=20,
        min_site_samples=4,
        min_stratum_samples=2,
        fit_predict_fn=check_no_split_scorer,
        seed=0,
    )
    assert call_idx["n"] == 4
    lso_cv_comp = [c for c in res.group_comparisons if c.comparison_kind == "lso_vs_pooled_cv"]
    assert len(lso_cv_comp) == 1
    assert lso_cv_comp[0].n_clusters == 11  # P0 + P1..P10


def test_signal_audit_lso_vs_pooled_cv_skip_branch() -> None:
    pids = tuple(f"P{i:02d}" for i in range(16))
    y = np.array([0, 1] * 8, dtype=np.int64)
    sites = np.array(["A"] * 8 + ["B"] * 8)
    table = FeatureTable(
        modality="synth",
        sample_ids=tuple(f"S{i:02d}" for i in range(16)),
        patient_ids=pids,
        feature_names=("f0",),
        values=np.arange(16, dtype=np.float64)[:, None],
    )
    call_idx = {"n": 0}

    def nan_on_site_b_in_cv(_xt: np.ndarray, _yt: np.ndarray, xv: np.ndarray) -> np.ndarray:
        call_idx["n"] += 1
        # LSO calls 1 & 2: SiteA (rows 0..7) finite, SiteB (rows 8..15) NaN.
        if call_idx["n"] == 2:
            return np.full(xv.shape[0], np.nan, dtype=np.float64)
        # CV calls 3 & 4: make only SiteB rows finite (rows >= 8) so shared mask is empty
        # while both LSO and pooled CV individually remain two-class!
        if call_idx["n"] > 2:
            return np.where(xv[:, 0] >= 8.0, xv[:, 0], np.nan)
        return np.linspace(0.0, 1.0, xv.shape[0], dtype=np.float64)

    res = audit_feature_signals(
        table,
        y,
        sites,
        feature_groups={"G": ["f0"]},
        compare_pooled_vs_lso=True,
        n_inner_splits=2,
        n_bootstrap=20,
        min_site_samples=4,
        min_stratum_samples=2,
        fit_predict_fn=nan_on_site_b_in_cv,
        seed=0,
    )
    assert any(
        f.code == "group_comparison_skipped" and "LSO-vs-pooled-CV" in f.message
        for f in res.findings
    )
