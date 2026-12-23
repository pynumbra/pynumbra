# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json

import numpy as np
import pytest

from pynumbra.analysis import (
    FeatureSignalRecord,
    GroupSignalRecord,
    SignalAuditResult,
    audit_feature_signals,
    default_balanced_ridge_scorer,
    find_exact_duplicate_features,
)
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
