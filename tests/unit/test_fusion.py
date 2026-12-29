# SPDX-License-Identifier: Apache-2.0
"""Unit tests for leak-free pure-NumPy stacked late-fusion comparator."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
from numpy.typing import NDArray

import pynumbra
from pynumbra import analysis
from pynumbra.analysis import (
    FusionComparisonRecord,
    FusionFoldSummary,
    FusionModelMetrics,
    StackedFusionResult,
    evaluate_stacked_late_fusion,
)
from pynumbra.core.splits import (
    CaseRecord,
    CrossValidationFold,
    CrossValidationPlan,
    NestedSplitFold,
    NestedSplitPlan,
    nested_splits,
)
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import ContractViolationError, InputError


def _make_complementary_cohort(
    *,
    n_per_site: int = 80,
    n_sites: int = 3,
    seed: int = 0,
    repeated_patients: bool = False,
) -> tuple[dict[str, FeatureTable], NDArray[np.int64], list[str]]:
    """Build a synthetic cohort where block B adds strong orthogonal signal to block A."""
    rng = np.random.default_rng(seed)
    total = n_per_site * n_sites
    sites = [f"site_{s}" for s in range(n_sites) for _ in range(n_per_site)]
    sample_ids = tuple(f"CASE_{i:04d}" for i in range(total))
    if repeated_patients:
        # Pair consecutive samples inside each site onto one patient ID.
        patient_ids = tuple(f"PAT_SECRET_{i // 2:04d}" for i in range(total))
    else:
        patient_ids = tuple(f"PAT_SECRET_{i:04d}" for i in range(total))

    # Latent outcome driven equally by two independent axes (A and B).
    z_a = rng.normal(0.0, 1.0, size=total)
    z_b = rng.normal(0.0, 1.0, size=total)
    logits = 1.6 * z_a + 1.8 * z_b
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, probs).astype(np.int64)

    x_a = np.column_stack([z_a + rng.normal(0.0, 0.25, total), rng.normal(0.0, 1.0, total)])
    x_b = np.column_stack([z_b + rng.normal(0.0, 0.25, total), rng.normal(0.0, 1.0, total)])
    x_noise = rng.normal(0.0, 1.0, size=(total, 2))

    blocks = {
        "clinical": FeatureTable(
            modality="clinical",
            sample_ids=sample_ids,
            patient_ids=patient_ids,
            feature_names=("clin_sig", "clin_noise"),
            values=x_a,
        ),
        "omics": FeatureTable(
            modality="omics",
            sample_ids=sample_ids,
            patient_ids=patient_ids,
            feature_names=("omics_sig", "omics_noise"),
            values=x_b,
        ),
        "noise": FeatureTable(
            modality="noise",
            sample_ids=sample_ids,
            patient_ids=patient_ids,
            feature_names=("noise_0", "noise_1"),
            values=x_noise,
        ),
    }
    return blocks, y, sites


def test_top_level_and_analysis_exports() -> None:
    for symbol in (
        "FusionComparisonRecord",
        "FusionFoldSummary",
        "FusionModelMetrics",
        "StackedFusionResult",
        "evaluate_stacked_late_fusion",
    ):
        assert hasattr(pynumbra, symbol)
        assert hasattr(analysis, symbol)


def test_spy_scorer_proves_zero_outer_test_leakage() -> None:
    blocks, y, sites = _make_complementary_cohort(n_per_site=24, n_sites=3, seed=5)
    # Tag every row with a unique fingerprint stored in column 0 of both blocks.
    n = y.size
    tags = np.arange(1, n + 1, dtype=np.float64) * 100.0
    s_ids = blocks["clinical"].sample_ids
    p_ids = blocks["clinical"].patient_ids
    tagged_blocks = {
        "base": FeatureTable(
            modality="base",
            sample_ids=s_ids,
            patient_ids=p_ids,
            feature_names=("tag", "sig"),
            values=np.column_stack([tags, blocks["clinical"].values[:, 0]]),
        ),
        "cand": FeatureTable(
            modality="cand",
            sample_ids=s_ids,
            patient_ids=p_ids,
            feature_names=("tag", "sig"),
            values=np.column_stack([tags, blocks["omics"].values[:, 0]]),
        ),
    }
    records = [
        CaseRecord(
            case_id=s_ids[i],
            patient_id=p_ids[i],
            label=int(y[i]),
            site_id=sites[i],
        )
        for i in range(n)
    ]
    plan = nested_splits(records, outer_strategy="leave_site_out", n_inner_splits=3, seed=11)

    train_calls: list[tuple[set[float], set[float]]] = []

    def spy_scorer(
        x_train: NDArray[np.float64],
        y_train: NDArray[np.int64],
        x_val: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        tr_tags = {float(v) for v in x_train[:, 0]}
        va_tags = {float(v) for v in x_val[:, 0]}
        assert not (tr_tags & va_tags), "Train and val tags must never overlap!"
        train_calls.append((tr_tags, va_tags))
        return x_val[:, 1] * (1.0 if float(np.mean(x_train[y_train == 1, 1])) >= 0.0 else -1.0)

    res = evaluate_stacked_late_fusion(
        tagged_blocks,
        y,
        baseline_block="base",
        split_plan=plan,
        fit_predict_fn=spy_scorer,
        n_bootstrap=40,
        seed=0,
    )
    assert res.n_outer_folds_evaluated == 3
    # Every call for a given site's outer_test must have zero intersection with train tags.
    # For 3 outer folds x 2 blocks x (3 inner + 1 outer refit) = 24 calls.
    assert len(train_calls) == 24
    # Group consecutive calls per outer fold (2 blocks * 4 calls = 8 calls per fold).
    for fold_idx, fold in enumerate(plan.folds):
        outer_test_tags = {tags[int(r.case_id.split("_")[1])] for r in fold.outer_test}
        fold_calls = train_calls[fold_idx * 8 : (fold_idx + 1) * 8]
        for tr_tags, _ in fold_calls:
            assert not (tr_tags & outer_test_tags)


def test_complementary_signal_gain_and_noise_non_gain_and_privacy() -> None:
    blocks, y, sites = _make_complementary_cohort(
        n_per_site=80, n_sites=3, seed=42, repeated_patients=True
    )
    # 1) Complementary signal: clinical + omics beats clinical_only on AUROC & Brier.
    res_gain = evaluate_stacked_late_fusion(
        {"clinical": blocks["clinical"], "omics": blocks["omics"]},
        y,
        baseline_block="clinical",
        site_ids=sites,
        outer_strategy="leave_site_out",
        n_inner_splits=4,
        meta_learner="logistic",
        meta_alpha=1.0,
        n_bootstrap=300,
        seed=7,
    )
    assert isinstance(res_gain, StackedFusionResult)
    assert res_gain.n_outer_folds_evaluated == 3
    assert res_gain.n_outer_folds_skipped == 0
    assert res_gain.n_clusters == y.size // 2
    assert {m.n_samples for m in res_gain.model_metrics} == {y.size}

    a_cmp = res_gain.auroc_comparisons[0]
    b_cmp = res_gain.brier_comparisons[0]
    assert isinstance(a_cmp, FusionComparisonRecord)
    assert a_cmp.model_a == "stacked_fusion"
    assert a_cmp.model_b == "baseline_only"
    assert a_cmp.metric_name == "auroc"
    assert a_cmp.ci_low is not None
    assert a_cmp.ci_low > 0.0
    assert b_cmp.metric_name == "brier_score"
    assert b_cmp.ci_high is not None
    assert b_cmp.ci_high < 0.0
    assert a_cmp.clustered is True
    assert b_cmp.clustered is True

    # Strict RFC-8259 JSON serialization with zero raw patient IDs anywhere.
    encoded = json.dumps(res_gain.to_dict(), allow_nan=False)
    assert "PAT_SECRET_" not in encoded
    for finding in res_gain.findings:
        assert "PAT_SECRET_" not in finding.message

    # 2) Noise candidate: stacked fusion must NOT claim significant AUROC gain.
    res_noise = evaluate_stacked_late_fusion(
        {"clinical": blocks["clinical"], "noise": blocks["noise"]},
        y,
        baseline_block="clinical",
        site_ids=sites,
        outer_strategy="leave_site_out",
        n_inner_splits=4,
        meta_learner="logistic",
        meta_alpha=1.0,
        n_bootstrap=300,
        seed=7,
    )
    codes = {f.code for f in res_noise.findings}
    assert "fusion_no_significant_auroc_gain" in codes or "fusion_auroc_degradation" in codes


def test_ridge_meta_learner_clipping_and_missing_nan_handling() -> None:
    blocks, y, sites = _make_complementary_cohort(n_per_site=40, n_sites=3, seed=19)
    s_ids = blocks["clinical"].sample_ids
    p_ids = blocks["clinical"].patient_ids

    # Inject explicit NaN missingness and an all-NaN candidate block (constant 0 imputed).
    clin_vals = blocks["clinical"].values.copy()
    clin_vals[::5, 0] = np.nan
    all_nan_vals = np.full((y.size, 2), np.nan, dtype=np.float64)

    res_ridge = evaluate_stacked_late_fusion(
        {
            "clinical": FeatureTable(
                modality="clinical",
                sample_ids=s_ids,
                patient_ids=p_ids,
                feature_names=("c0", "c1"),
                values=clin_vals,
            ),
            "omics": blocks["omics"],
            "all_missing": FeatureTable(
                modality="missing",
                sample_ids=s_ids,
                patient_ids=p_ids,
                feature_names=("m0", "m1"),
                values=all_nan_vals,
            ),
        },
        y,
        baseline_block="clinical",
        site_ids=sites,
        meta_learner="ridge",
        meta_alpha=0.1,
        n_inner_splits=3,
        n_bootstrap=60,
        seed=3,
    )
    # Extreme linear predictions with weak L2 ridge trigger clipping notice.
    assert any(f.code == "fusion_ridge_predictions_clipped" for f in res_ridge.findings)
    # All-missing block has zero variance and is dropped cleanly (meta weight is None).
    for rep in res_ridge.fold_reports:
        assert isinstance(rep, FusionFoldSummary)
        assert rep.meta_coefficients["all_missing"] is None
    # Probabilities stay within [0, 1] -> Brier scores valid.
    for m in res_ridge.model_metrics:
        assert isinstance(m, FusionModelMetrics)
        assert m.brier_score is not None
        assert 0.0 <= m.brier_score <= 1.0


def test_shared_outer_test_mask_with_scorer_nans() -> None:
    blocks, y, sites = _make_complementary_cohort(n_per_site=24, n_sites=3, seed=21)
    call_count = 0

    def partial_nan_scorer(
        x_train: NDArray[np.float64],
        y_train: NDArray[np.int64],
        x_val: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        nonlocal call_count
        call_count += 1
        out = x_val[:, 0].copy()
        if float(np.mean(x_train[y_train == 1, 0])) < 0.0:
            out = -out
        # Make the first 2 rows NaN on alternating calls to force mask alignment.
        if call_count % 2 == 0 and out.size >= 2:
            out[:2] = np.nan
        return out

    res = evaluate_stacked_late_fusion(
        {"clinical": blocks["clinical"], "omics": blocks["omics"]},
        y,
        baseline_block="clinical",
        site_ids=sites,
        fit_predict_fn=partial_nan_scorer,
        n_inner_splits=3,
        n_bootstrap=30,
        seed=0,
    )
    # All arms must share the exact same reduced outer-test row count.
    counts = {m.n_samples for m in res.model_metrics}
    assert len(counts) == 1
    assert next(iter(counts)) < y.size


def test_determinism_and_row_permutation_invariance() -> None:
    blocks, y, sites = _make_complementary_cohort(n_per_site=25, n_sites=3, seed=13)
    res_1 = evaluate_stacked_late_fusion(
        {"clinical": blocks["clinical"], "omics": blocks["omics"]},
        y,
        baseline_block="clinical",
        site_ids=sites,
        outer_strategy="group_kfold",
        n_outer_splits=3,
        n_inner_splits=3,
        stratify=True,
        n_bootstrap=40,
        seed=17,
    )

    perm = np.random.default_rng(999).permutation(y.size)
    perm_blocks = {
        name: FeatureTable(
            modality=tbl.modality,
            sample_ids=tuple(tbl.sample_ids[int(i)] for i in perm),
            patient_ids=tuple(tbl.patient_ids[int(i)] for i in perm),
            feature_names=tbl.feature_names,
            values=tbl.values[perm],
        )
        for name, tbl in {"clinical": blocks["clinical"], "omics": blocks["omics"]}.items()
    }
    perm_sites = [sites[int(i)] for i in perm]
    res_2 = evaluate_stacked_late_fusion(
        perm_blocks,
        y[perm],
        baseline_block="clinical",
        site_ids=perm_sites,
        outer_strategy="group_kfold",
        n_outer_splits=3,
        n_inner_splits=3,
        stratify=True,
        n_bootstrap=40,
        seed=17,
    )
    assert res_1.split_digest == res_2.split_digest
    assert res_1.model_metrics[-1].auroc == pytest.approx(res_2.model_metrics[-1].auroc, rel=1e-12)
    assert res_1.model_metrics[-1].brier_score == pytest.approx(
        res_2.model_metrics[-1].brier_score, rel=1e-12
    )


def test_degenerate_folds_single_class_outer_test_and_all_skipped() -> None:
    # Construct 3 sites where site_2 has only positive outcomes (kept in pooled metrics,
    # fold_aurocs['site_site_2'] is None) and inner folds can be single-class.
    s_ids = tuple(f"c{i}" for i in range(18))
    p_ids = tuple(f"p{i}" for i in range(18))
    sites = ["site_0"] * 7 + ["site_1"] * 7 + ["site_2"] * 4
    y = np.array(
        [0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
        dtype=np.int64,
    )
    rng = np.random.default_rng(7)
    blocks = {
        "a": FeatureTable("a", s_ids, p_ids, ("a0",), (y + rng.normal(0, 0.3, 18))[:, None]),
        "b": FeatureTable("b", s_ids, p_ids, ("b0",), (y + rng.normal(0, 0.3, 18))[:, None]),
    }
    res = evaluate_stacked_late_fusion(
        blocks,
        y,
        baseline_block="a",
        site_ids=sites,
        n_inner_splits=3,
        n_bootstrap=20,
        seed=0,
    )
    site_2_folds = [f.fold_id for f in res.fold_reports if f.held_out_site == "site_2"]
    assert len(site_2_folds) == 1
    assert res.model_metrics[-1].fold_aurocs[site_2_folds[0]] is None
    assert res.model_metrics[-1].n_samples == 18

    # Force degenerate inner fold (single-class val) via hand-built NestedSplitPlan.
    # First 6 are 0,0,0,1,1,1; next 6 are 0,0,0,1,1,1
    y_deg = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1], dtype=np.int64)
    recs_deg = [CaseRecord(s_ids[i], p_ids[i], label=int(y_deg[i])) for i in range(12)]
    outer_tr = tuple(recs_deg[:6])
    outer_te = tuple(recs_deg[6:])
    # Inner fold 0 val is all zeros (skipped!); inner fold 1 val has both classes (used).
    inner_plan = CrossValidationPlan(
        strategy="group_kfold",
        folds=(
            CrossValidationFold("in_0", outer_tr[3:], outer_tr[:3]),
            CrossValidationFold(
                "in_1",
                (outer_tr[0], outer_tr[3]),
                (outer_tr[1], outer_tr[2], outer_tr[4], outer_tr[5]),
            ),
        ),
        seed=0,
    )
    plan_mixed = NestedSplitPlan(
        outer_strategy="leave_site_out",
        folds=(NestedSplitFold("f0", outer_tr, outer_te, inner_plan, held_out_site="s0"),),
        n_inner_splits=2,
        seed=0,
    )
    blocks_12 = {
        "a": FeatureTable("a", s_ids[:12], p_ids[:12], ("a0",), y_deg[:, None].astype(np.float64)),
        "b": FeatureTable("b", s_ids[:12], p_ids[:12], ("b0",), y_deg[:, None].astype(np.float64)),
    }
    res_inner_deg = evaluate_stacked_late_fusion(
        blocks_12,
        y_deg,
        baseline_block="a",
        split_plan=plan_mixed,
        n_bootstrap=20,
        seed=0,
    )
    assert any(f.code == "fusion_degenerate_inner_fold" for f in res_inner_deg.findings)
    assert res_inner_deg.n_outer_folds_evaluated == 1
    assert res_inner_deg.fold_reports[0].n_inner_folds_used == 1

    # All outer folds skipped when outer_train is single-class.
    y_all_skip = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    recs_skip = [CaseRecord(s_ids[i], p_ids[i], label=int(y_all_skip[i])) for i in range(12)]
    tr_s = tuple(recs_skip[:6])
    te_s = tuple(recs_skip[6:])
    in_s = CrossValidationPlan(
        strategy="group_kfold",
        folds=(
            CrossValidationFold("i0", tr_s[:3], tr_s[3:]),
            CrossValidationFold("i1", tr_s[3:], tr_s[:3]),
        ),
        seed=0,
    )
    plan_skip = NestedSplitPlan(
        outer_strategy="leave_site_out",
        folds=(NestedSplitFold("f0", tr_s, te_s, in_s, held_out_site="s0"),),
        n_inner_splits=2,
        seed=0,
    )
    res_skip = evaluate_stacked_late_fusion(
        blocks_12,
        y_all_skip,
        baseline_block="a",
        split_plan=plan_skip,
        n_bootstrap=20,
        seed=0,
    )
    codes_skip = {f.code for f in res_skip.findings}
    assert "fusion_degenerate_outer_fold" in codes_skip
    assert "fusion_all_outer_folds_skipped" in codes_skip
    assert res_skip.model_metrics[-1].auroc is None
    assert res_skip.auroc_comparisons == ()
    assert res_skip.brier_comparisons == ()
    assert json.dumps(res_skip.to_dict(), allow_nan=False)

    # Insufficient inner OOF classes -> outer fold skipped with skip_reason.
    in_all_deg = CrossValidationPlan(
        strategy="group_kfold",
        folds=(
            CrossValidationFold("i0", outer_tr[3:], outer_tr[:3]),
            CrossValidationFold("i1", outer_tr[:3], outer_tr[3:]),
        ),
        seed=0,
    )
    plan_in_skip = NestedSplitPlan(
        outer_strategy="leave_site_out",
        folds=(NestedSplitFold("f0", outer_tr, outer_te, in_all_deg, held_out_site="s0"),),
        n_inner_splits=2,
        seed=0,
    )
    res_in_skip = evaluate_stacked_late_fusion(
        blocks_12,
        y_deg,
        baseline_block="a",
        split_plan=plan_in_skip,
        n_bootstrap=20,
        seed=0,
    )
    assert res_in_skip.fold_reports[0].skip_reason == "insufficient_inner_oof_classes"
    assert any(f.code == "fusion_all_outer_folds_skipped" for f in res_in_skip.findings)


def test_degradation_and_calibration_drift_findings() -> None:
    rng = np.random.default_rng(77)
    n = 90
    s_ids = tuple(f"s{i}" for i in range(n))
    p_ids = tuple(f"p{i}" for i in range(n))
    sites = ["A"] * 30 + ["B"] * 30 + ["C"] * 30
    y = rng.integers(0, 2, size=n).astype(np.int64)
    # Candidate is pure inverted noise on outer_test but appears helpful inside train?
    # Simpler: provide a custom scorer that makes block 'cand' severely anti-correlated on test.
    base_sig = y * 2.0 - 1.0 + rng.normal(0.0, 0.5, n)
    cand_sig = -(y * 2.0 - 1.0) * 1.5
    blocks = {
        "base": FeatureTable("base", s_ids, p_ids, ("b0",), base_sig[:, None]),
        "cand": FeatureTable(
            "cand", s_ids, p_ids, ("c0",), np.asarray(cand_sig[:, None], dtype=np.float64)
        ),
    }

    def flip_on_val_scorer(
        x_train: NDArray[np.float64],
        y_train: NDArray[np.int64],
        x_val: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        # Identify block by column variance magnitude: base has noise added (lower |x| mean on y=1),
        # cand is exact +/-1.5. Base stays accurate; cand looks great in inner folds and inverts
        # on outer refits so stacked_fusion degrades significantly relative to baseline.
        sign = 1.0 if float(np.mean(x_train[y_train == 1, 0])) >= 0 else -1.0
        is_cand = bool(np.allclose(np.abs(x_train[:, 0]), 1.5))
        if is_cand and x_train.shape[0] >= 50:
            return -x_val[:, 0] * sign * 3.0
        return x_val[:, 0] * sign

    res = evaluate_stacked_late_fusion(
        blocks,
        y,
        baseline_block="base",
        site_ids=sites,
        fit_predict_fn=flip_on_val_scorer,
        n_inner_splits=3,
        n_bootstrap=100,
        seed=0,
    )
    codes = {f.code for f in res.findings}
    assert "fusion_auroc_degradation" in codes
    assert "fusion_brier_degradation" in codes
    assert "fusion_calibration_drift" in codes


def test_validation_rejections_and_split_plan_checks() -> None:
    blocks, y, sites = _make_complementary_cohort(n_per_site=12, n_sites=2, seed=1)
    b_a = blocks["clinical"]
    b_b = blocks["omics"]

    with pytest.raises(InputError, match="mapping"):
        evaluate_stacked_late_fusion([b_a, b_b], y, baseline_block="a")  # type: ignore[arg-type]
    with pytest.raises(InputError, match="at least 2 blocks"):
        evaluate_stacked_late_fusion({"a": b_a}, y, baseline_block="a", site_ids=sites)
    with pytest.raises(InputError, match="baseline_block"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b}, y, baseline_block="missing", site_ids=sites
        )
    bad_vals = b_b.values.copy()
    bad_vals[0, 0] = float("inf")
    with pytest.raises(ContractViolationError, match="infinite"):
        FeatureTable("b", b_b.sample_ids, b_b.patient_ids, b_b.feature_names, bad_vals)
    with pytest.raises(ContractViolationError, match="sample_ids"):
        evaluate_stacked_late_fusion(
            {
                "a": b_a,
                "b": FeatureTable(
                    "b",
                    tuple(reversed(b_b.sample_ids)),
                    b_b.patient_ids,
                    b_b.feature_names,
                    b_b.values,
                ),
            },
            y,
            baseline_block="a",
            site_ids=sites,
        )
    with pytest.raises(ContractViolationError, match="patient_ids"):
        evaluate_stacked_late_fusion(
            {
                "a": b_a,
                "b": FeatureTable(
                    "b",
                    b_b.sample_ids,
                    tuple(reversed(b_b.patient_ids)),
                    b_b.feature_names,
                    b_b.values,
                ),
            },
            y,
            baseline_block="a",
            site_ids=sites,
        )
    with pytest.raises(InputError, match="meta_learner"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            y,
            baseline_block="a",
            site_ids=sites,
            meta_learner="svm",  # type: ignore[arg-type]
        )
    with pytest.raises(InputError, match="meta_alpha"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b}, y, baseline_block="a", site_ids=sites, meta_alpha=0.0
        )
    with pytest.raises(InputError, match="meta_alpha"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            y,
            baseline_block="a",
            site_ids=sites,
            meta_alpha=True,  # type: ignore[arg-type]
        )
    with pytest.raises(InputError, match="site_ids is required"):
        evaluate_stacked_late_fusion({"a": b_a, "b": b_b}, y, baseline_block="a")
    with pytest.raises(InputError, match="ci_level"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b}, y, baseline_block="a", site_ids=sites, ci_level=1.0
        )
    with pytest.raises(InputError, match="stratify"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            y,
            baseline_block="a",
            site_ids=sites,
            stratify=1,  # type: ignore[arg-type]
        )
    with pytest.raises(InputError, match="fit_predict_fn"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            y,
            baseline_block="a",
            site_ids=sites,
            fit_predict_fn="bad",  # type: ignore[arg-type]
        )

    # Supply mismatched split_plan patient_id (must NOT echo raw patient_id).
    recs_bad_pid = [
        CaseRecord(
            case_id=b_a.sample_ids[i], patient_id=f"WRONG_{i}", label=int(y[i]), site_id=sites[i]
        )
        for i in range(y.size)
    ]
    bad_plan = nested_splits(recs_bad_pid, outer_strategy="leave_site_out", n_inner_splits=2)
    with pytest.raises(ContractViolationError, match="patient_id mismatch") as exc_info:
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b}, y, baseline_block="a", split_plan=bad_plan
        )
    assert "PAT_SECRET_" not in str(exc_info.value)

    # Duplicate outer_test case_id across outer folds.
    recs_ok = [
        CaseRecord(
            case_id=b_a.sample_ids[i],
            patient_id=b_a.patient_ids[i],
            label=int(y[i]),
            site_id=sites[i],
        )
        for i in range(y.size)
    ]
    good_plan = nested_splits(recs_ok, outer_strategy="leave_site_out", n_inner_splits=2)
    dup_plan = NestedSplitPlan(
        outer_strategy="leave_site_out",
        folds=(good_plan.folds[0], good_plan.folds[0]),
        n_inner_splits=2,
        seed=0,
    )
    with pytest.raises(ContractViolationError, match="Duplicate outer_test case_id"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b}, y, baseline_block="a", split_plan=dup_plan
        )

    # Cross-fold outer_test patient overlap.
    shared_pid = "PAT_SHARED"
    s4 = ("c0", "c1", "c2", "c3", "c4", "c5")
    p4 = (shared_pid, shared_pid, "P1", "P2", "P3", "P4")
    r_ov = [CaseRecord(s4[i], p4[i], label=i % 2) for i in range(6)]
    in_ov = CrossValidationPlan(
        "group_kfold",
        (
            CrossValidationFold("i0", (r_ov[2], r_ov[3]), (r_ov[4], r_ov[5])),
            CrossValidationFold("i1", (r_ov[4], r_ov[5]), (r_ov[2], r_ov[3])),
        ),
        seed=0,
    )
    f_a = NestedSplitFold("fa", (r_ov[2], r_ov[3], r_ov[4], r_ov[5]), (r_ov[0],), in_ov)
    f_b = NestedSplitFold("fb", (r_ov[2], r_ov[3], r_ov[4], r_ov[5]), (r_ov[1],), in_ov)
    ov_plan = NestedSplitPlan("leave_site_out", (f_a, f_b), n_inner_splits=2, seed=0)
    tbl_ov = FeatureTable("m", s4, p4, ("f0",), np.arange(6, dtype=np.float64)[:, None])
    with pytest.raises(ContractViolationError, match="multiple outer folds"):
        evaluate_stacked_late_fusion(
            {"a": tbl_ov, "b": tbl_ov},
            np.array([0, 1, 0, 1, 0, 1]),
            baseline_block="a",
            split_plan=ov_plan,
        )


def test_fusion_blocked_extras_pure_numpy_subprocess_smoke() -> None:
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
        if fullname.split(".")[0] in blocked:
            raise ImportError(f"Blocked optional package: {fullname}")
        return None
sys.meta_path.insert(0, Blocker())

import json
import numpy as np
from pynumbra.core.tabular import FeatureTable
from pynumbra.analysis.fusion import evaluate_stacked_late_fusion

rng = np.random.default_rng(0)
n = 30
y = np.array([0, 1] * 15, dtype=np.int64)
sites = ["A"] * 15 + ["B"] * 15
s_ids = tuple(f"s{i}" for i in range(n))
p_ids = tuple(f"p{i}" for i in range(n))
t1 = FeatureTable("m1", s_ids, p_ids, ("x0",), (y + rng.normal(0, 0.5, n))[:, None])
t2 = FeatureTable("m2", s_ids, p_ids, ("x1",), (y + rng.normal(0, 0.5, n))[:, None])
res = evaluate_stacked_late_fusion(
    {"m1": t1, "m2": t2},
    y,
    baseline_block="m1",
    site_ids=sites,
    n_inner_splits=2,
    n_bootstrap=20,
    seed=0,
)
assert json.dumps(res.to_dict(), allow_nan=False)
for mod in blocked:
    assert mod not in sys.modules, f"{mod} unexpectedly imported"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_additional_validation_and_edge_branches() -> None:
    blocks, y, sites = _make_complementary_cohort(n_per_site=12, n_sites=2, seed=2)
    b_a = blocks["clinical"]
    b_b = blocks["omics"]

    with pytest.raises(InputError, match="non-empty"):
        evaluate_stacked_late_fusion({"": b_a, "b": b_b}, y, baseline_block="b", site_ids=sites)
    with pytest.raises(InputError, match="FeatureTable"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": "not_a_table"},  # type: ignore[dict-item]
            y,
            baseline_block="a",
            site_ids=sites,
        )
    with pytest.raises(InputError, match="baseline_block"):
        evaluate_stacked_late_fusion({"a": b_a, "b": b_b}, y, baseline_block=" ", site_ids=sites)
    with pytest.raises(InputError, match="y_true length"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b}, y[:-1], baseline_block="a", site_ids=sites
        )
    with pytest.raises(InputError, match="y_true"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b}, np.full(y.size, 2), baseline_block="a", site_ids=sites
        )
    with pytest.raises(InputError, match="y_true"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            np.zeros(y.size, dtype=np.int64),
            baseline_block="a",
            site_ids=sites,
        )
    with pytest.raises(InputError, match="y_true"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b}, y[:, None], baseline_block="a", site_ids=sites
        )
    with pytest.raises(InputError, match="y_true"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            ["bad"] * y.size,  # type: ignore[arg-type]
            baseline_block="a",
            site_ids=sites,
        )
    with pytest.raises(InputError, match="ci_level"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            y,
            baseline_block="a",
            site_ids=sites,
            ci_level=True,  # type: ignore[arg-type]
        )
    with pytest.raises(InputError, match="outer_strategy"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            y,
            baseline_block="a",
            site_ids=sites,
            outer_strategy="random",  # type: ignore[arg-type]
        )
    with pytest.raises(InputError, match="n_bootstrap"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            y,
            baseline_block="a",
            site_ids=sites,
            n_bootstrap=True,  # type: ignore[arg-type]
        )
    with pytest.raises(InputError, match="site_ids"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b}, y, baseline_block="a", site_ids=sites[:-1]
        )
    with pytest.raises(InputError, match="non-empty strings"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b}, y, baseline_block="a", site_ids=[" "] * y.size
        )
    with pytest.raises(ContractViolationError, match="NestedSplitPlan"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            y,
            baseline_block="a",
            split_plan="bad",  # type: ignore[arg-type]
        )

    # Boolean y_true is accepted and matches integer {0, 1}.
    res_bool = evaluate_stacked_late_fusion(
        {"a": b_a, "b": b_b},
        y.astype(bool),
        baseline_block="a",
        site_ids=sites,
        outer_strategy="group_kfold",
        n_outer_splits=2,
        n_inner_splits=2,
        n_bootstrap=20,
        seed=0,
    )
    assert res_bool.n_outer_folds_evaluated == 2

    # Unknown case_id in split_plan raises ContractViolationError.
    recs_unk = [
        CaseRecord(
            case_id=f"UNK_{i}", patient_id=b_a.patient_ids[i], label=int(y[i]), site_id=sites[i]
        )
        for i in range(y.size)
    ]
    unk_plan = nested_splits(recs_unk, outer_strategy="leave_site_out", n_inner_splits=2)
    with pytest.raises(ContractViolationError, match="unknown case_id"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b}, y, baseline_block="a", split_plan=unk_plan
        )

    # Constant base scorer returning identical values exercises intercept-only meta path.
    def const_scorer(
        _x_tr: NDArray[np.float64],
        _y_tr: NDArray[np.int64],
        x_val: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        return np.full(x_val.shape[0], 0.3, dtype=np.float64)

    res_const = evaluate_stacked_late_fusion(
        {"a": b_a, "b": b_b},
        y,
        baseline_block="a",
        site_ids=sites,
        fit_predict_fn=const_scorer,
        meta_learner="ridge",
        n_inner_splits=2,
        n_bootstrap=20,
        seed=0,
    )
    assert res_const.fold_reports[0].meta_coefficients["a"] is None
    assert res_const.fold_reports[0].meta_coefficients["b"] is None

    # Scorer returning wrong shape raises ContractViolationError.
    def bad_shape_scorer(
        _x_tr: NDArray[np.float64],
        _y_tr: NDArray[np.int64],
        x_val: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        return np.zeros(x_val.shape[0] + 1, dtype=np.float64)

    with pytest.raises(ContractViolationError, match="1D array"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            y,
            baseline_block="a",
            site_ids=sites,
            fit_predict_fn=bad_shape_scorer,
            n_inner_splits=2,
            n_bootstrap=20,
            seed=0,
        )


def test_ca001_ca003_ca004_regressions() -> None:
    blocks, y, sites = _make_complementary_cohort(n_per_site=12, n_sites=2, seed=4)
    b_a = blocks["clinical"]
    b_b = blocks["omics"]

    # CA-001: reject string/bytes and complex y_true before float64 coercion.
    with pytest.raises(InputError, match="strings"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            ["0" if int(v) == 0 else "1" for v in y],  # type: ignore[arg-type]
            baseline_block="a",
            site_ids=sites,
            n_bootstrap=10,
        )
    with pytest.raises(InputError, match="strings"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            np.array([0, "1", *y[2:].tolist()], dtype=object),
            baseline_block="a",
            site_ids=sites,
            n_bootstrap=10,
        )
    with pytest.raises(InputError, match="complex"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            y.astype(np.complex128),  # type: ignore[arg-type]
            baseline_block="a",
            site_ids=sites,
            n_bootstrap=10,
        )

    # CA-003: reject negative seed with explicit InputError (not raw ValueError).
    with pytest.raises(InputError, match="seed"):
        evaluate_stacked_late_fusion(
            {"a": b_a, "b": b_b},
            y,
            baseline_block="a",
            site_ids=sites,
            n_bootstrap=10,
            seed=-1,
        )

    # CA-004: reject sample_ids that collide after stripping whitespace.
    s_ws = ("s1", " s1 ", "s2", "s3")
    p_ws = ("p1", "p2", "p3", "p4")
    tbl_ws = FeatureTable("m", s_ws, p_ws, ("f0",), np.arange(4, dtype=np.float64)[:, None])
    recs_ws = [
        CaseRecord(case_id="s1", patient_id="p1", label=0),
        CaseRecord(case_id="s2", patient_id="p3", label=1),
        CaseRecord(case_id="s3", patient_id="p4", label=0),
    ]
    plan_ws = NestedSplitPlan(
        outer_strategy="leave_site_out",
        folds=(
            NestedSplitFold(
                "f0",
                (recs_ws[0], recs_ws[1]),
                (recs_ws[2],),
                CrossValidationPlan(
                    "group_kfold",
                    (
                        CrossValidationFold("i0", (recs_ws[0],), (recs_ws[1],)),
                        CrossValidationFold("i1", (recs_ws[1],), (recs_ws[0],)),
                    ),
                    seed=0,
                ),
            ),
        ),
        n_inner_splits=2,
        seed=0,
    )
    with pytest.raises(ContractViolationError, match="stripping whitespace"):
        evaluate_stacked_late_fusion(
            {"a": tbl_ws, "b": tbl_ws},
            np.array([0, 1, 1, 0], dtype=np.int64),
            baseline_block="a",
            split_plan=plan_ws,
            n_bootstrap=10,
        )
