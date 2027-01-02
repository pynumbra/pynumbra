# SPDX-License-Identifier: Apache-2.0
"""Parity, leakage, provenance, and end-to-end tests for ADR-0032 PR 1."""

from __future__ import annotations

import csv
import importlib.abc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pynumbra
from pynumbra.analysis.decision_stability import (
    DecisionPolicy,
    DecisionTierRule,
    ThresholdCondition,
)
from pynumbra.analysis.interventions import evaluate_perturbation_stability
from pynumbra.analysis.signal_audit import audit_feature_signals, default_balanced_ridge_scorer
from pynumbra.analysis.uncertainty import (
    calibration_metrics,
    fit_probability_recalibrator,
    selective_classification_curve,
)
from pynumbra.core.cohort_audit import CohortRow, audit_cohort_integrity
from pynumbra.core.splits import CaseRecord, leave_site_out_splits
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import ContractViolationError, InputError, UnsupportedInputError
from pynumbra.evaluation.classification import bootstrap_classification_ci, evaluate_classification
from pynumbra.evaluation.decision import decision_curve_analysis, survival_decision_curve_analysis
from pynumbra.evaluation.external import evaluate_site_classification, evaluate_site_survival
from pynumbra.evaluation.survival import (
    apply_survival_recalibrator,
    compute_kaplan_meier,
    evaluate_horizon_survival_calibration,
    evaluate_survival,
    fit_survival_recalibrator,
)
from pynumbra.models.contracts import (
    ModelCapability,
    ModelSpec,
    ModelTask,
    PredictionBundle,
    TargetSpec,
)
from pynumbra.workflow import (
    AuditBundle,
    AuditWorkflow,
    CohortDataset,
    render_audit_report_figures,
    run_oof_survival_recalibration,
)


class _DuckFrame:
    """Minimal DataFrame-like protocol wrapper with zero pandas import."""

    def __init__(self, columns: dict[str, Any]) -> None:
        self._columns = columns
        self.columns = list(columns.keys())

    def __getitem__(self, key: str) -> Any:
        return self._columns[key]


def _make_survival_data(n_per_site: int = 24, seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sites = ("site_a", "site_b", "site_c")
    case_ids: list[str] = []
    patient_ids: list[str] = []
    site_ids: list[str] = []
    feats = []
    times: list[float] = []
    events: list[int] = []
    risk_scores: list[float] = []
    pred_surv_24: list[float] = []

    idx = 0
    for s_idx, site in enumerate(sites):
        for k in range(n_per_site):
            case_ids.append(f"CASE_{idx:03d}")
            # Deliberately create repeated-sample patients (2 rows per patient).
            patient_ids.append(f"PAT_{s_idx}_{k // 2:02d}")
            site_ids.append(site)
            f0 = float(rng.normal(0.0 + 0.5 * s_idx, 1.0))
            f1 = float(rng.normal(0.0, 1.0))
            f2 = float(rng.normal(0.2 * f0, 0.8))
            feats.append([f0, f1, f2])
            risk = float(0.9 * f0 - 0.5 * f1 + 0.25 * s_idx + rng.normal(0.0, 0.2))
            base_time = 28.0 * np.exp(-0.45 * risk) + float(rng.uniform(2.0, 10.0))
            ev = 1 if (k % 3 != 0) else 0
            t_val = float(max(6.0, base_time * 0.9)) if ev == 0 else float(max(2.0, base_time))
            times.append(t_val)
            events.append(ev)
            risk_scores.append(risk)
            p_s = float(np.clip(np.exp(-np.exp(-0.3 + 0.7 * risk)), 0.02, 0.98))
            pred_surv_24.append(p_s)
            idx += 1

    feat_arr = np.asarray(feats, dtype=np.float64)
    return {
        "case_id": case_ids,
        "patient_id": patient_ids,
        "site_id": site_ids,
        "follow_up_months": np.asarray(times, dtype=np.float64),
        "event_observed": np.asarray(events, dtype=np.int64),
        "feat_0": feat_arr[:, 0],
        "feat_1": feat_arr[:, 1],
        "feat_2": feat_arr[:, 2],
        "risk_score": np.asarray(risk_scores, dtype=np.float64),
        "pred_surv_24": np.asarray(pred_surv_24, dtype=np.float64),
    }


def _make_classification_data(n_per_site: int = 36, seed: int = 11) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sites = ("site_a", "site_b", "site_c")
    case_ids: list[str] = []
    patient_ids: list[str] = []
    site_ids: list[str] = []
    labels: list[int] = []
    rows = []
    scores: list[float] = []

    idx = 0
    for s_idx, site in enumerate(sites):
        for k in range(n_per_site):
            case_ids.append(f"CASE_{idx:03d}")
            patient_ids.append(f"PAT_{s_idx}_{k // 2:02d}")
            site_ids.append(site)
            y = int((k // 2) % 2)
            labels.append(y)
            shift = 1.6 * s_idx
            a0 = float(rng.normal((1.4 if y else -1.4) + shift, 0.9))
            a1 = float(rng.normal((0.9 if y else -0.9) - 0.5 * shift, 0.9))
            b0 = float(rng.normal((0.7 if y else -0.7) + 0.3 * shift, 1.0))
            b1 = float(rng.normal((0.6 if y else -0.6), 1.0))
            c0 = float(rng.normal(0.5 if y else -0.5, 1.1))
            rows.append([a0, a1, b0, b1, c0])
            logit_s = 1.2 * (y * 2 - 1) + 0.4 * (s_idx - 1) + float(rng.normal(0.0, 0.7))
            scores.append(float(1.0 / (1.0 + np.exp(-logit_s))))
            idx += 1

    mat = np.asarray(rows, dtype=np.float64)
    return {
        "case_id": case_ids,
        "patient_id": patient_ids,
        "site_id": site_ids,
        "target": np.asarray(labels, dtype=np.int64),
        "a0": mat[:, 0],
        "a1": mat[:, 1],
        "b0": mat[:, 2],
        "b1": mat[:, 3],
        "c0": mat[:, 4],
        "oof_prob": np.asarray(scores, dtype=np.float64),
    }


def test_top_level_exports_present() -> None:
    assert pynumbra.CohortDataset is CohortDataset
    assert pynumbra.AuditWorkflow is AuditWorkflow
    assert pynumbra.AuditBundle is AuditBundle
    for name in ("CohortDataset", "AuditWorkflow", "AuditBundle"):
        assert name in pynumbra.__all__


def test_workflow_1_survival_bit_exact_parity() -> None:
    raw = _make_survival_data()
    df = _DuckFrame(raw)
    dca_grid = np.linspace(0.10, 0.80, 8)
    horizon = 24.0

    # Tier-3 workflow.
    cohort = CohortDataset.from_dataframe(
        df,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        time_col="follow_up_months",
        event_col="event_observed",
        feature_cols=("feat_0", "feat_1", "feat_2"),
        time_unit="months",
    )
    plan = cohort.cv_plan(strategy="leave_site_out")
    bundle = (
        AuditWorkflow(cohort, plan=plan, seed=0, workflow_name="survival_parity")
        .audit_cohort()
        .evaluate_survival(
            risk_scores=raw["risk_score"],
            predicted_survival=raw["pred_surv_24"],
            horizon_time=horizon,
            recalibrate="oof_slope_intercept",
            dca_thresholds=dca_grid,
            n_bootstrap=200,
        )
        .compile(report_id="surv_parity", title="Survival Parity", run_id="surv_run_01")
    )

    # Manual Tier-1/Tier-2 pipeline.
    rows = [
        CohortRow(
            case_id=raw["case_id"][i],
            patient_id=raw["patient_id"][i],
            site_id=raw["site_id"][i],
            label=int(raw["event_observed"][i]),
            metadata={
                "feat_0": float(raw["feat_0"][i]),
                "feat_1": float(raw["feat_1"][i]),
                "feat_2": float(raw["feat_2"][i]),
            },
        )
        for i in range(len(raw["case_id"]))
    ]
    manual_audit = audit_cohort_integrity(rows)
    records = [
        CaseRecord(
            case_id=raw["case_id"][i],
            patient_id=raw["patient_id"][i],
            site_id=raw["site_id"][i],
        )
        for i in range(len(raw["case_id"]))
    ]
    manual_plan = leave_site_out_splits(records)
    idx_map = {cid: i for i, cid in enumerate(raw["case_id"])}
    manual_oof = np.empty_like(raw["pred_surv_24"])
    for fold in manual_plan.folds:
        tr = np.asarray([idx_map[r.case_id] for r in fold.train], dtype=np.int64)
        te = np.asarray([idx_map[r.case_id] for r in fold.test], dtype=np.int64)
        rec = fit_survival_recalibrator(
            raw["follow_up_months"][tr],
            raw["event_observed"][tr],
            raw["risk_score"][tr],
            horizon_time=horizon,
            predicted_survival=raw["pred_surv_24"][tr],
            method="slope_intercept",
        )
        manual_oof[te] = apply_survival_recalibrator(
            rec,
            raw["risk_score"][te],
            predicted_survival=raw["pred_surv_24"][te],
        )
    manual_km = compute_kaplan_meier(
        raw["follow_up_months"], raw["event_observed"], time_unit="months"
    )
    manual_surv = evaluate_survival(
        raw["follow_up_months"],
        raw["event_observed"],
        raw["risk_score"],
        survival_probs_by_horizon={horizon: manual_oof},
    )
    manual_cal = evaluate_horizon_survival_calibration(
        raw["follow_up_months"], raw["event_observed"], manual_oof, horizon_time=horizon
    )
    manual_dca = survival_decision_curve_analysis(
        raw["follow_up_months"],
        raw["event_observed"],
        1.0 - manual_oof,
        horizon_time=horizon,
        thresholds=dca_grid,
    )
    manual_site = evaluate_site_survival(
        raw["follow_up_months"],
        raw["event_observed"],
        raw["risk_score"],
        raw["site_id"],
        patient_ids=raw["patient_id"],
        predicted_survival=manual_oof,
        horizon_time=horizon,
        n_bootstrap=200,
        seed=0,
    )

    assert bundle.cohort_audit is not None
    assert bundle.cohort_audit.to_dict() == manual_audit.to_dict()
    assert bundle.oof_recalibrated_survival is not None
    np.testing.assert_array_equal(bundle.oof_recalibrated_survival, manual_oof)
    assert bundle.kaplan_meier is not None
    assert bundle.kaplan_meier.to_dict() == manual_km.to_dict()
    assert bundle.survival is not None
    assert bundle.survival.to_dict() == manual_surv.to_dict()
    assert bundle.survival_calibration is not None
    assert bundle.survival_calibration.to_dict() == manual_cal.to_dict()
    assert bundle.survival_decision_curve is not None
    assert bundle.survival_decision_curve.to_dict() == manual_dca.to_dict()
    assert bundle.site_survival is not None
    assert bundle.site_survival.to_dict() == manual_site.to_dict()
    assert bundle.run_manifest.parameters["horizon_source"] == "explicit"
    assert bundle.run_manifest.parameters["recalibration_fit_scope"] == "oof_train_folds"
    assert bundle.run_manifest.split_digest == manual_plan.digest()


def test_workflow_2_classification_bit_exact_parity() -> None:
    raw = _make_classification_data()
    cohort = CohortDataset.from_dataframe(
        raw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        label_col="target",
        feature_blocks={"blk_a": ("a0", "a1"), "blk_b": ("b0", "b1"), "clin": ("c0",)},
    )
    plan = cohort.cv_plan(strategy="leave_site_out")
    dca_grid = np.linspace(0.15, 0.85, 8)
    covs = (0.5, 0.75, 1.0)

    bundle = (
        AuditWorkflow(cohort, plan=plan, seed=0, workflow_name="cls_parity")
        .audit_signals(baseline_group="clin", fit_predict_fn=default_balanced_ridge_scorer)
        .evaluate_classification(
            scores=raw["oof_prob"],
            recalibrate="oof_platt",
            dca_thresholds=dca_grid,
            abstention_coverages=covs,
            n_bootstrap=200,
        )
        .compile(report_id="cls_parity", title="Classification Parity", run_id="cls_run_01")
    )

    # Manual Tier-1/Tier-2 pipeline.
    table = cohort.table
    manual_signal = audit_feature_signals(
        table,
        raw["target"],
        raw["site_id"],
        feature_groups={"blk_a": ("a0", "a1"), "blk_b": ("b0", "b1"), "clin": ("c0",)},
        baseline_group="clin",
        fit_predict_fn=default_balanced_ridge_scorer,
        patient_ids=raw["patient_id"],
        seed=0,
    )
    idx_map = {cid: i for i, cid in enumerate(raw["case_id"])}
    oof_cal = np.empty_like(raw["oof_prob"])
    for fold in plan.folds:
        tr = np.asarray([idx_map[r.case_id] for r in fold.train], dtype=np.int64)
        te = np.asarray([idx_map[r.case_id] for r in fold.test], dtype=np.int64)
        rec = fit_probability_recalibrator(raw["oof_prob"][tr], raw["target"][tr], method="platt")
        oof_cal[te] = rec.transform(raw["oof_prob"][te])

    manual_cls = evaluate_classification(
        raw["target"], oof_cal, threshold=0.5, probabilities_calibrated=True
    )
    manual_ci = bootstrap_classification_ci(
        raw["target"], oof_cal, patient_ids=raw["patient_id"], n_bootstrap=200, seed=0
    )
    manual_cal = calibration_metrics(oof_cal, raw["target"], n_bins=10)
    manual_dca = decision_curve_analysis(raw["target"], oof_cal, thresholds=dca_grid)
    manual_sel = selective_classification_curve(
        raw["target"], oof_cal, threshold=0.5, coverages=covs
    )
    manual_site = evaluate_site_classification(
        raw["target"],
        oof_cal,
        raw["site_id"],
        patient_ids=raw["patient_id"],
        n_bootstrap=200,
        seed=0,
        probabilities_calibrated=True,
    )

    assert bundle.signal_audit is not None
    assert bundle.signal_audit.to_dict() == manual_signal.to_dict()
    assert bundle.oof_classification_scores is not None
    np.testing.assert_array_equal(bundle.oof_classification_scores, oof_cal)
    assert bundle.classification is not None
    assert bundle.classification.to_dict() == manual_cls.to_dict()
    assert bundle.classification_ci is not None
    assert bundle.classification_ci.to_dict() == manual_ci.to_dict()
    assert bundle.calibration is not None
    assert bundle.calibration.to_dict() == manual_cal.to_dict()
    assert bundle.decision_curve is not None
    assert bundle.decision_curve.to_dict() == manual_dca.to_dict()
    assert bundle.selective_classification is not None
    assert bundle.selective_classification.to_dict() == manual_sel.to_dict()
    assert bundle.site_classification is not None
    assert bundle.site_classification.to_dict() == manual_site.to_dict()
    assert bundle.run_manifest.parameters["recalibration_source"] == "precomputed_oof_scores"
    assert bundle.run_manifest.parameters["signal_audit_feature_source"] == "raw_cohort_table"


def test_combat_isolation_split_only_and_fold_scoped() -> None:
    raw = _make_classification_data()
    cohort = CohortDataset.from_dataframe(
        raw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        label_col="target",
        feature_blocks={"blk_a": ("a0", "a1"), "blk_b": ("b0", "b1")},
    )
    cv_plan = cohort.cv_plan(strategy="group_kfold", n_splits=3, stratify=True, seed=0)
    with pytest.raises(ContractViolationError, match="SplitAssignment"):
        cohort.harmonize_combat(cv_plan)  # type: ignore[arg-type]

    nested = cohort.nested_plan(outer_strategy="group_kfold", n_outer_splits=3, n_inner_splits=2)
    with pytest.raises(ContractViolationError, match="SplitAssignment"):
        cohort.harmonize_combat(nested)  # type: ignore[arg-type]

    split = cohort.split(train_fraction=0.6, val_fraction=0.2, test_fraction=0.2, stratify=True)
    harm_ds, params_orig = cohort.harmonize_combat(split)
    assert harm_ds.provenance["combat_fit_scope"] == "split_train_only"
    assert set(harm_ds.blocks.keys()) == {"blk_a", "blk_b"}

    # Mutate held-out test rows severely and prove ComBat fit parameters are bit-identical.
    raw_mut = {k: (v.copy() if isinstance(v, np.ndarray) else list(v)) for k, v in raw.items()}
    test_set = set(split.case_ids("test"))
    for i, cid in enumerate(raw_mut["case_id"]):
        if cid in test_set:
            raw_mut["a0"][i] = 500.0
            raw_mut["b1"][i] = -500.0
    cohort_mut = CohortDataset.from_dataframe(
        raw_mut,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        label_col="target",
        feature_blocks={"blk_a": ("a0", "a1"), "blk_b": ("b0", "b1")},
    )
    _harm_mut, params_mut = cohort_mut.harmonize_combat(split)
    np.testing.assert_array_equal(params_orig.grand_mean, params_mut.grand_mean)
    np.testing.assert_array_equal(params_orig.pooled_std, params_mut.pooled_std)
    for site in params_orig.gamma_star:
        np.testing.assert_array_equal(params_orig.gamma_star[site], params_mut.gamma_star[site])
        np.testing.assert_array_equal(params_orig.delta_star[site], params_mut.delta_star[site])

    # Fold-scoped ComBat inside AuditWorkflow leaves cohort.table raw for audit_signals.
    raw_values_before = cohort.table.values.copy()
    fold_bundle = (
        AuditWorkflow(cohort, plan=cv_plan, seed=0)
        .audit_signals(fit_predict_fn=default_balanced_ridge_scorer)
        .evaluate_classification(
            fit_predict_fn=default_balanced_ridge_scorer,
            combat_harmonize=True,
            n_bootstrap=50,
        )
        .compile()
    )
    np.testing.assert_array_equal(cohort.table.values, raw_values_before)
    assert fold_bundle.run_manifest.parameters["combat_fit_scope"] == "oof_train_folds"
    assert fold_bundle.signal_audit is not None

    # Genuine leakage proof: mutating fold_0's held-out test rows leaves fold_0's
    # ComBat-adjusted training matrix bit-identical.
    fold0 = cv_plan.folds[0]
    fold0_test = {r.case_id for r in fold0.test}
    raw_f0_mut = {k: (v.copy() if isinstance(v, np.ndarray) else list(v)) for k, v in raw.items()}
    for i, cid in enumerate(raw_f0_mut["case_id"]):
        if cid in fold0_test:
            raw_f0_mut["a0"][i] = raw_f0_mut["a0"][i] + 500.0
            raw_f0_mut["b1"][i] = raw_f0_mut["b1"][i] - 500.0
    cohort_f0_mut = CohortDataset.from_dataframe(
        raw_f0_mut,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        label_col="target",
        feature_blocks={"blk_a": ("a0", "a1"), "blk_b": ("b0", "b1")},
    )
    orig_trains: list[np.ndarray] = []
    mut_trains: list[np.ndarray] = []

    def _spy_orig(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray) -> np.ndarray:
        orig_trains.append(x_tr.copy())
        return default_balanced_ridge_scorer(x_tr, y_tr, x_va)

    def _spy_mut(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray) -> np.ndarray:
        mut_trains.append(x_tr.copy())
        return default_balanced_ridge_scorer(x_tr, y_tr, x_va)

    AuditWorkflow(cohort, plan=cv_plan, seed=0).evaluate_classification(
        fit_predict_fn=_spy_orig, combat_harmonize=True, n_bootstrap=50
    )
    AuditWorkflow(cohort_f0_mut, plan=cv_plan, seed=0).evaluate_classification(
        fit_predict_fn=_spy_mut, combat_harmonize=True, n_bootstrap=50
    )
    np.testing.assert_array_equal(orig_trains[0], mut_trains[0])

    # Guard checks for combat_harmonize=True.
    with pytest.raises(ContractViolationError, match="fit_predict_fn"):
        AuditWorkflow(cohort, plan=cv_plan).evaluate_classification(
            scores=raw["oof_prob"], combat_harmonize=True
        )
    no_site = CohortDataset.from_dataframe(
        raw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        label_col="target",
        feature_cols=("a0", "a1"),
    )
    with pytest.raises(ContractViolationError, match="site_ids"):
        AuditWorkflow(no_site, plan=cv_plan).evaluate_classification(
            fit_predict_fn=default_balanced_ridge_scorer, combat_harmonize=True
        )
    with pytest.raises(ContractViolationError, match="CrossValidationPlan"):
        AuditWorkflow(cohort, plan=split).evaluate_classification(
            fit_predict_fn=default_balanced_ridge_scorer, combat_harmonize=True
        )


def test_nested_cv_recalibration_guard_for_fit_predict_fn() -> None:
    raw = _make_classification_data()
    cohort = CohortDataset.from_dataframe(
        raw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        label_col="target",
        feature_cols=("a0", "a1", "b0", "b1"),
    )
    flat_plan = cohort.cv_plan(strategy="leave_site_out")
    with pytest.raises(ContractViolationError, match="NestedSplitPlan"):
        AuditWorkflow(cohort, plan=flat_plan).evaluate_classification(
            fit_predict_fn=default_balanced_ridge_scorer, recalibrate="oof_platt"
        )

    # Leave-site-out holds out an unseen site, so ComBat rightly rejects unseen batch labels.
    nested_lso = cohort.nested_plan(
        outer_strategy="leave_site_out", n_inner_splits=3, stratify=True, seed=0
    )
    with pytest.raises(ContractViolationError, match="Unseen batch"):
        AuditWorkflow(cohort, plan=nested_lso, seed=0).evaluate_classification(
            fit_predict_fn=default_balanced_ridge_scorer,
            recalibrate="oof_platt",
            combat_harmonize=True,
            n_bootstrap=50,
        )

    # Under group_kfold, every site is represented in training folds -> ComBat + nested recal work.
    nested_plan = cohort.nested_plan(
        outer_strategy="group_kfold",
        n_outer_splits=3,
        n_inner_splits=2,
        stratify=True,
        seed=0,
    )
    bundle = (
        AuditWorkflow(cohort, plan=nested_plan, seed=0)
        .evaluate_classification(
            fit_predict_fn=default_balanced_ridge_scorer,
            recalibrate="oof_platt",
            combat_harmonize=True,
            n_bootstrap=50,
        )
        .compile()
    )
    assert bundle.recalibration is not None
    assert len(bundle.recalibration) == len(nested_plan.folds)
    assert bundle.run_manifest.parameters["recalibration_source"] == "inner_cv_oof"
    assert bundle.run_manifest.parameters["combat_fit_scope"] == "oof_train_folds"
    assert bundle.calibration is not None


def test_horizon_time_policy_and_provenance() -> None:
    raw = _make_survival_data()
    cohort = CohortDataset.from_dataframe(
        raw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        time_col="follow_up_months",
        event_col="event_observed",
        feature_cols=("feat_0", "feat_1"),
    )
    plan = cohort.cv_plan(strategy="leave_site_out")

    # Missing horizon_time fails loudly when predicted_survival or recalibrate requested.
    with pytest.raises(ContractViolationError, match="horizon_time"):
        AuditWorkflow(cohort, plan=plan).evaluate_survival(
            risk_scores=raw["risk_score"], predicted_survival=raw["pred_surv_24"]
        )
    with pytest.raises(ContractViolationError, match="horizon_time"):
        AuditWorkflow(cohort, plan=plan).evaluate_survival(
            risk_scores=raw["risk_score"], recalibrate="oof_intercept"
        )

    # Without predicted_survival or recalibrate, horizon_time=None is allowed.
    bare = (
        AuditWorkflow(cohort, plan=plan)
        .evaluate_survival(risk_scores=raw["risk_score"], n_bootstrap=50)
        .compile()
    )
    assert bare.run_manifest.parameters["horizon_source"] == "none"
    assert bare.survival_calibration is None

    # Explicit opt-in median_event_time records provenance and emits info finding.
    expected_median = float(np.median(raw["follow_up_months"][raw["event_observed"].astype(bool)]))
    opt_in = (
        AuditWorkflow(cohort, plan=plan)
        .evaluate_survival(
            risk_scores=raw["risk_score"],
            horizon_time="median_event_time",
            recalibrate="oof_intercept",
            n_bootstrap=50,
        )
        .compile()
    )
    assert opt_in.run_manifest.parameters["horizon_source"] == "median_event_time"
    assert opt_in.run_manifest.parameters["horizon_time"] == pytest.approx(expected_median)
    assert any(f.code == "survival_horizon_inferred_median_event_time" for f in opt_in.findings)

    # Zero observed events rejects median_event_time.
    all_cens = {**raw, "event_observed": np.zeros(len(raw["case_id"]), dtype=np.int64)}
    cens_ds = CohortDataset.from_dataframe(
        all_cens,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        time_col="follow_up_months",
        event_col="event_observed",
        feature_cols=("feat_0",),
    )
    with pytest.raises(InputError, match="zero observed events"):
        AuditWorkflow(cens_ds).evaluate_survival(
            risk_scores=raw["risk_score"], horizon_time="median_event_time"
        )


def test_identifier_validation_and_sanitization_defaults() -> None:
    dirty = {
        "case_id": ["bad id 1", "bad/id/2"],
        "site_id": ["site A", "site B"],
        "x": [1.0, 2.0],
    }
    with pytest.raises(ContractViolationError):
        CohortDataset.from_dataframe(dirty, case_id_col="case_id", site_id_col="site_id")

    sanitized = CohortDataset.from_dataframe(
        dirty, case_id_col="case_id", site_id_col="site_id", sanitize_ids=True
    )
    assert sanitized.provenance["identifier_policy"] == "sanitized"
    assert sanitized.provenance["patient_id_source"] == "case_id_fallback"
    codes = {f.code for f in sanitized.findings}
    assert "cohort_identifiers_sanitized" in codes
    assert "patient_id_defaulted_to_case_id" in codes

    exported = sanitized.to_column_dict()
    assert "site_id" in exported
    assert "x" in exported


def test_csv_cbioportal_subset_with_block_and_feature_table_constructors(tmp_path: Path) -> None:
    raw = _make_survival_data(n_per_site=6)
    csv_path = tmp_path / "cohort.csv"
    fieldnames = [
        "case_id",
        "patient_id",
        "site_id",
        "follow_up_months",
        "event_observed",
        "feat_0",
        "feat_1",
        "grp",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(len(raw["case_id"])):
            writer.writerow(
                {
                    "case_id": raw["case_id"][i],
                    "patient_id": raw["patient_id"][i],
                    "site_id": raw["site_id"][i],
                    "follow_up_months": raw["follow_up_months"][i],
                    "event_observed": raw["event_observed"][i],
                    "feat_0": raw["feat_0"][i],
                    "feat_1": raw["feat_1"][i],
                    "grp": "A" if i % 2 == 0 else "B",
                }
            )

    ds_blocks = CohortDataset.from_csv(
        csv_path,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        time_col="follow_up_months",
        event_col="event_observed",
        feature_blocks={"m0": ("feat_0",), "m1": ("feat_1",)},
        subgroup_cols=("grp",),
    )
    assert "csv_sha256" in ds_blocks.input_digests
    assert set(ds_blocks.blocks.keys()) == {"m0", "m1"}

    sub = ds_blocks.subset(ds_blocks.sample_ids[:4])
    assert sub.n_samples == 4
    assert sub.blocks["m0"].n_samples == 4

    extra_blk = FeatureTable(
        modality="extra",
        sample_ids=sub.sample_ids,
        patient_ids=sub.patient_ids,
        feature_names=("e0",),
        values=np.ones((4, 1)),
    )
    sub2 = sub.with_block("extra", extra_blk)
    assert "extra" in sub2.blocks

    # Zero-case_id_col path delegates to load_cohort_csv (numeric feature columns only).
    num_csv_path = tmp_path / "cohort_numeric.csv"
    num_fields = ["site_id", "follow_up_months", "event_observed", "feat_0", "feat_1"]
    with num_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=num_fields)
        writer.writeheader()
        for i in range(len(raw["case_id"])):
            writer.writerow(
                {
                    "site_id": raw["site_id"][i],
                    "follow_up_months": raw["follow_up_months"][i],
                    "event_observed": raw["event_observed"][i],
                    "feat_0": raw["feat_0"][i],
                    "feat_1": raw["feat_1"][i],
                }
            )
    ds_auto = CohortDataset.from_csv(
        num_csv_path,
        time_col="follow_up_months",
        event_col="event_observed",
        site_id_col="site_id",
        feature_cols=("feat_0", "feat_1"),
    )
    assert ds_auto.n_samples == len(raw["case_id"])

    # from_cbioportal delegates cleanly.
    cb_path = tmp_path / "study.json"
    cb_payload = {
        "study_id": "synthetic_multiomic",
        "patient_ids": ["P1", "P2"],
        "clinical": [
            {"patientId": "P1", "clinicalAttributeId": "AGE", "value": "55"},
            {"patientId": "P1", "clinicalAttributeId": "SEX", "value": "Male"},
            {"patientId": "P1", "clinicalAttributeId": "OS_MONTHS", "value": "12"},
            {"patientId": "P1", "clinicalAttributeId": "OS_STATUS", "value": "1:DECEASED"},
            {"patientId": "P2", "clinicalAttributeId": "AGE", "value": "60"},
            {"patientId": "P2", "clinicalAttributeId": "SEX", "value": "Female"},
            {"patientId": "P2", "clinicalAttributeId": "OS_MONTHS", "value": "24"},
            {"patientId": "P2", "clinicalAttributeId": "OS_STATUS", "value": "0:LIVING"},
        ],
        "mutations": [{"patientId": "P1", "gene": {"hugoGeneSymbol": "TP53"}}],
        "mrna_zscores": [{"patientId": "P1", "hugoGeneSymbol": "EGFR", "value": 1.2}],
    }
    cb_path.write_text(json.dumps(cb_payload), encoding="utf-8")
    ds_cb = CohortDataset.from_cbioportal(cb_path)
    assert set(ds_cb.blocks.keys()) == {"clinical", "mutations", "transcriptomics"}
    assert "cbioportal_json_sha256" in ds_cb.input_digests

    # from_feature_table constructor.
    ds_ft = CohortDataset.from_feature_table(
        sub.table,
        site_ids=sub.site_ids,
        event_times=sub.event_times,
        event_observed=sub.event_observed,
    )
    assert ds_ft.n_samples == 4


def test_late_fusion_perturbation_adapter_and_bundle_publish(tmp_path: Path) -> None:
    raw = _make_classification_data(n_per_site=20, seed=19)
    cohort = CohortDataset.from_dataframe(
        raw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        label_col="target",
        feature_blocks={"clin": ("c0",), "blk_a": ("a0", "a1"), "blk_b": ("b0", "b1")},
    )
    nested = cohort.nested_plan(
        outer_strategy="leave_site_out", n_inner_splits=2, stratify=True, seed=0
    )

    class _DummyTabularAdapter:
        @property
        def spec(self) -> ModelSpec:
            return ModelSpec(
                name="dummy_tab",
                adapter="dummy",
                framework="numpy",
                task=ModelTask.CLASSIFICATION,
                input_axes=("batch", "feature"),
                output_names=("cls",),
                capabilities=frozenset({ModelCapability.PREDICT}),
            )

        def capabilities(self) -> frozenset[ModelCapability]:
            return self.spec.capabilities

        def predict(
            self,
            image: Any,
            *,
            case_ref: Any = None,
        ) -> PredictionBundle:
            arr = np.asarray(image, dtype=np.float64)
            logits = arr[:, 0]
            probs = 1.0 / (1.0 + np.exp(-logits))
            return PredictionBundle(
                model_name="dummy_tab",
                task=ModelTask.CLASSIFICATION,
                probabilities={"cls": probs},
            )

        def inspect(
            self,
            image: Any,
            layers: Any,
            *,
            case_ref: Any = None,
            retain_arrays: bool = False,
            max_retained_bytes: int = 16 * 1024 * 1024,
        ) -> Any:
            raise NotImplementedError

        def input_gradient(
            self,
            image: Any,
            target: TargetSpec,
            *,
            case_ref: Any = None,
        ) -> Any:
            raise NotImplementedError

    policy = DecisionPolicy(
        name="risk_tier",
        rules=(
            DecisionTierRule(
                tier_name="high",
                conditions=(ThresholdCondition(metric="risk", op=">=", value=0.5),),
            ),
        ),
        default_tier="low",
        ordered_tiers=("low", "high"),
    )
    ref_m = [{"risk": float(p)} for p in raw["oof_prob"]]
    cand_m = [{"risk": float(np.clip(p + 0.08, 0.0, 1.0))} for p in raw["oof_prob"]]
    pert_scores = {"shift_p": np.clip(raw["oof_prob"] + 0.03, 0.0, 1.0)}

    bundle = (
        AuditWorkflow(cohort, plan=nested, seed=0, workflow_name="full_cls")
        .audit_cohort()
        .audit_signals(baseline_group="clin")
        .evaluate_classification(adapter=_DummyTabularAdapter(), n_bootstrap=50)
        .evaluate_late_fusion(baseline_block="clin", n_bootstrap=50)
        .audit_perturbation_stability(
            pert_scores,
            threshold=0.5,
            policy=policy,
            reference_metrics=ref_m,
            candidate_metrics=cand_m,
        )
        .compile(
            report_id="full_cls_report", title="Full Classification Audit", run_id="full_cls_1"
        )
    )

    assert bundle.late_fusion is not None
    assert bundle.decision_flips is not None
    assert bundle.perturbation_stability is not None
    manual_pert = evaluate_perturbation_stability(
        bundle.oof_classification_scores,  # type: ignore[arg-type]
        pert_scores["shift_p"],
        perturbation_name="shift_p",
        threshold=0.5,
    )
    assert bundle.perturbation_stability["shift_p"].to_dict() == manual_pert.to_dict()

    t1 = bundle.table1(small_cell_k=5)
    t2 = bundle.table2(small_cell_k=5)
    assert t1.rows
    assert t2.rows

    out_dir = tmp_path / "bundle_out"
    pub = bundle.publish(out_dir, small_cell_k=5, skip_figures=True, overwrite=True)
    assert (pub.output_dir / "report.json").is_file()
    assert (pub.output_dir / "privacy_gate.json").is_file()
    assert (pub.output_dir / "run_manifest.json").is_file()
    assert (pub.output_dir / "tables" / "table1_cohort_summary.csv").is_file()
    assert (pub.output_dir / "tables" / "table2_evaluation_summary.csv").is_file()
    assert (pub.output_dir / "checklists" / "tripod_ai.md").is_file()


def test_mode_guards_and_error_paths() -> None:
    raw = _make_classification_data(n_per_site=8)
    cohort = CohortDataset.from_dataframe(
        raw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        feature_cols=("a0", "a1"),
    )
    wf = AuditWorkflow(cohort)
    with pytest.raises(ContractViolationError, match="labels"):
        wf.audit_signals()
    with pytest.raises(ContractViolationError, match="labels"):
        wf.evaluate_classification(scores=raw["oof_prob"])
    with pytest.raises(ContractViolationError, match="labels"):
        wf.evaluate_late_fusion(baseline_block="clin")
    with pytest.raises(ContractViolationError, match="event_times"):
        wf.evaluate_survival(risk_scores=raw["oof_prob"])
    with pytest.raises(ContractViolationError, match="baseline_scores"):
        wf.audit_perturbation_stability({"p": raw["oof_prob"]})
    with pytest.raises(ContractViolationError, match="cohort_audit"):
        wf.compile().table1()

    with_lbl = CohortDataset.from_dataframe(
        raw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        label_col="target",
        feature_cols=("a0", "a1"),
    )
    with pytest.raises(ContractViolationError, match="exactly one"):
        AuditWorkflow(with_lbl).evaluate_classification()
    with pytest.raises(ContractViolationError, match="CrossValidationPlan"):
        AuditWorkflow(with_lbl).evaluate_classification(
            scores=raw["oof_prob"], recalibrate="oof_intercept"
        )
    with pytest.raises(ContractViolationError, match="CrossValidationPlan"):
        run_oof_survival_recalibration(
            [1.0, 2.0],
            [1, 0],
            [0.2, 0.8],
            plan="bad",  # type: ignore[arg-type]
            sample_ids=["a", "b"],
            horizon_time=1.0,
        )

    # render_audit_report_figures returns empty dict when no plot sections are present.
    empty_bundle = wf.compile(report_id="empty_r", title="Empty Report")
    assert render_audit_report_figures(Path("unused"), empty_bundle.report, {}) == {}


def test_cohort_dataset_validation_and_edge_branches(tmp_path: Path) -> None:
    raw = _make_classification_data(n_per_site=10, seed=23)
    base_ft = FeatureTable.from_column_mapping(
        {
            "case_id": raw["case_id"],
            "patient_id": raw["patient_id"],
            "a0": raw["a0"],
            "a1": raw["a1"],
        },
        sample_id_col="case_id",
        patient_id_col="patient_id",
        feature_cols=("a0", "a1"),
    )

    # _extract_column_mapping error paths.
    with pytest.raises(ContractViolationError, match="mapping or DataFrame"):
        CohortDataset.from_dataframe(123, case_id_col="case_id")
    with pytest.raises(ContractViolationError, match="non-empty strings"):
        CohortDataset.from_dataframe({"": [1], "case_id": ["c1"]}, case_id_col="case_id")
    with pytest.raises(ContractViolationError, match="DataFrame column names"):
        CohortDataset.from_dataframe(_DuckFrame({"": [1]}), case_id_col="case_id")
    with pytest.raises(InputError, match="not found"):
        CohortDataset.from_dataframe({"a": [1]}, case_id_col="case_id")
    with pytest.raises(ContractViolationError, match="1D"):
        CohortDataset.from_dataframe({"case_id": [["c1"]]}, case_id_col="case_id")
    with pytest.raises(ContractViolationError, match="sanitize_ids"):
        CohortDataset.from_dataframe(
            {"case_id": ["c1"], "x": [1.0]},
            case_id_col="case_id",
            sanitize_ids="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(ContractViolationError, match="together"):
        CohortDataset.from_dataframe(
            {"case_id": ["c1"], "t": [1.0], "x": [1.0]},
            case_id_col="case_id",
            time_col="t",
        )
    with pytest.raises(ContractViolationError, match="at least one row"):
        CohortDataset.from_dataframe({"case_id": [], "x": []}, case_id_col="case_id")
    with pytest.raises(ContractViolationError, match="non-empty string"):
        CohortDataset.from_dataframe({"case_id": [None], "x": [1.0]}, case_id_col="case_id")
    with pytest.raises(ContractViolationError, match="non-empty string"):
        CohortDataset.from_dataframe({"case_id": [" "], "x": [1.0]}, case_id_col="case_id")
    with pytest.raises(ContractViolationError, match="length"):
        CohortDataset.from_dataframe(
            {"case_id": ["c1", "c2"], "patient_id": ["p1"], "x": [1.0, 2.0]},
            case_id_col="case_id",
            patient_id_col="patient_id",
        )
    with pytest.raises(ContractViolationError, match="length"):
        CohortDataset.from_dataframe(
            {"case_id": ["c1", "c2"], "site_id": ["s1"], "x": [1.0, 2.0]},
            case_id_col="case_id",
            site_id_col="site_id",
        )
    with pytest.raises(ContractViolationError, match="length"):
        CohortDataset.from_dataframe(
            {"case_id": ["c1", "c2"], "label": [0], "x": [1.0, 2.0]},
            case_id_col="case_id",
            label_col="label",
        )
    with pytest.raises(ContractViolationError, match="Survival columns"):
        CohortDataset.from_dataframe(
            {"case_id": ["c1", "c2"], "t": [1.0], "e": [1], "x": [1.0, 2.0]},
            case_id_col="case_id",
            time_col="t",
            event_col="e",
        )
    with pytest.raises(ContractViolationError, match="Subgroup column"):
        CohortDataset.from_dataframe(
            {"case_id": ["c1", "c2"], "sg": ["a"], "x": [1.0, 2.0]},
            case_id_col="case_id",
            subgroup_cols=("sg",),
        )
    with pytest.raises(InputError, match="feature_blocks"):
        CohortDataset.from_dataframe(
            {"case_id": ["c1"], "x": [1.0]},
            case_id_col="case_id",
            feature_blocks={},
        )
    with pytest.raises(InputError, match="must not be empty"):
        CohortDataset.from_dataframe(
            {"case_id": ["c1"], "x": [1.0]},
            case_id_col="case_id",
            feature_blocks={"b": ()},
        )
    with pytest.raises(ContractViolationError, match="non-empty strings"):
        CohortDataset.from_dataframe(
            {"case_id": ["c1"], "x": [1.0]},
            case_id_col="case_id",
            feature_blocks={"": ("x",)},
        )
    with pytest.raises(InputError, match="No feature columns"):
        CohortDataset.from_dataframe({"case_id": ["c1"]}, case_id_col="case_id")
    with pytest.raises(InputError, match="not found"):
        CohortDataset.from_dataframe(
            {"case_id": ["c1"], "x": [1.0]},
            case_id_col="case_id",
            feature_cols=("missing",),
        )
    with pytest.raises(InputError, match="binary values"):
        CohortDataset.from_dataframe(
            {"case_id": ["c1", "c2"], "label": [0, 2], "x": [1.0, 2.0]},
            case_id_col="case_id",
            label_col="label",
        )
    with pytest.raises(ContractViolationError, match="binary"):
        CohortDataset.from_dataframe(
            {"case_id": ["c1", "c2"], "label": ["a", "b"], "x": [1.0, 2.0]},
            case_id_col="case_id",
            label_col="label",
        )

    # CohortDataset __post_init__ guards.
    with pytest.raises(ContractViolationError, match="FeatureTable"):
        CohortDataset(table="bad")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="non-empty strings"):
        CohortDataset(table=base_ft, blocks={"": base_ft})
    with pytest.raises(ContractViolationError, match="FeatureTable"):
        CohortDataset(table=base_ft, blocks={"b": "bad"})  # type: ignore[dict-item]
    with pytest.raises(ContractViolationError, match="identical sample_ids"):
        CohortDataset(table=base_ft, blocks={"b": base_ft.subset_samples(base_ft.sample_ids[:2])})
    with pytest.raises(ContractViolationError, match="site_ids length"):
        CohortDataset(table=base_ft, site_ids=("site_a",))
    with pytest.raises(ContractViolationError, match="non-empty strings"):
        CohortDataset(table=base_ft, site_ids=(" ",) * base_ft.n_samples)
    with pytest.raises(ContractViolationError, match="labels length"):
        CohortDataset(table=base_ft, labels=np.array([0, 1], dtype=np.int64))
    with pytest.raises(ContractViolationError, match="together"):
        CohortDataset(table=base_ft, event_times=np.ones(base_ft.n_samples))
    with pytest.raises(ContractViolationError, match="time_unit"):
        CohortDataset(table=base_ft, time_unit=" ")
    with pytest.raises(ContractViolationError, match="Survival array length"):
        CohortDataset(
            table=base_ft,
            event_times=np.array([1.0, 2.0]),
            event_observed=np.array([True, False]),
        )
    with pytest.raises(ContractViolationError, match="subgroups keys"):
        CohortDataset(table=base_ft, subgroups={"": ("a",) * base_ft.n_samples})
    with pytest.raises(ContractViolationError, match="subgroups"):
        CohortDataset(table=base_ft, subgroups={"g": ("a",)})
    bad_rec = CaseRecord(case_id="OTHER_0", patient_id="PAT_0")
    with pytest.raises(ContractViolationError, match="case_records length"):
        CohortDataset(table=base_ft, case_records=(bad_rec,))
    bad_recs = tuple(
        CaseRecord(case_id=f"X_{i}", patient_id=base_ft.patient_ids[i])
        for i in range(base_ft.n_samples)
    )
    with pytest.raises(ContractViolationError, match="align"):
        CohortDataset(table=base_ft, case_records=bad_recs)

    # Boolean labels + auto-selected features + from_feature_table(sanitize_ids=True).
    ds_bool = CohortDataset.from_dataframe(
        {"case_id": ["c1", "c2"], "label": [True, False], "f1": [1.0, 2.0], "f2": [3.0, 4.0]},
        case_id_col="case_id",
        label_col="label",
    )
    assert ds_bool.table.feature_names == ("f1", "f2")
    assert ds_bool.labels is not None
    assert ds_bool.labels.tolist() == [1, 0]

    dirty_ft = FeatureTable(
        modality="m",
        sample_ids=("bad 1", "bad 2"),
        patient_ids=("p 1", "p 2"),
        feature_names=("x",),
        values=np.array([[1.0], [2.0]]),
    )
    clean_ds = CohortDataset.from_feature_table(
        dirty_ft, site_ids=("s a", "s b"), sanitize_ids=True
    )
    assert any(f.code == "cohort_identifiers_sanitized" for f in clean_ds.findings)
    with pytest.raises(ContractViolationError, match="FeatureTable"):
        CohortDataset.from_feature_table("bad")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="together"):
        CohortDataset.from_feature_table(base_ft, event_times=[1.0])

    # with_block / cv_plan / harmonize_combat edge paths.
    with pytest.raises(ContractViolationError, match="non-empty string"):
        clean_ds.with_block(" ", base_ft)
    with pytest.raises(ContractViolationError, match="FeatureTable"):
        clean_ds.with_block("blk", "bad")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="Unsupported strategy"):
        clean_ds.cv_plan(strategy="invalid")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="site_ids"):
        CohortDataset(table=base_ft).harmonize_combat(CohortDataset(table=base_ft).split())

    # Disjoint feature block inside harmonize_combat + survival to_column_dict.
    disjoint_blk = FeatureTable(
        modality="disjoint",
        sample_ids=raw["case_id"],
        patient_ids=raw["patient_id"],
        feature_names=("d0", "d1"),
        values=np.column_stack([raw["b0"], raw["b1"]]),
    )
    ds_dis = CohortDataset.from_feature_table(
        base_ft,
        site_ids=raw["site_id"],
        labels=raw["target"],
        blocks={"disjoint": disjoint_blk},
        event_times=np.linspace(2.0, 20.0, len(raw["case_id"])),
        event_observed=np.array([i % 2 == 0 for i in range(len(raw["case_id"]))]),
        subgroups={"arm": tuple("A" if i % 2 == 0 else "B" for i in range(len(raw["case_id"])))},
    )
    split = ds_dis.split(train_fraction=0.6, val_fraction=0.2, test_fraction=0.2, stratify=True)
    harm_dis, _ = ds_dis.harmonize_combat(split)
    assert "disjoint" in harm_dis.blocks
    col_out = ds_dis.to_column_dict()
    assert "event_time" in col_out
    assert "event_observed" in col_out
    assert "arm" in col_out

    # CSV error branches: empty header, missing case_id_col with blocks.
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(InputError, match="no header"):
        CohortDataset.from_csv(empty_csv, case_id_col="case_id")
    with pytest.raises(ContractViolationError, match="case_id_col is required"):
        CohortDataset.from_csv(empty_csv, feature_blocks={"b": ("x",)})


def test_workflow_runner_additional_branch_coverage() -> None:
    raw = _make_classification_data(n_per_site=12, seed=31)
    cohort = CohortDataset.from_dataframe(
        raw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        label_col="target",
        feature_blocks={"a": ("a0", "a1"), "b": ("b0", "b1")},
    )
    cv_plan = cohort.cv_plan(strategy="group_kfold", n_splits=3, stratify=True, seed=0)

    # AuditWorkflow __init__ validation guards.
    with pytest.raises(ContractViolationError, match="CohortDataset"):
        AuditWorkflow("bad")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="plan must be"):
        AuditWorkflow(cohort, plan="bad")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="seed"):
        AuditWorkflow(cohort, seed=-1)
    with pytest.raises(ContractViolationError, match="workflow_name"):
        AuditWorkflow(cohort, workflow_name=" ")

    # Unbounded fit_predict_fn without recalibration + oof_temperature with precomputed scores.
    b_raw = (
        AuditWorkflow(cohort, plan=cv_plan, seed=0)
        .evaluate_classification(fit_predict_fn=default_balanced_ridge_scorer, n_bootstrap=50)
        .compile(limitations=("Custom RUO caveat.",))
    )
    assert b_raw.classification is not None
    assert b_raw.run_manifest.limitations == ("Custom RUO caveat.",)

    b_temp = (
        AuditWorkflow(cohort, plan=cv_plan, seed=0)
        .evaluate_classification(
            scores=raw["oof_prob"], recalibrate="oof_temperature", n_bootstrap=50
        )
        .compile()
    )
    assert b_temp.recalibration is not None
    assert next(iter(b_temp.recalibration.values())).method == "temperature"

    # Adapter returning logits (2D shape (N, 2) and (N, 1)), empty output, and bad shape.
    class _LogitAdapter:
        def __init__(self, mode: str) -> None:
            self._mode = mode

        @property
        def spec(self) -> ModelSpec:
            return ModelSpec(
                name="logit_tab",
                adapter="logit",
                framework="numpy",
                task=ModelTask.CLASSIFICATION,
                input_axes=("batch", "feature"),
                output_names=("out",),
                capabilities=frozenset({ModelCapability.PREDICT}),
            )

        def capabilities(self) -> frozenset[ModelCapability]:
            return self.spec.capabilities

        def predict(self, image: Any, *, case_ref: Any = None) -> PredictionBundle:
            arr = np.asarray(image, dtype=np.float64)
            if self._mode == "empty":
                return PredictionBundle(
                    model_name="logit_tab",
                    task=ModelTask.CLASSIFICATION,
                    continuous_maps={"m": arr[:, :1]},
                )
            if self._mode == "2col":
                logits = np.column_stack([-arr[:, 0], arr[:, 0]])
                return PredictionBundle(
                    model_name="logit_tab", task=ModelTask.CLASSIFICATION, logits={"out": logits}
                )
            if self._mode == "1col":
                return PredictionBundle(
                    model_name="logit_tab",
                    task=ModelTask.CLASSIFICATION,
                    logits={"out": arr[:, :1]},
                )
            return PredictionBundle(
                model_name="logit_tab",
                task=ModelTask.CLASSIFICATION,
                logits={"out": np.zeros((arr.shape[0], 3))},
            )

        def inspect(
            self,
            image: Any,
            layers: Any,
            *,
            case_ref: Any = None,
            retain_arrays: bool = False,
            max_retained_bytes: int = 16 * 1024 * 1024,
        ) -> Any:
            raise NotImplementedError

        def input_gradient(self, image: Any, target: TargetSpec, *, case_ref: Any = None) -> Any:
            raise NotImplementedError

    for ok_mode in ("2col", "1col"):
        b_ad = (
            AuditWorkflow(cohort, plan=cv_plan)
            .evaluate_classification(adapter=_LogitAdapter(ok_mode), n_bootstrap=50)
            .compile()
        )
        assert b_ad.classification is not None
    with pytest.raises(ContractViolationError, match="neither probabilities nor logits"):
        AuditWorkflow(cohort).evaluate_classification(adapter=_LogitAdapter("empty"))
    with pytest.raises(ContractViolationError, match="Expected 1D"):
        AuditWorkflow(cohort).evaluate_classification(adapter=_LogitAdapter("3col"))

    # Additional runner mode guards.
    with pytest.raises(ContractViolationError, match="Unsupported recalibrate"):
        AuditWorkflow(cohort).evaluate_classification(
            scores=raw["oof_prob"],
            recalibrate="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(ContractViolationError, match="combat_harmonize"):
        AuditWorkflow(cohort).evaluate_classification(
            scores=raw["oof_prob"],
            combat_harmonize="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(ContractViolationError, match="CrossValidationPlan"):
        AuditWorkflow(cohort).evaluate_classification(fit_predict_fn=default_balanced_ridge_scorer)
    with pytest.raises(InputError, match="1D array"):
        AuditWorkflow(cohort).evaluate_classification(scores=[0.5])
    with pytest.raises(ContractViolationError, match="at least two"):
        AuditWorkflow(cohort).evaluate_late_fusion(block_names=("a",), baseline_block="a")
    with pytest.raises(ContractViolationError, match="baseline_block"):
        AuditWorkflow(cohort).evaluate_late_fusion(baseline_block="missing")
    with pytest.raises(InputError, match="at least one perturbation"):
        AuditWorkflow(cohort).audit_perturbation_stability({})
    policy = DecisionPolicy(
        name="p",
        rules=(
            DecisionTierRule(
                tier_name="hi",
                conditions=(ThresholdCondition(metric="r", op=">=", value=0.5),),
            ),
        ),
        default_tier="lo",
    )
    with pytest.raises(ContractViolationError, match="reference_metrics"):
        AuditWorkflow(cohort).audit_perturbation_stability(
            {"p1": raw["oof_prob"]}, baseline_scores=raw["oof_prob"], policy=policy
        )

    # Survival mode guards + oof_survival_recalibration length mismatch.
    sraw = _make_survival_data(n_per_site=10, seed=5)
    scoh = CohortDataset.from_dataframe(
        sraw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        time_col="follow_up_months",
        event_col="event_observed",
        feature_cols=("feat_0", "feat_1"),
    )
    splan = scoh.cv_plan(strategy="leave_site_out")
    with pytest.raises(ContractViolationError, match="Unsupported survival recalibrate"):
        AuditWorkflow(scoh, plan=splan).evaluate_survival(
            risk_scores=sraw["risk_score"],
            recalibrate="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(ContractViolationError, match="CrossValidationPlan"):
        AuditWorkflow(scoh).evaluate_survival(
            risk_scores=sraw["risk_score"], horizon_time=20.0, recalibrate="oof_intercept"
        )
    with pytest.raises(InputError, match="sample_ids length"):
        run_oof_survival_recalibration(
            sraw["follow_up_months"],
            sraw["event_observed"],
            sraw["risk_score"],
            plan=splan,
            sample_ids=("only_one",),
            horizon_time=20.0,
        )
    # AuditWorkflow.audit_perturbation_stability falls back to survival_risk_scores.
    sb = (
        AuditWorkflow(scoh, plan=splan)
        .evaluate_survival(risk_scores=sraw["risk_score"], n_bootstrap=50)
        .audit_perturbation_stability({"j": sraw["risk_score"] + 0.05})
        .compile()
    )
    assert sb.perturbation_stability is not None
    assert "j" in sb.perturbation_stability


class _BlockMatplotlibFinder(importlib.abc.MetaPathFinder):
    """Test finder that blocks importing ``matplotlib`` and any submodule."""

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> Any:
        if fullname == "matplotlib" or fullname.startswith("matplotlib."):
            raise ModuleNotFoundError("matplotlib blocked for test")
        return None


def _ca001_classification_fixture() -> tuple[Any, Any]:
    raw = _make_classification_data(n_per_site=20, seed=41)
    cohort = CohortDataset.from_dataframe(
        raw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        label_col="target",
        feature_blocks={"clin": ("c0",), "blk_a": ("a0", "a1")},
    )
    plan = cohort.cv_plan(strategy="leave_site_out")
    cls_bundle = (
        AuditWorkflow(cohort, plan=plan, seed=0, workflow_name="ca001_cls")
        .audit_cohort()
        .audit_signals(baseline_group="clin")
        .evaluate_classification(scores=raw["oof_prob"], recalibrate="oof_platt", n_bootstrap=50)
        .compile(report_id="ca001_cls", title="CA001 Classification", run_id="ca001_cls_1")
    )
    return raw, cls_bundle


def _ca001_survival_fixture() -> Any:
    sraw = _make_survival_data(n_per_site=16, seed=42)
    scoh = CohortDataset.from_dataframe(
        sraw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        time_col="follow_up_months",
        event_col="event_observed",
        feature_cols=("feat_0", "feat_1"),
    )
    splan = scoh.cv_plan(strategy="leave_site_out")
    surv_bundle = (
        AuditWorkflow(scoh, plan=splan, seed=0, workflow_name="ca001_surv")
        .audit_cohort()
        .evaluate_survival(
            risk_scores=sraw["risk_score"],
            predicted_survival=sraw["pred_surv_24"],
            horizon_time=24.0,
            recalibrate="oof_slope_intercept",
            n_bootstrap=50,
        )
        .compile(report_id="ca001_surv", title="CA001 Survival", run_id="ca001_surv_1")
    )
    return surv_bundle


def test_ca001_publish_figures_classification_and_survival(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    _, cls_bundle = _ca001_classification_fixture()
    # Report must expose both full selective_classification and canonical risk_coverage.
    assert "selective_classification" in cls_bundle.report.sections
    assert "points" in cls_bundle.report.sections["selective_classification"]
    assert "risk_coverage" in cls_bundle.report.sections
    rc_sec = cls_bundle.report.sections["risk_coverage"]
    assert {"coverages", "risks", "aurc", "n_samples"}.issubset(rc_sec.keys())

    # Default skip_figures=False succeeds end-to-end when matplotlib is installed.
    cls_pub = cls_bundle.publish(
        tmp_path / "cls_pub",
        small_cell_k=5,
        figure_formats=("png",),
        skip_figures=False,
        overwrite=True,
    )
    assert (cls_pub.output_dir / "figures" / "calibration.png").is_file()
    assert (cls_pub.output_dir / "figures" / "decision_curve.png").is_file()
    assert (cls_pub.output_dir / "figures" / "risk_coverage.png").is_file()
    assert (cls_pub.output_dir / "figures" / "signal_audit.png").is_file()

    # render_audit_report_figures also adapts SelectiveClassificationResult ("points") directly.
    from pynumbra.artifacts.report import build_audit_report

    assert cls_bundle.selective_classification is not None
    direct_sel_report = build_audit_report(
        report_id="direct_sel",
        title="Direct Selective Classification",
        task_type="classification",
        extra_sections={"risk_coverage": cls_bundle.selective_classification},
    )
    direct_figs = render_audit_report_figures(
        tmp_path / "direct_sel_figs",
        direct_sel_report,
        {"figure_formats": ("png",)},
    )
    assert "risk_coverage.png" in direct_figs
    assert direct_figs["risk_coverage.png"].is_file()

    # Survival workflow with skip_figures=False succeeds end-to-end.
    surv_bundle = _ca001_survival_fixture()
    surv_pub = surv_bundle.publish(
        tmp_path / "surv_pub",
        small_cell_k=5,
        figure_formats=("png",),
        skip_figures=False,
        overwrite=True,
    )
    assert (surv_pub.output_dir / "figures" / "survival_calibration.png").is_file()
    assert (surv_pub.output_dir / "figures" / "survival_decision_curve.png").is_file()


def test_ca001_publish_schema_and_blocked_matplotlib(tmp_path: Path) -> None:
    _, cls_bundle = _ca001_classification_fixture()
    surv_bundle = _ca001_survival_fixture()
    # Report must expose both full selective_classification and canonical risk_coverage.
    assert "selective_classification" in cls_bundle.report.sections
    assert "points" in cls_bundle.report.sections["selective_classification"]
    assert "risk_coverage" in cls_bundle.report.sections
    rc_sec = cls_bundle.report.sections["risk_coverage"]
    assert {"coverages", "risks", "aurc", "n_samples"}.issubset(rc_sec.keys())

    # When matplotlib is blocked, skip_figures=False raises UnsupportedInputError
    # (never ContractViolationError).
    finder = _BlockMatplotlibFinder()
    saved_mpl = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k == "matplotlib" or k.startswith("matplotlib.")
    }
    sys.meta_path.insert(0, finder)
    try:
        with pytest.raises(UnsupportedInputError, match="matplotlib"):
            cls_bundle.publish(tmp_path / "cls_blocked", skip_figures=False, overwrite=True)
        with pytest.raises(UnsupportedInputError, match="matplotlib"):
            surv_bundle.publish(tmp_path / "surv_blocked", skip_figures=False, overwrite=True)
        # skip_figures=True still succeeds cleanly when matplotlib is unavailable.
        ok_no_fig = cls_bundle.publish(tmp_path / "cls_no_fig", skip_figures=True, overwrite=True)
        assert (ok_no_fig.output_dir / "report.json").is_file()
    finally:
        sys.meta_path.remove(finder)
        sys.modules.update(saved_mpl)


def test_ca002_nested_recalibration_consistent_link_and_score_scale_errors() -> None:
    # Build 3-site cohort where site_c has positive x0 so linear logits lie strictly in [0, 1],
    # while site_a/site_b span negative logits -> inner_oof spans negative values.
    rng = np.random.default_rng(101)
    sites = ("site_a", "site_b", "site_c")
    case_ids: list[str] = []
    patient_ids: list[str] = []
    site_ids: list[str] = []
    labels: list[int] = []
    x0_vals: list[float] = []
    idx = 0
    for s_idx, site in enumerate(sites):
        for k in range(24):
            case_ids.append(f"CASE_{idx:03d}")
            patient_ids.append(f"PAT_{s_idx}_{k:02d}")
            site_ids.append(site)
            y = k % 2
            labels.append(y)
            if site == "site_c":
                # Keep raw linear logit strictly inside (0.15, 0.85) for held-out outer fold.
                val = (
                    0.65 + float(rng.uniform(-0.1, 0.1))
                    if y
                    else 0.30 + float(rng.uniform(-0.1, 0.1))
                )
            else:
                # Span negative and positive logits in training/inner folds.
                val = 1.4 + float(rng.normal(0.0, 0.3)) if y else -1.4 + float(rng.normal(0.0, 0.3))
            x0_vals.append(val)
            idx += 1

    cohort = CohortDataset.from_dataframe(
        {
            "case_id": case_ids,
            "patient_id": patient_ids,
            "site_id": site_ids,
            "label": labels,
            "x0": np.asarray(x0_vals, dtype=np.float64),
        },
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        label_col="label",
        feature_cols=("x0",),
    )
    nested = cohort.nested_plan(
        outer_strategy="leave_site_out", n_inner_splits=2, stratify=True, seed=0
    )

    # Pure linear logit scorer returning raw x0[:, 0] (unbounded on site_a/b, in [0, 1] on site_c).
    def _linear_logit_scorer(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray) -> np.ndarray:
        del x_tr, y_tr
        return np.asarray(x_va[:, 0], dtype=np.float64)

    b_auto = (
        AuditWorkflow(cohort, plan=nested, seed=0)
        .evaluate_classification(
            fit_predict_fn=_linear_logit_scorer,
            score_scale="auto",
            recalibrate="oof_platt",
            n_bootstrap=50,
        )
        .compile()
    )
    b_logits = (
        AuditWorkflow(cohort, plan=nested, seed=0)
        .evaluate_classification(
            fit_predict_fn=_linear_logit_scorer,
            score_scale="logits",
            recalibrate="oof_platt",
            n_bootstrap=50,
        )
        .compile()
    )

    # Exact manual sigmoid-linked reference across all outer folds.
    idx_map = {cid: i for i, cid in enumerate(cohort.sample_ids)}
    y_arr = np.asarray(labels, dtype=np.int64)
    x_arr = cohort.table.values
    manual_oof = np.full(len(labels), np.nan, dtype=np.float64)
    for nfold in nested.folds:
        otr = np.asarray([idx_map[r.case_id] for r in nfold.outer_train], dtype=np.int64)
        ote = np.asarray([idx_map[r.case_id] for r in nfold.outer_test], dtype=np.int64)
        local_pos = {int(g): pos for pos, g in enumerate(otr.tolist())}
        in_oof = np.full(otr.size, np.nan, dtype=np.float64)
        for inf in nfold.inner_plan.folds:
            itr = np.asarray([idx_map[r.case_id] for r in inf.train], dtype=np.int64)
            iva = np.asarray([idx_map[r.case_id] for r in inf.test], dtype=np.int64)
            preds = _linear_logit_scorer(x_arr[itr], y_arr[itr], x_arr[iva])
            for g_i, v in zip(iva.tolist(), preds.tolist(), strict=True):
                in_oof[local_pos[g_i]] = v
        in_probs = 1.0 / (1.0 + np.exp(-in_oof))
        rec = fit_probability_recalibrator(in_probs, y_arr[otr], method="platt")
        out_raw = _linear_logit_scorer(x_arr[otr], y_arr[otr], x_arr[ote])
        out_probs = 1.0 / (1.0 + np.exp(-out_raw))
        manual_oof[ote] = rec.transform(out_probs)

    assert b_auto.oof_classification_scores is not None
    assert b_logits.oof_classification_scores is not None
    np.testing.assert_allclose(b_auto.oof_classification_scores, manual_oof, atol=1e-12)
    np.testing.assert_allclose(b_logits.oof_classification_scores, manual_oof, atol=1e-12)

    # score_scale="probabilities" rejects out-of-[0, 1] inner_oof.
    with pytest.raises(InputError, match="score_scale='probabilities'"):
        AuditWorkflow(cohort, plan=nested, seed=0).evaluate_classification(
            fit_predict_fn=_linear_logit_scorer,
            score_scale="probabilities",
            recalibrate="oof_platt",
        )

    # Conflicting link modes across outer folds under score_scale="auto" -> ContractViolationError.
    # Make site_a/site_b in [0, 1] and site_c outside [0, 1]:
    # - When site_c is held out, inner_oof (site_a + site_b) is in [0, 1] (identity),
    #   while when site_a is held out, inner_oof (site_b + site_c) spans outside [0, 1] (sigmoid).
    x_conflict = np.array(
        [
            (2.2 if y else -2.2) if s == "site_c" else (0.7 if y else 0.3)
            for s, y in zip(site_ids, labels, strict=True)
        ],
        dtype=np.float64,
    )
    cohort_conflict = CohortDataset.from_dataframe(
        {
            "case_id": case_ids,
            "patient_id": patient_ids,
            "site_id": site_ids,
            "label": labels,
            "x0": x_conflict,
        },
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        label_col="label",
        feature_cols=("x0",),
    )
    nested_conflict = cohort_conflict.nested_plan(
        outer_strategy="leave_site_out", n_inner_splits=2, stratify=True, seed=0
    )
    with pytest.raises(ContractViolationError, match="conflicting score_scale link modes"):
        AuditWorkflow(cohort_conflict, plan=nested_conflict, seed=0).evaluate_classification(
            fit_predict_fn=_linear_logit_scorer,
            score_scale="auto",
            recalibrate="oof_platt",
        )

    # When inner_oof is in [0, 1] (identity link) but outer_raw falls outside [0, 1] -> InputError.
    def _in_unit_train_out_range_test(
        x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray
    ) -> np.ndarray:
        del y_tr
        # Outer folds have larger train size than inner folds.
        if x_tr.shape[0] > 30:
            return np.full(x_va.shape[0], 1.75, dtype=np.float64)
        return np.where(x_va[:, 0] >= 0.0, 0.7, 0.3)

    with pytest.raises(InputError, match=r"outside \[0\.0, 1\.0\]"):
        AuditWorkflow(cohort, plan=nested, seed=0).evaluate_classification(
            fit_predict_fn=_in_unit_train_out_range_test,
            score_scale="auto",
            recalibrate="oof_platt",
        )

    # Invalid score_scale rejected.
    with pytest.raises(ContractViolationError, match="score_scale"):
        AuditWorkflow(cohort, plan=nested, seed=0).evaluate_classification(
            scores=np.full(len(labels), 0.5),
            score_scale="invalid",  # type: ignore[arg-type]
        )


def test_ca002_probabilities_calibrated_gating_and_adapter_logit_scale() -> None:
    raw = _make_classification_data(n_per_site=18, seed=55)
    cohort = CohortDataset.from_dataframe(
        raw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        label_col="target",
        feature_cols=("a0", "a1"),
    )

    # Uncalibrated scores inside [0, 1] with probabilities_calibrated=False must skip all
    # probability-only sections and site calibration stats.
    b_uncal = (
        AuditWorkflow(cohort, seed=0)
        .evaluate_classification(
            scores=raw["oof_prob"],
            probabilities_calibrated=False,
            n_bootstrap=50,
        )
        .compile()
    )
    assert b_uncal.classification is not None
    assert b_uncal.classification.probabilities_calibrated is False
    assert b_uncal.calibration is None
    assert b_uncal.decision_curve is None
    assert b_uncal.selective_classification is None
    assert b_uncal.site_classification is not None
    assert b_uncal.site_classification.pooled_brier_score is None
    assert b_uncal.site_classification.pooled_ece is None

    # probabilities_calibrated=True with out-of-[0, 1] scores raises InputError.
    out_of_range = np.linspace(-2.0, 2.0, cohort.n_samples)
    with pytest.raises(InputError, match=r"\[0\.0, 1\.0\]"):
        AuditWorkflow(cohort, seed=0).evaluate_classification(
            scores=out_of_range, probabilities_calibrated=True
        )

    # Non-bool probabilities_calibrated raises InputError.
    for bad_flag in (1, 0, "true", "false"):
        with pytest.raises(InputError, match="probabilities_calibrated"):
            AuditWorkflow(cohort, seed=0).evaluate_classification(
                scores=raw["oof_prob"],
                probabilities_calibrated=bad_flag,  # type: ignore[arg-type]
            )

    # Adapter returning PredictionBundle.logits that happen to lie inside [0, 1] must NOT
    # be treated as calibrated probabilities under score_scale="auto".
    class _UnitRangeLogitAdapter:
        @property
        def spec(self) -> ModelSpec:
            return ModelSpec(
                name="unit_logit",
                adapter="unit_logit",
                framework="numpy",
                task=ModelTask.CLASSIFICATION,
                input_axes=("batch", "feature"),
                output_names=("cls",),
                capabilities=frozenset({ModelCapability.PREDICT}),
            )

        def capabilities(self) -> frozenset[ModelCapability]:
            return self.spec.capabilities

        def predict(self, image: Any, *, case_ref: Any = None) -> PredictionBundle:
            del case_ref
            arr = np.asarray(image, dtype=np.float64)
            # Raw logits that fall inside [0.1, 0.9].
            unit_logits = 0.5 + 0.1 * np.tanh(arr[:, 0])
            return PredictionBundle(
                model_name="unit_logit",
                task=ModelTask.CLASSIFICATION,
                logits={"cls": unit_logits},
            )

        def inspect(
            self,
            image: Any,
            layers: Any,
            *,
            case_ref: Any = None,
            retain_arrays: bool = False,
            max_retained_bytes: int = 16 * 1024 * 1024,
        ) -> Any:
            raise NotImplementedError

        def input_gradient(self, image: Any, target: TargetSpec, *, case_ref: Any = None) -> Any:
            raise NotImplementedError

    b_logit_ad = (
        AuditWorkflow(cohort, seed=0)
        .evaluate_classification(adapter=_UnitRangeLogitAdapter(), n_bootstrap=50)
        .compile()
    )
    assert b_logit_ad.classification is not None
    assert b_logit_ad.classification.probabilities_calibrated is False
    assert b_logit_ad.calibration is None
    assert b_logit_ad.decision_curve is None
    assert b_logit_ad.selective_classification is None
    assert b_logit_ad.site_classification is not None
    assert b_logit_ad.site_classification.pooled_brier_score is None


def test_ca003_from_feature_table_from_csv_and_post_init_validation(tmp_path: Path) -> None:
    # 1. from_feature_table with blocks + site_ids + sanitize_ids=True rebuilds blocks
    # and emits the sanitization finding.
    dirty_tbl = FeatureTable(
        modality="main",
        sample_ids=("bad case 1", "bad case 2", "bad case 3"),
        patient_ids=("bad pat 1", "bad pat 2", "bad pat 3"),
        feature_names=("x0", "x1"),
        values=np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
    )
    dirty_blk = FeatureTable(
        modality="blk",
        sample_ids=("bad case 1", "bad case 2", "bad case 3"),
        patient_ids=("bad pat 1", "bad pat 2", "bad pat 3"),
        feature_names=("x0",),
        values=np.array([[1.0], [3.0], [5.0]]),
    )
    ds_san = CohortDataset.from_feature_table(
        dirty_tbl,
        blocks={"blk": dirty_blk},
        site_ids=("site A", "site B", "site A"),
        sanitize_ids=True,
    )
    assert "blk" in ds_san.blocks
    assert ds_san.blocks["blk"].sample_ids == ds_san.sample_ids
    assert ds_san.blocks["blk"].patient_ids == ds_san.patient_ids
    assert any(f.code == "cohort_identifiers_sanitized" for f in ds_san.findings)

    # Clean table + dirty site_ids with sanitize_ids=True also emits finding.
    clean_tbl = FeatureTable(
        modality="main",
        sample_ids=("CASE_1", "CASE_2"),
        patient_ids=("PAT_1", "PAT_2"),
        feature_names=("x0",),
        values=np.array([[1.0], [2.0]]),
    )
    ds_site_san = CohortDataset.from_feature_table(
        clean_tbl, site_ids=("site A", "site B"), sanitize_ids=True
    )
    assert any(
        f.code == "cohort_identifiers_sanitized" and "sanitized" in f.message.lower()
        for f in ds_site_san.findings
    )
    # Even when all IDs already pass validation, sanitize_ids=True emits the info finding.
    ds_already_clean = CohortDataset.from_feature_table(
        clean_tbl, site_ids=("site_a", "site_b"), sanitize_ids=True
    )
    assert any(f.code == "cohort_identifiers_sanitized" for f in ds_already_clean.findings)

    # Non-bool sanitize_ids rejected in from_feature_table and from_csv.
    with pytest.raises(ContractViolationError, match="sanitize_ids"):
        CohortDataset.from_feature_table(clean_tbl, sanitize_ids="yes")  # type: ignore[arg-type]

    # Misaligned block rejected before sanitization.
    bad_blk = FeatureTable(
        modality="blk",
        sample_ids=("other 1", "other 2", "other 3"),
        patient_ids=("bad pat 1", "bad pat 2", "bad pat 3"),
        feature_names=("x0",),
        values=np.array([[1.0], [3.0], [5.0]]),
    )
    with pytest.raises(ContractViolationError, match="identical sample_ids"):
        CohortDataset.from_feature_table(dirty_tbl, blocks={"blk": bad_blk}, sanitize_ids=True)

    # 2. from_csv(case_id_col=None, site_id_col=..., sanitize_ids=True, feature_cols=...)
    #    with unrelated string columns succeeds and emits both required findings.
    csv_extra = tmp_path / "extra_strings.csv"
    with csv_extra.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["site_name", "free_text_note", "target", "f0", "f1"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "site_name": "Site Alpha",
                "free_text_note": "unused text A",
                "target": "0",
                "f0": "1.2",
                "f1": "0.5",
            }
        )
        writer.writerow(
            {
                "site_name": "Site Beta",
                "free_text_note": "unused text B",
                "target": "1",
                "f0": "2.4",
                "f1": "1.5",
            }
        )
        writer.writerow(
            {
                "site_name": "Site Alpha",
                "free_text_note": "unused text C",
                "target": "1",
                "f0": "3.1",
                "f1": "2.5",
            }
        )

    ds_csv_auto = CohortDataset.from_csv(
        csv_extra,
        case_id_col=None,
        site_id_col="site_name",
        label_col="target",
        feature_cols=("f0", "f1"),
        sanitize_ids=True,
    )
    assert ds_csv_auto.n_samples == 3
    assert ds_csv_auto.table.feature_names == ("f0", "f1")
    assert ds_csv_auto.site_ids is not None
    assert all(" " not in s for s in ds_csv_auto.site_ids)
    codes = {f.code for f in ds_csv_auto.findings}
    assert "patient_id_defaulted_to_case_id" in codes
    assert "cohort_identifiers_sanitized" in codes

    # Without sanitize_ids=True, dirty site_name in case_id_col=None fails closed.
    with pytest.raises(ContractViolationError, match="site_id"):
        CohortDataset.from_csv(
            csv_extra,
            case_id_col=None,
            site_id_col="site_name",
            label_col="target",
            feature_cols=("f0", "f1"),
            sanitize_ids=False,
        )
    with pytest.raises(ContractViolationError, match="sanitize_ids"):
        CohortDataset.from_csv(csv_extra, case_id_col=None, sanitize_ids=1)  # type: ignore[arg-type]

    # Also test case_id_col=None without feature_cols (load_cohort_csv branch) with dirty site_ids.
    csv_num_dirty_site = tmp_path / "num_dirty_site.csv"
    with csv_num_dirty_site.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["site_name", "target", "f0", "f1"])
        writer.writeheader()
        writer.writerow({"site_name": "Site Alpha", "target": "0", "f0": "1.2", "f1": "0.5"})
        writer.writerow({"site_name": "Site Beta", "target": "1", "f0": "2.4", "f1": "1.5"})
    ds_csv_default = CohortDataset.from_csv(
        csv_num_dirty_site,
        case_id_col=None,
        site_id_col="site_name",
        label_col="target",
        sanitize_ids=True,
    )
    default_codes = {f.code for f in ds_csv_default.findings}
    assert "patient_id_defaulted_to_case_id" in default_codes
    assert "cohort_identifiers_sanitized" in default_codes

    # 3. __post_init__ rejects dirty site_ids and mismatched case_records (site_id & label).
    with pytest.raises(ContractViolationError, match="site_id"):
        CohortDataset(table=clean_tbl, site_ids=("bad site", "site_b"))

    wrong_site_recs = (
        CaseRecord(case_id="CASE_1", patient_id="PAT_1", site_id="site_b"),
        CaseRecord(case_id="CASE_2", patient_id="PAT_2", site_id="site_b"),
    )
    with pytest.raises(ContractViolationError, match="site_ids"):
        CohortDataset(
            table=clean_tbl,
            site_ids=("site_a", "site_b"),
            case_records=wrong_site_recs,
        )

    wrong_label_recs = (
        CaseRecord(case_id="CASE_1", patient_id="PAT_1", label=1),
        CaseRecord(case_id="CASE_2", patient_id="PAT_2", label=0),
    )
    with pytest.raises(ContractViolationError, match="labels"):
        CohortDataset(
            table=clean_tbl,
            labels=np.array([0, 1], dtype=np.int64),
            case_records=wrong_label_recs,
        )


def test_ca004_plan_alignment_and_late_fusion_guards_and_split_digest() -> None:
    raw = _make_classification_data(n_per_site=18, seed=61)
    cohort = CohortDataset.from_dataframe(
        raw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        label_col="target",
        feature_blocks={"clin": ("c0",), "blk_a": ("a0", "a1"), "blk_b": ("b0", "b1")},
    )
    full_cv_plan = cohort.cv_plan(strategy="leave_site_out")
    full_nested = cohort.nested_plan(
        outer_strategy="leave_site_out", n_inner_splits=2, stratify=True, seed=0
    )
    sub_cohort = cohort.subset(cohort.sample_ids[:12])

    # Misaligned plan built before .subset(...) must raise ContractViolationError (not KeyError).
    with pytest.raises(ContractViolationError, match="not present in sample_ids"):
        AuditWorkflow(sub_cohort, plan=full_cv_plan)
    with pytest.raises(ContractViolationError, match="not present in sample_ids"):
        AuditWorkflow(sub_cohort, plan=full_nested)

    sraw = _make_survival_data(n_per_site=12, seed=62)
    scoh = CohortDataset.from_dataframe(
        sraw,
        case_id_col="case_id",
        patient_id_col="patient_id",
        site_id_col="site_id",
        time_col="follow_up_months",
        event_col="event_observed",
        feature_cols=("feat_0",),
    )
    splan = scoh.cv_plan(strategy="leave_site_out")
    with pytest.raises(ContractViolationError, match="not present in sample_ids"):
        run_oof_survival_recalibration(
            sraw["follow_up_months"][:10],
            sraw["event_observed"][:10],
            sraw["risk_score"][:10],
            plan=splan,
            sample_ids=scoh.sample_ids[:10],
            horizon_time=20.0,
        )

    # evaluate_late_fusion rejects CrossValidationPlan and unknown block_names.
    with pytest.raises(ContractViolationError, match="NestedSplitPlan"):
        AuditWorkflow(cohort, plan=full_cv_plan).evaluate_late_fusion(baseline_block="clin")
    with pytest.raises(InputError, match="Unknown block_names"):
        AuditWorkflow(cohort).evaluate_late_fusion(
            baseline_block="clin", block_names=("clin", "no_such_block")
        )

    # When self.plan is None, compile() propagates st.late_fusion.split_digest into RunManifest.
    lf_bundle = (
        AuditWorkflow(cohort, plan=None, seed=0, workflow_name="lf_no_plan")
        .evaluate_late_fusion(
            baseline_block="clin",
            outer_strategy="leave_site_out",
            n_inner_splits=2,
            n_bootstrap=50,
        )
        .compile(report_id="lf_digest_rep", title="Late Fusion Digest", run_id="lf_run_1")
    )
    assert lf_bundle.late_fusion is not None
    assert lf_bundle.run_manifest.split_digest == lf_bundle.late_fusion.split_digest
    assert lf_bundle.run_manifest.split_digest is not None


def test_ca005_to_column_dict_collision_raises_contract_violation() -> None:
    # Feature named "label" collides with exported "label" column.
    tbl_feat_collision = FeatureTable(
        modality="tab",
        sample_ids=("CASE_1", "CASE_2"),
        patient_ids=("PAT_1", "PAT_2"),
        feature_names=("label", "x0"),
        values=np.array([[1.0, 2.0], [3.0, 4.0]]),
    )
    ds_feat_col = CohortDataset(
        table=tbl_feat_collision,
        labels=np.array([0, 1], dtype=np.int64),
    )
    with pytest.raises(ContractViolationError, match="collision"):
        ds_feat_col.to_column_dict()

    # Subgroup colliding with existing feature name or reserved key.
    tbl_clean = FeatureTable(
        modality="tab",
        sample_ids=("CASE_1", "CASE_2"),
        patient_ids=("PAT_1", "PAT_2"),
        feature_names=("x0",),
        values=np.array([[1.0], [3.0]]),
    )
    ds_sg_col = CohortDataset(
        table=tbl_clean,
        subgroups={"x0": ("A", "B")},
    )
    with pytest.raises(ContractViolationError, match="collision"):
        ds_sg_col.to_column_dict()

    ds_sg_res = CohortDataset(
        table=tbl_clean,
        site_ids=("site_a", "site_b"),
        subgroups={"site_id": ("A", "B")},
    )
    with pytest.raises(ContractViolationError, match="collision"):
        ds_sg_res.to_column_dict()
