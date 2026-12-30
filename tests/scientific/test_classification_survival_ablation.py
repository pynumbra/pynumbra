# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pytest

from pynumbra import (
    CaseRef,
    FeatureTable,
    MultimodalCase,
    bootstrap_classification_ci,
    compute_classification_curves,
    compute_kaplan_meier,
    evaluate_classification,
    evaluate_survival,
    run_modality_ablation,
)
from pynumbra.errors import ContractViolationError, InputError


def test_evaluate_classification_analytical_ties_and_confusion() -> None:
    y_true = [0, 0, 1, 1]
    y_score = [0.1, 0.4, 0.4, 0.8]
    metrics = evaluate_classification(y_true, y_score, threshold=0.4)

    # Hand-derived: ranks=[1, 2.5, 2.5, 4] -> U = 6.5 - 3 = 3.5 -> AUROC = 3.5 / 4 = 0.875
    assert metrics.auroc == pytest.approx(0.875)
    # Step AUPRC: 0.5*1.0 + 0.5*(2/3) = 5/6
    assert metrics.auprc == pytest.approx(5.0 / 6.0)
    assert (metrics.tp, metrics.fp, metrics.tn, metrics.fn) == (2, 1, 1, 0)
    assert metrics.sensitivity == pytest.approx(1.0)
    assert metrics.specificity == pytest.approx(0.5)
    assert metrics.ppv == pytest.approx(2.0 / 3.0)
    assert metrics.npv == pytest.approx(1.0)
    assert metrics.f1 == pytest.approx(0.8)
    assert metrics.balanced_accuracy == pytest.approx(0.75)
    assert any(f.code == "uncalibrated_scores" for f in metrics.findings)

    single = evaluate_classification([0, 0, 0], [0.1, 0.2, 0.3], probabilities_calibrated=True)
    assert single.auroc is None
    assert single.auprc is None
    assert single.sensitivity is None
    assert single.to_dict()["n_samples"] == 3
    assert any(f.code == "single_class_cohort" for f in single.findings)

    # Boolean reference labels work and match numeric labels
    bool_res = evaluate_classification([False, True], [0.2, 0.9], threshold=0.5)
    assert bool_res.auroc == pytest.approx(1.0)


def test_evaluate_survival_harrell_c_and_exact_ipcw_brier() -> None:
    # Exact tie handling between event and censored at t=5.0, inverted risk pairs, and reverse order
    m = evaluate_survival(
        event_times=[2.0, 5.0, 5.0, 8.0],
        event_observed=[1, 1, 0, 1],
        risk_scores=[0.9, 0.6, 0.2, 0.1],
    )
    assert m.n_comparable_pairs == 5
    assert m.c_index == pytest.approx(1.0)
    assert m.to_dict()["c_index"] == pytest.approx(1.0)

    # Reversed times, tied risks (0.5 credit), and event_observed bools
    tied = evaluate_survival(
        event_times=[8.0, 2.0, 5.0],
        event_observed=[True, True, False],
        risk_scores=[0.5, 0.5, 0.9],
    )
    assert tied.n_comparable_pairs == 2
    assert tied.c_index == pytest.approx(0.25)

    # Hand-derived Graf IPCW Brier score at tau=3.0:
    # times=[1, 2, 4, 5], events=[1, 0, 1, 0], S=[0.2, 0.6, 0.8, 0.9]
    # G(1^-)=1.0, G(2)=2/3, G(3)=2/3 -> (0.04/1 + 0 + 0.04/(2/3) + 0.01/(2/3)) / 4 = 0.02875
    ipcw = evaluate_survival(
        event_times=[1.0, 2.0, 4.0, 5.0],
        event_observed=[1, 0, 1, 0],
        risk_scores=[0.8, 0.5, 0.4, 0.1],
        survival_probs_by_horizon={3.0: [0.2, 0.6, 0.8, 0.9]},
    )
    assert ipcw.ipcw_brier_by_horizon[3.0] == pytest.approx(0.02875)
    assert ipcw.c_index == pytest.approx(1.0)

    # Uncensored cohort must reduce IPCW Brier identically to ordinary Brier score
    probs = np.array([0.1, 0.3, 0.8, 0.9], dtype=np.float64)
    uncens = evaluate_survival(
        event_times=[1.0, 2.0, 5.0, 6.0],
        event_observed=[1, 1, 1, 1],
        risk_scores=[0.9, 0.7, 0.3, 0.1],
        survival_probs_by_horizon={3.0: probs},
    )
    expected_brier = float(np.mean((np.array([0.0, 0.0, 1.0, 1.0]) - probs) ** 2))
    assert uncens.ipcw_brier_by_horizon[3.0] == pytest.approx(expected_brier)

    all_cens = evaluate_survival([1.0, 2.0], [0, 0], [0.5, 0.2])
    assert all_cens.c_index is None
    assert any(f.code == "no_comparable_pairs" for f in all_cens.findings)


def test_survival_and_classification_reject_invalid_inputs() -> None:
    with pytest.raises(InputError, match="binary"):
        evaluate_classification([0, 2], [0.1, 0.9])
    with pytest.raises(ContractViolationError, match="1D arrays"):
        evaluate_classification([[0]], [[0.1]])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="equal length"):
        evaluate_classification([0, 1], [0.1])
    with pytest.raises(InputError, match="finite"):
        evaluate_classification([0, 1], [0.1, np.nan])
    with pytest.raises(ContractViolationError, match="1D arrays"):
        evaluate_survival([[1.0]], [[1]], [[0.5]])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="non-negative"):
        evaluate_survival([-1.0, 2.0], [1, 1], [0.2, 0.1])
    with pytest.raises(InputError, match="finite and within"):
        evaluate_survival(
            [1.0, 2.0],
            [1, 1],
            [0.2, 0.1],
            survival_probs_by_horizon={1.5: [0.5, 1.2]},
        )
    with pytest.raises(ContractViolationError, match="positive finite float"):
        evaluate_survival(
            [1.0, 2.0],
            [1, 1],
            [0.2, 0.1],
            survival_probs_by_horizon={0.0: [0.5, 0.5]},
        )


def test_run_modality_ablation_additive_oracle_and_already_missing() -> None:
    clin = FeatureTable(
        modality="clinical",
        sample_ids=("S1",),
        patient_ids=("P1",),
        feature_names=("age_z",),
        values=np.array([[1.5]], dtype=np.float64),
    )
    mut = FeatureTable(
        modality="mutations",
        sample_ids=("S1",),
        patient_ids=("P1",),
        feature_names=("TP53",),
        values=np.array([[1.0]], dtype=np.float64),
    )
    case = MultimodalCase(
        case=CaseRef(case_id="P1"),
        expected_modalities=("clinical", "mutations", "transcriptomics"),
        tables={"clinical": clin, "mutations": mut},
    )

    def linear_fusion(mc: MultimodalCase) -> float:
        score = 0.0
        if mc.has_modality("clinical"):
            score += 0.4 * float(mc.tables["clinical"].values[0, 0])
        if mc.has_modality("mutations"):
            score += 1.2 * float(mc.tables["mutations"].values[0, 0])
        if mc.has_modality("transcriptomics"):
            score += 0.5 * float(mc.tables["transcriptomics"].values[0, 0])
        return score

    res = run_modality_ablation(case, linear_fusion, target_name="recurrence_logit")
    assert res.baseline_score == pytest.approx(0.4 * 1.5 + 1.2 * 1.0)
    by_mod = {e.modality: e for e in res.entries}
    assert by_mod["clinical"].status == "ablated"
    assert by_mod["clinical"].delta == pytest.approx(-0.6)
    assert by_mod["mutations"].status == "ablated"
    assert by_mod["mutations"].delta == pytest.approx(-1.2)
    assert by_mod["transcriptomics"].status == "already_missing"
    assert by_mod["transcriptomics"].delta is None
    assert res.to_dict()["target_name"] == "recurrence_logit"
    assert any(f.code == "ood_ablation_caveat" for f in res.findings)

    subset_res = run_modality_ablation(
        case, linear_fusion, modalities_to_ablate=("mutations",), target_name="logit"
    )
    assert [e.modality for e in subset_res.entries] == ["mutations"]

    with pytest.raises(ContractViolationError, match="Unknown modalities"):
        run_modality_ablation(case, linear_fusion, modalities_to_ablate=("pet",))
    with pytest.raises(ContractViolationError, match="must not be empty"):
        run_modality_ablation(case, linear_fusion, modalities_to_ablate=())
    with pytest.raises(InputError, match="finite"):
        run_modality_ablation(case, lambda _: float("nan"))


def test_compute_classification_curves_and_bootstrap_ci_analytical() -> None:
    import json

    y_true = [0, 0, 1, 1]
    y_score = [0.1, 0.4, 0.4, 0.8]
    metrics = evaluate_classification(y_true, y_score, threshold=0.4)
    curves = compute_classification_curves(y_true, y_score, threshold=0.4)

    assert np.allclose(curves.fpr, [0.0, 0.0, 0.5, 1.0])
    assert np.allclose(curves.tpr, [0.0, 0.5, 1.0, 1.0])
    assert np.isinf(curves.roc_thresholds[0])
    assert np.allclose(curves.roc_thresholds[1:], [0.8, 0.4, 0.1])
    assert np.allclose(curves.recall, [0.0, 0.5, 1.0, 1.0])
    assert np.allclose(curves.precision, [1.0, 1.0, 2.0 / 3.0, 0.5])
    assert np.allclose(curves.pr_thresholds, [0.8, 0.4, 0.1])

    # Numerical area from returned curve arrays must match analytical AUROC & AUPRC
    roc_area = float(np.trapezoid(curves.tpr, curves.fpr))
    pr_area = float(np.sum((curves.recall[1:] - curves.recall[:-1]) * curves.precision[1:]))
    assert curves.auroc == pytest.approx(0.875)
    assert roc_area == pytest.approx(0.875)
    assert curves.auprc == pytest.approx(5.0 / 6.0)
    assert pr_area == pytest.approx(5.0 / 6.0)
    assert curves.operating_fpr == pytest.approx(1.0 - (metrics.specificity or 0.0))
    assert curves.operating_tpr == pytest.approx(metrics.sensitivity or 0.0)
    assert curves.operating_precision == pytest.approx(metrics.ppv or 0.0)
    assert curves.operating_recall == pytest.approx(metrics.sensitivity or 0.0)

    # Strict RFC 8259 JSON serializes non-finite roc_thresholds[0] as None
    serialized = curves.to_dict()
    assert serialized["roc_thresholds"][0] is None
    json.dumps(serialized, allow_nan=False)

    # Arrays are frozen / immutable
    with pytest.raises(ValueError, match="read-only"):
        curves.fpr[0] = 0.25

    # Single-class cohort returns explicit empty curves + warning (never fabricated)
    single_neg = compute_classification_curves([0, 0, 0], [0.1, 0.2, 0.3], threshold=0.2)
    assert single_neg.auroc is None
    assert single_neg.auprc is None
    assert single_neg.fpr.size == 0
    assert single_neg.tpr.size == 0
    assert single_neg.precision.size == 0
    assert single_neg.recall.size == 0
    assert single_neg.operating_fpr == pytest.approx(2.0 / 3.0)
    assert single_neg.operating_tpr is None
    assert any(f.code == "single_class_cohort" for f in single_neg.findings)

    # Invalid inputs rejected explicitly
    with pytest.raises(InputError, match="binary"):
        compute_classification_curves([0, 2], [0.1, 0.9])
    with pytest.raises(InputError, match="finite"):
        compute_classification_curves([0, 1], [0.1, np.inf])
    with pytest.raises(ContractViolationError, match="not booleans"):
        compute_classification_curves([0, 1], [False, True])
    with pytest.raises(ContractViolationError, match="finite real scalar"):
        compute_classification_curves([0, 1], [0.2, 0.8], threshold=True)
    with pytest.raises(ContractViolationError, match="finite real scalar"):
        compute_classification_curves([0, 1], [0.2, 0.8], threshold=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="finite real scalar"):
        compute_classification_curves([0, 1], [0.2, 0.8], threshold=1 + 0j)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="finite real scalar"):
        compute_classification_curves([0, 1], [0.2, 0.8], threshold="0.5")  # type: ignore[arg-type]

    # Deterministic stratified bootstrap CI helper
    y_boot = [0, 0, 0, 0, 1, 1, 1, 1]
    s_boot = [0.1, 0.2, 0.55, 0.35, 0.45, 0.7, 0.8, 0.9]
    ci_a = bootstrap_classification_ci(y_boot, s_boot, n_bootstrap=100, ci_level=0.95, seed=123)
    ci_b = bootstrap_classification_ci(y_boot, s_boot, n_bootstrap=100, ci_level=0.95, seed=123)
    assert ci_a == ci_b
    assert ci_a.auroc is not None
    assert ci_a.auroc_ci_low is not None
    assert ci_a.auroc_ci_high is not None
    assert ci_a.auroc_ci_low <= ci_a.auroc <= ci_a.auroc_ci_high
    assert ci_a.auprc is not None
    assert ci_a.auprc_ci_low is not None
    assert ci_a.auprc_ci_high is not None
    assert ci_a.auprc_ci_low <= ci_a.auprc <= ci_a.auprc_ci_high
    json.dumps(ci_a.to_dict(), allow_nan=False)

    ci_single = bootstrap_classification_ci([1, 1, 1], [0.2, 0.4, 0.9], n_bootstrap=20, seed=0)
    assert ci_single.auroc is None
    assert ci_single.auroc_ci_low is None
    assert any(f.code == "single_class_cohort" for f in ci_single.findings)

    with pytest.raises(ContractViolationError, match="n_bootstrap"):
        bootstrap_classification_ci(y_boot, s_boot, n_bootstrap=5)
    with pytest.raises(ContractViolationError, match="ci_level"):
        bootstrap_classification_ci(y_boot, s_boot, ci_level=1.0)
    with pytest.raises(ContractViolationError, match="finite real scalar"):
        bootstrap_classification_ci(y_boot, s_boot, ci_level=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="finite real scalar"):
        bootstrap_classification_ci(y_boot, s_boot, ci_level="0.95")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="finite real scalar"):
        bootstrap_classification_ci(y_boot, s_boot, ci_level=0.9 + 0j)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="seed"):
        bootstrap_classification_ci(y_boot, s_boot, seed=True)

    # Backward compatibility when patient_ids=None
    assert ci_a.clustered is False
    assert ci_a.n_clusters is None

    # 20-patient x 5-row duplicated cohort: clustered CIs must be strictly wider than unclustered.
    base_y = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    base_s = np.array(
        [
            0.10,
            0.18,
            0.25,
            0.35,
            0.42,
            0.48,
            0.55,
            0.60,
            0.30,
            0.22,
            0.38,
            0.45,
            0.52,
            0.58,
            0.65,
            0.72,
            0.78,
            0.84,
            0.88,
            0.93,
        ],
        dtype=np.float64,
    )
    dup_y = np.repeat(base_y, 5)
    dup_s = np.repeat(base_s, 5)
    dup_pids = np.repeat([f"PAT_{i:02d}" for i in range(20)], 5)

    ci_unclustered = bootstrap_classification_ci(dup_y, dup_s, n_bootstrap=500, seed=42)
    ci_clustered = bootstrap_classification_ci(
        dup_y, dup_s, patient_ids=dup_pids, n_bootstrap=500, seed=42
    )
    ci_clustered_2 = bootstrap_classification_ci(
        dup_y, dup_s, patient_ids=dup_pids, n_bootstrap=500, seed=42
    )
    assert ci_clustered == ci_clustered_2
    assert ci_clustered.clustered is True
    assert ci_clustered.n_clusters == 20
    assert ci_clustered.auroc == pytest.approx(ci_unclustered.auroc or 0.0)
    assert ci_clustered.auroc_ci_low is not None
    assert ci_clustered.auroc_ci_high is not None
    assert ci_unclustered.auroc_ci_low is not None
    assert ci_unclustered.auroc_ci_high is not None
    assert (ci_clustered.auroc_ci_high - ci_clustered.auroc_ci_low) > (
        unclustered_auroc_w := (ci_unclustered.auroc_ci_high - ci_unclustered.auroc_ci_low)
    )
    assert unclustered_auroc_w >= 0.0
    assert ci_clustered.auprc_ci_low is not None
    assert ci_clustered.auprc_ci_high is not None
    assert ci_unclustered.auprc_ci_low is not None
    assert ci_unclustered.auprc_ci_high is not None
    assert (ci_clustered.auprc_ci_high - ci_clustered.auprc_ci_low) > (
        ci_unclustered.auprc_ci_high - ci_unclustered.auprc_ci_low
    )

    # Single-class cohort still validates patient_ids strictly.
    with pytest.raises(InputError, match="patient_ids"):
        bootstrap_classification_ci([1, 1, 1], [0.2, 0.4, 0.9], patient_ids=["P1"])


def test_compute_kaplan_meier_analytical_ties_greenwood_and_edges() -> None:
    import json

    # Hand-derived events-before-censoring tie at t=5.0 and zero-survival edge at t=8.0:
    # t=0: n=4, S=1.0, CI=[1.0, 1.0]
    # t=2: n=4, d=1 -> S=0.75, gw=1/(4*3)=1/12, se=0.75*sqrt(1/12)
    # t=5: n=3, d=1, c=1 -> S=0.50, gw=1/12 + 1/(3*2)=1/4, se=0.25; censor tick at S=0.50
    # t=8: n=1, d=1 -> S=0.0, CI=[0.0, 0.0] (no division-by-zero NaN/Inf)
    km = compute_kaplan_meier(
        [2.0, 5.0, 5.0, 8.0],
        [1, 1, 0, 1],
        time_unit="days",
        ci_level=0.95,
    )
    z = float(NormalDist().inv_cdf(0.975))
    assert km.n_samples == 4
    assert km.n_events == 3
    assert km.n_censored == 1
    assert km.time_unit == "days"
    assert km.ci_level == pytest.approx(0.95)
    assert np.allclose(km.times, [0.0, 2.0, 5.0, 8.0])
    assert np.allclose(km.survival, [1.0, 0.75, 0.5, 0.0])

    se_2 = 0.75 * np.sqrt(1.0 / 12.0)
    se_5 = 0.5 * np.sqrt(0.25)
    assert np.allclose(
        km.ci_low,
        [1.0, max(0.0, 0.75 - z * se_2), max(0.0, 0.5 - z * se_5), 0.0],
    )
    assert np.allclose(
        km.ci_high,
        [1.0, min(1.0, 0.75 + z * se_2), min(1.0, 0.5 + z * se_5), 0.0],
    )
    assert np.allclose(km.censored_times, [5.0])
    assert np.allclose(km.censored_survival, [0.5])
    assert km.median_survival == pytest.approx(5.0)
    assert len(km.at_risk_table) == 4
    assert [row["n_at_risk"] for row in km.at_risk_table] == [4, 4, 3, 1]
    assert km.at_risk_table[2]["n_events"] == 1
    assert km.at_risk_table[2]["n_censored"] == 1
    json.dumps(km.to_dict(), allow_nan=False)

    # Arrays & risk table entries are immutable
    with pytest.raises(ValueError, match="read-only"):
        km.survival[0] = 0.1
    with pytest.raises(TypeError):
        km.at_risk_table[0]["n_at_risk"] = 99  # type: ignore[index]

    # All-censored cohort: flat S=1.0, median None, warning finding
    all_c = compute_kaplan_meier([1.0, 3.0, 6.0], [False, False, False], time_unit="years")
    assert all_c.n_events == 0
    assert all_c.n_censored == 3
    assert np.allclose(all_c.times, [0.0, 6.0])
    assert np.allclose(all_c.survival, [1.0, 1.0])
    assert np.allclose(all_c.ci_low, [1.0, 1.0])
    assert np.allclose(all_c.ci_high, [1.0, 1.0])
    assert np.allclose(all_c.censored_times, [1.0, 3.0, 6.0])
    assert np.allclose(all_c.censored_survival, [1.0, 1.0, 1.0])
    assert all_c.median_survival is None
    assert any(f.code == "km_all_censored" for f in all_c.findings)

    # Survival stays above 0.5 -> median_survival is None & trailing censoring extends curve
    hi_s = compute_kaplan_meier([1.0, 2.0, 4.0, 5.0], [1, 0, 0, 0])
    assert np.allclose(hi_s.times, [0.0, 1.0, 5.0])
    assert np.allclose(hi_s.survival, [1.0, 0.75, 0.75])
    assert hi_s.median_survival is None

    # Invalid inputs rejected explicitly
    with pytest.raises(InputError, match="non-negative"):
        compute_kaplan_meier([-2.0, 1.0], [1, 0])
    with pytest.raises(InputError, match="binary"):
        compute_kaplan_meier([1.0, 2.0], [0, 2])
    with pytest.raises(ContractViolationError, match="time_unit"):
        compute_kaplan_meier([1.0, 2.0], [1, 0], time_unit=" ")
    with pytest.raises(ContractViolationError, match="ci_level"):
        compute_kaplan_meier([1.0, 2.0], [1, 0], ci_level=0.0)
    with pytest.raises(ContractViolationError, match="ci_level"):
        compute_kaplan_meier([1.0, 2.0], [1, 0], ci_level=True)
    with pytest.raises(ContractViolationError, match="ci_level"):
        compute_kaplan_meier([1.0, 2.0], [1, 0], ci_level=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="ci_level"):
        compute_kaplan_meier([1.0, 2.0], [1, 0], ci_level="0.95")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="ci_level"):
        compute_kaplan_meier([1.0, 2.0], [1, 0], ci_level=0.95 + 0j)  # type: ignore[arg-type]


def test_compute_kaplan_meier_exact_rational_median_survival() -> None:
    # CA-003: telescoping exact survival at t = n // 2 equals Fraction(1, 2),
    # whereas iterative float64 multiplication drifts slightly above 0.5.
    for n in (24, 28, 30, 38, 44, 46, 54, 62, 66, 74):
        half = n // 2
        ev_times = list(range(1, n + 1))
        ev_obs = [1] * half + [0] * half
        km = compute_kaplan_meier(ev_times, ev_obs)
        assert km.median_survival == pytest.approx(float(half)), f"failed median for n={n}"

    # Counterexample strictly above 0.5 (13/25 = 0.52 > 0.5) must return None.
    km_above = compute_kaplan_meier(list(range(1, 26)), [1] * 12 + [0] * 13)
    assert km_above.median_survival is None
