# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from pynumbra import (
    CaseRef,
    FeatureTable,
    MultimodalCase,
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
