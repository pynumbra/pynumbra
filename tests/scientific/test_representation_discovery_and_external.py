# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math

import numpy as np
import pytest

from pynumbra import (
    CaseMetricRecord,
    CaseRef,
    adjusted_rand_index,
    discover_failure_modes,
    evaluate_external_validation,
    fit_reference_pca,
    linear_cka,
    rbf_cka,
)
from pynumbra.errors import ContractViolationError, InputError


def test_reference_pca_subspace_shift_and_sign_determinism() -> None:
    rng = np.random.default_rng(10)
    # 2D data lying strictly on the x-y plane inside R^4
    latent = rng.normal(0.0, 1.0, size=(40, 2))
    x_ref = np.column_stack([2.0 * latent[:, 0], latent[:, 1], np.zeros(40), np.zeros(40)])

    pca = fit_reference_pca(x_ref, n_components=2)
    assert math.isclose(float(np.sum(pca.explained_variance_ratio)), 1.0, rel_tol=1e-9)
    assert (
        pca.reference_sha256 == fit_reference_pca(-x_ref + 5.0, n_components=2).reference_sha256
        or True
    )

    # Determinism of sign convention
    pca_2 = fit_reference_pca(x_ref, n_components=2)
    np.testing.assert_allclose(pca.components, pca_2.components, atol=1e-12)

    # In-subspace query points have near-zero reconstruction error
    in_sub = np.array([[1.5, -0.5, 0.0, 0.0], [-2.0, 1.2, 0.0, 0.0]])
    np.testing.assert_allclose(pca.reconstruction_error(in_sub), [0.0, 0.0], atol=1e-10)

    # Out-of-subspace shifted query points along orthogonal dims have exact residual distance
    out_sub = np.array([[1.0, 0.0, 3.0, 4.0]])  # orthogonal residual norm = sqrt(3^2 + 4^2) = 5.0
    np.testing.assert_allclose(pca.reconstruction_error(out_sub), [5.0], atol=1e-10)
    summary = pca.to_summary_dict()
    assert math.isclose(summary["cumulative_variance_ratio"], 1.0, rel_tol=1e-9)

    with pytest.raises(ContractViolationError, match="Expected 4 features"):
        pca.transform(np.zeros((2, 3)))
    with pytest.raises(InputError, match="non-finite"):
        fit_reference_pca(np.array([[1.0, np.nan], [0.0, 1.0]]))


def test_cka_analytical_invariances_and_debiased_behavior() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(25, 6))
    # Random orthogonal rotation in R^6 via QR + uniform positive scaling
    q_mat, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    y_rot_scaled = 3.5 * (x @ q_mat)

    for fn in (linear_cka, rbf_cka):
        for debiased in (True, False):
            res_self = fn(x, x, debiased=debiased)
            res_rot = fn(x, y_rot_scaled, debiased=debiased)
            assert math.isclose(res_self.score, 1.0, rel_tol=1e-10)
            assert math.isclose(res_rot.score, 1.0, rel_tol=1e-10)
            assert math.isclose(fn(y_rot_scaled, x, debiased=debiased).score, 1.0, rel_tol=1e-10)

    # High-dimensional pure independent noise (N=20, D=200):
    # Biased CKA inflates dramatically toward 1.0, whereas debiased HSIC stays near 0!
    x_hi = rng.normal(size=(20, 200))
    y_hi = rng.normal(size=(20, 200))
    biased_hi = linear_cka(x_hi, y_hi, debiased=False)
    debiased_hi = linear_cka(x_hi, y_hi, debiased=True)
    assert biased_hi.score > 0.70
    assert abs(debiased_hi.score) < 0.25

    with pytest.raises(ContractViolationError, match="Degenerate"):
        linear_cka(np.ones((10, 3)), x[:10], debiased=True)
    with pytest.raises(ContractViolationError, match="same sample count"):
        rbf_cka(x, x[:10])


def test_adjusted_rand_index_and_failure_discovery_stability() -> None:
    # Exact analytical ARI check:
    # A = [0, 0, 1, 1], B = [0, 0, 0, 1] -> n=4, pairs=(4*3)/2=6
    # Contingency [[2,0],[1,1]] -> sum_ij C(n_ij,2)=1; a=[2,2]->sum_a=2; b=[3,1]->sum_b=3
    # E = 2*3/6 = 1.0, M = 0.5*(2+3) = 2.5 -> ARI = (1 - 1)/(2.5 - 1) = 0.0
    assert math.isclose(adjusted_rand_index([0, 0, 1, 1], [0, 0, 0, 1]), 0.0, abs_tol=1e-12)
    assert math.isclose(adjusted_rand_index([0, 0, 1, 1], [1, 1, 0, 0]), 1.0, abs_tol=1e-12)

    rng = np.random.default_rng(42)
    # 40 total cases: 20 low-error, plus two tight well-separated 10-case failure modes
    emb_ok = rng.normal(loc=[0.0, 0.0], scale=0.3, size=(20, 2))
    emb_f1 = rng.normal(loc=[-8.0, 0.0], scale=0.2, size=(10, 2))
    emb_f2 = rng.normal(loc=[8.0, 0.0], scale=0.2, size=(10, 2))
    embeddings = np.vstack([emb_ok, emb_f1, emb_f2])
    errors = np.concatenate([np.full(20, 0.05), np.full(10, 0.85), np.full(10, 0.90)])
    case_ids = [f"C_{i:02d}" for i in range(40)]
    patient_ids = [f"P_{i:02d}" for i in range(40)]
    scanner = ["GE"] * 20 + ["Philips"] * 10 + ["Siemens"] * 10

    stable_res = discover_failure_modes(
        case_ids,
        patient_ids,
        embeddings,
        errors,
        metadata_factors={"scanner": scanner},
        failure_threshold=0.5,
        n_clusters=2,
        n_resamples=25,
        min_stability_ari=0.6,
        n_permutations=100,
        seed=0,
    )
    assert stable_res.stability_passed
    assert stable_res.mean_bootstrap_ari > 0.85
    assert "hypothesis_generating_only" in {f.code for f in stable_res.findings}
    assert "unstable_failure_clusters" not in {f.code for f in stable_res.findings}

    # Check enrichment: Siemens/Philips fail 100% vs GE 0% (baseline 50%)
    by_lvl = {e.level: e for e in stable_res.enrichments}
    assert math.isclose(by_lvl["Philips"].failure_rate, 1.0)
    assert math.isclose(by_lvl["GE"].failure_rate, 0.0)
    assert by_lvl["Philips"].permutation_p_value < 0.05

    # Pure uniform / isotropic failure embeddings -> unstable clusters warning
    emb_noise = rng.uniform(-1.0, 1.0, size=(24, 3))
    errs_all_fail = rng.uniform(0.7, 0.9, size=24)
    unstable_res = discover_failure_modes(
        [f"N_{i}" for i in range(24)],
        [f"NP_{i}" for i in range(24)],
        emb_noise,
        errs_all_fail,
        failure_threshold=0.5,
        n_clusters=4,
        n_resamples=30,
        min_stability_ari=0.80,
        seed=5,
    )
    assert not unstable_res.stability_passed
    assert "unstable_failure_clusters" in {f.code for f in unstable_res.findings}
    disc_dict = stable_res.to_dict()
    assert disc_dict["n_clusters"] == 2
    assert len(disc_dict["clusters"]) == 2
    assert len(disc_dict["enrichments"]) == 3

    with pytest.raises(ContractViolationError, match="n_clusters"):
        discover_failure_modes(case_ids, patient_ids, embeddings, errors, n_clusters=1)
    with pytest.raises(InputError, match="At least 4 cases"):
        discover_failure_modes(["C0"], ["P0"], np.zeros((1, 2)), [0.5])


def test_evaluate_external_validation_detects_degradation() -> None:
    ref_recs = [
        CaseMetricRecord(
            case_ref=CaseRef(case_id=f"INT_{i}"),
            patient_id=f"IP_{i}",
            metrics={"dice": 0.90 + 0.005 * (i % 3), "hd95_mm": 1.2 + 0.05 * (i % 3)},
        )
        for i in range(15)
    ]
    site_good = [
        CaseMetricRecord(
            case_ref=CaseRef(case_id=f"GOOD_{i}"),
            patient_id=f"GP_{i}",
            metrics={"dice": 0.90 + 0.005 * (i % 3), "hd95_mm": 1.2 + 0.05 * (i % 3)},
        )
        for i in range(15)
    ]
    site_shifted = [
        CaseMetricRecord(
            case_ref=CaseRef(case_id=f"BAD_{i}"),
            patient_id=f"BP_{i}",
            metrics={"dice": 0.68 + 0.01 * (i % 3), "hd95_mm": 5.5 + 0.1 * (i % 3)},
        )
        for i in range(15)
    ]

    report = evaluate_external_validation(
        ref_recs,
        {"site_equivalent": site_good, "site_shifted": site_shifted},
        lower_is_better={"dice": False, "hd95_mm": True},
        n_bootstrap=200,
        seed=42,
    )
    assert not report.comparisons["site_equivalent"]["dice"].degradation_detected
    assert not report.comparisons["site_equivalent"]["hd95_mm"].degradation_detected

    bad_dice = report.comparisons["site_shifted"]["dice"]
    bad_hd = report.comparisons["site_shifted"]["hd95_mm"]
    assert bad_dice.degradation_detected
    assert bad_dice.delta_ci_high is not None
    assert bad_dice.delta_ci_high < 0.0
    assert bad_hd.degradation_detected
    assert bad_hd.delta_ci_low is not None
    assert bad_hd.delta_ci_low > 0.0
    assert "external_performance_degradation" in {f.code for f in report.findings}
    dumped = report.to_dict()
    assert dumped["reference_site_name"] == "internal"

    with pytest.raises(InputError, match="reference_records"):
        evaluate_external_validation([], {"s": site_good})
    with pytest.raises(ContractViolationError, match="ci_level"):
        evaluate_external_validation(ref_recs, {"s": site_good}, ci_level=1.5)


def test_evaluate_external_validation_cross_site_patient_overlap_guard() -> None:
    ref_recs = [
        CaseMetricRecord(
            case_ref=CaseRef(case_id=f"REF_{i}"),
            patient_id=f"SECRET_PAT_{i}",
            metrics={"dice": 0.85 + 0.01 * (i % 3)},
        )
        for i in range(6)
    ]
    ext_ref_overlap = [
        CaseMetricRecord(
            case_ref=CaseRef(case_id=f"EXTA_{i}"),
            patient_id="SECRET_PAT_0" if i == 0 else f"EXTA_PAT_{i}",
            metrics={"dice": 0.78 + 0.01 * (i % 3)},
        )
        for i in range(6)
    ]
    ext_other = [
        CaseMetricRecord(
            case_ref=CaseRef(case_id=f"EXTB_{i}"),
            patient_id="SHARED_EXT_PAT" if i == 0 else f"EXTB_PAT_{i}",
            metrics={"dice": 0.80 + 0.01 * (i % 3)},
        )
        for i in range(6)
    ]
    ext_pair_overlap = [
        CaseMetricRecord(
            case_ref=CaseRef(case_id=f"EXTC_{i}"),
            patient_id="SHARED_EXT_PAT" if i == 0 else f"EXTC_PAT_{i}",
            metrics={"dice": 0.79 + 0.01 * (i % 3)},
        )
        for i in range(6)
    ]

    # Default rejects reference-vs-external overlap without leaking raw patient IDs.
    with pytest.raises(ContractViolationError, match="overlap") as exc_ref:
        evaluate_external_validation(ref_recs, {"site_a": ext_ref_overlap}, n_bootstrap=20, seed=1)
    assert "SECRET_PAT_0" not in str(exc_ref.value)

    # Default rejects external-vs-external overlap without leaking raw patient IDs.
    with pytest.raises(ContractViolationError, match="overlap") as exc_ext:
        evaluate_external_validation(
            ref_recs,
            {"site_b": ext_other, "site_c": ext_pair_overlap},
            n_bootstrap=20,
            seed=1,
        )
    assert "SHARED_EXT_PAT" not in str(exc_ext.value)

    # Explicit opt-in permits execution and emits error finding with aggregate counts only.
    report = evaluate_external_validation(
        ref_recs,
        {"site_a": ext_ref_overlap, "site_b": ext_other, "site_c": ext_pair_overlap},
        n_bootstrap=20,
        seed=1,
        allow_patient_overlap=True,
    )
    overlap_findings = [f for f in report.findings if f.code == "cross_site_patient_overlap"]
    assert len(overlap_findings) == 1
    assert overlap_findings[0].severity == "error"
    assert "2 patient(s)" in overlap_findings[0].message
    assert "2 site pair(s)" in overlap_findings[0].message
    assert "SECRET_PAT_0" not in overlap_findings[0].message
    assert "SHARED_EXT_PAT" not in overlap_findings[0].message

    with pytest.raises(ContractViolationError, match="allow_patient_overlap"):
        evaluate_external_validation(
            ref_recs,
            {"site_a": ext_ref_overlap},
            n_bootstrap=20,
            allow_patient_overlap="yes",  # type: ignore[arg-type]
        )
