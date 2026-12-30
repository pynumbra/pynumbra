# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from types import MappingProxyType

import numpy as np
import pytest

from pynumbra.analysis import AnalysisRequest, AnalysisResult
from pynumbra.core._metrics import sigmoid
from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.evaluation import (
    SiteClassificationSummary,
    SiteGeneralizationReport,
    evaluate_classification,
    evaluate_site_classification,
)
from pynumbra.models import (
    ActivationSummary,
    GradientResult,
    InspectionResult,
    ModelCapability,
    ModelSpec,
    ModelTask,
    PredictionBundle,
    TargetSpec,
)


def test_evaluate_site_classification_simpson_shift_and_calibration_drift() -> None:
    rng = np.random.default_rng(31)
    n_per_site = 150
    y_a = rng.binomial(1, 0.80, size=n_per_site)
    y_b = rng.binomial(1, 0.20, size=n_per_site)
    y = np.concatenate([y_a, y_b]).astype(np.int64)
    sites = np.array(["SiteA"] * n_per_site + ["SiteB"] * n_per_site)

    # SiteA has strong positive bias shifted downward; SiteB shifted upward so pooled AUROC
    # collapses below the sample-weighted within-site AUROC (Simpson's paradox).
    eta_a = 1.4 * y_a - 0.7 - 2.2 + rng.normal(0.0, 0.8, size=n_per_site)
    eta_b = 1.4 * y_b - 0.7 + 2.2 + rng.normal(0.0, 0.8, size=n_per_site)
    probs = sigmoid(np.concatenate([eta_a, eta_b]))

    report = evaluate_site_classification(
        y,
        probs,
        sites,
        probabilities_calibrated=True,
        min_site_samples=15,
        simpson_gap_threshold=0.05,
    )
    assert isinstance(report, SiteGeneralizationReport)
    assert report.n_samples == 300
    assert report.n_sites == 2
    assert report.pooled_auroc == pytest.approx(evaluate_classification(y, probs).auroc or 0.0)
    assert report.weighted_within_site_auroc is not None
    assert report.simpson_gap is not None
    assert report.simpson_gap >= 0.05
    assert report.pooled_brier_score is not None
    assert report.pooled_ece is not None
    assert report.pooled_oe_ratio is not None

    by_site = {s.site_id: s for s in report.site_summaries}
    assert isinstance(by_site["SiteA"], SiteClassificationSummary)
    assert by_site["SiteA"].auroc is not None
    assert by_site["SiteA"].auroc > 0.75
    assert by_site["SiteA"].oe_ratio is not None
    assert by_site["SiteA"].oe_ratio > 1.25
    assert by_site["SiteB"].oe_ratio is not None
    assert by_site["SiteB"].oe_ratio < 0.80

    codes = {f.code for f in report.findings}
    assert "pooled_site_simpson_shift" in codes
    assert "site_calibration_drift" in codes

    decoded = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert decoded["n_sites"] == 2
    assert len(decoded["site_summaries"]) == 2

    # Uncalibrated raw logits mode skips calibration fields cleanly.
    raw_logits = np.concatenate([eta_a, eta_b])
    uncal = evaluate_site_classification(y, raw_logits, sites, probabilities_calibrated=False)
    assert uncal.pooled_brier_score is None
    assert uncal.pooled_oe_ratio is None
    assert uncal.site_summaries[0].ece is None
    assert json.loads(json.dumps(uncal.to_dict(), allow_nan=False))["pooled_brier_score"] is None


def test_evaluate_site_classification_rejections() -> None:
    y = np.array([0, 1] * 10, dtype=np.int64)
    p = np.linspace(0.1, 0.9, 20)
    sites = np.array(["A"] * 10 + ["B"] * 10)

    with pytest.raises(InputError, match="min_site_samples"):
        evaluate_site_classification(y, p, sites, min_site_samples=1)
    with pytest.raises(InputError, match="simpson_gap_threshold"):
        evaluate_site_classification(y, p, sites, simpson_gap_threshold=-0.01)
    with pytest.raises(InputError, match="n_bins"):
        evaluate_site_classification(y, p, sites, n_bins=0)
    with pytest.raises(InputError, match="1D arrays"):
        evaluate_site_classification(y[:, None], p, sites)
    with pytest.raises(InputError, match="equal length"):
        evaluate_site_classification(y[:-1], p, sites)
    with pytest.raises(InputError, match="both classes"):
        evaluate_site_classification(np.zeros(20, dtype=np.int64), p, sites)
    bad_p = p.copy()
    bad_p[0] = np.nan
    with pytest.raises(InputError, match="finite"):
        evaluate_site_classification(y, bad_p, sites)
    with pytest.raises(InputError, match="in \\[0, 1\\]"):
        evaluate_site_classification(y, np.linspace(-1.0, 2.0, 20), sites)
    with pytest.raises(InputError, match="non-empty strings"):
        evaluate_site_classification(y, p, [" "] * 10 + ["B"] * 10)
    with pytest.raises(InputError, match=">= 2 distinct sites"):
        evaluate_site_classification(y, p, ["Only"] * 20)


def test_mapping_proxy_safe_to_dict_serialization() -> None:
    spec = ModelSpec(
        name="demo_model",
        adapter="callable",
        framework="python",
        task=ModelTask.SEGMENTATION,
        input_axes=("slice", "row", "column"),
        output_names=("seg",),
        capabilities=frozenset({ModelCapability.PREDICT, ModelCapability.GRADIENTS}),
        metadata={"nested": MappingProxyType({"k": 1.5, "flag": True})},  # type: ignore[dict-item]
    )
    spec_json = json.loads(json.dumps(spec.to_dict(), allow_nan=False))
    assert spec_json["metadata"]["nested"]["k"] == pytest.approx(1.5)

    bundle = PredictionBundle(
        model_name="demo_model",
        task=ModelTask.SEGMENTATION,
        probabilities={"seg": np.full((2, 3, 4), 0.25, dtype=np.float32)},
        logits={"seg": np.zeros((2, 3, 4), dtype=np.float32)},
        warnings=(Finding(code="info_note", message="synthetic", severity="info"),),
    )
    assert isinstance(bundle.probabilities, MappingProxyType)
    b_dict = bundle.to_dict()
    assert b_dict == bundle.to_summary_dict()
    assert json.loads(json.dumps(b_dict, allow_nan=False))["probabilities"]["seg"]["shape"] == [
        2,
        3,
        4,
    ]
    assert bundle.probabilities["seg"].flags.writeable is False

    target = TargetSpec(output_name="seg", source="logits", reduction="mean")
    grad = GradientResult(
        prediction=bundle,
        target=target,
        target_scalar=0.5,
        input_gradient=np.ones((2, 3, 4), dtype=np.float32),
        gradient_l2_norm=float(np.sqrt(24.0)),
        gradient_max_abs=1.0,
    )
    g_dict = grad.to_dict()
    assert g_dict == grad.to_summary_dict()
    assert json.loads(json.dumps(g_dict, allow_nan=False))["gradient_shape"] == [2, 3, 4]

    act = ActivationSummary(
        layer_name="layer0",
        call_index=0,
        shape=(1, 2, 3),
        dtype="float32",
        nbytes=24,
        mean=0.0,
        std=1.0,
        min=-1.0,
        max=1.0,
        l2_norm=2.0,
        zero_fraction=0.0,
        nonfinite_count=0,
    )
    insp = InspectionResult(
        prediction=bundle,
        activations=(act,),
        total_captured_nbytes=24,
        total_retained_nbytes=0,
    )
    assert json.loads(json.dumps(insp.to_dict(), allow_nan=False))["total_captured_nbytes"] == 24

    req = AnalysisRequest(
        method="attribution.test",
        target=target,
        parameters={"nested": MappingProxyType({"steps": 4})},  # type: ignore[dict-item]
    )
    res = AnalysisResult(
        request=req,
        metrics={"score": np.float64(0.75), "undefined": float("nan")},
        spatial_map=np.zeros((2, 3, 4), dtype=np.float32),
        metadata={
            "nested": MappingProxyType({"arr": np.ones((2, 2), dtype=np.float32), "tag": "ok"})
        },
    )
    assert isinstance(res.metadata, MappingProxyType)
    assert isinstance(res.metrics, MappingProxyType)
    r_dict = res.to_dict()
    assert r_dict == res.to_summary_dict()
    r_json = json.loads(json.dumps(r_dict, allow_nan=False))
    assert r_json["metrics"]["score"] == pytest.approx(0.75)
    assert r_json["metrics"]["undefined"] is None
    assert r_json["metadata"]["nested"]["arr"]["shape"] == [2, 2]
    assert r_json["metadata"]["nested"]["tag"] == "ok"
    assert res.spatial_map is not None
    assert res.spatial_map.flags.writeable is False


def test_evaluate_site_classification_patient_overlap_and_clustered_ci() -> None:
    # 20 patients (10 SiteA, 10 SiteB) x 5 duplicated rows each = 100 rows.
    y_site = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
    s_a = np.array([0.12, 0.28, 0.35, 0.52, 0.61, 0.44, 0.58, 0.72, 0.81, 0.90])
    s_b = np.array([0.15, 0.24, 0.46, 0.55, 0.65, 0.38, 0.50, 0.68, 0.79, 0.88])
    y_dup = np.repeat(np.concatenate([y_site, y_site]), 5)
    s_dup = np.repeat(np.concatenate([s_a, s_b]), 5)
    sites_dup = np.array(["SiteA"] * 50 + ["SiteB"] * 50)
    pids_dup = np.repeat([f"PAT_{i:02d}" for i in range(20)], 5)

    # Backward compatibility: no patient_ids and no n_bootstrap -> CI fields are None.
    plain = evaluate_site_classification(y_dup, s_dup, sites_dup)
    assert plain.pooled_auroc_ci_low is None
    assert plain.pooled_auroc_ci_high is None
    assert all(s.auroc_ci_low is None and s.auroc_ci_high is None for s in plain.site_summaries)

    # Clustered bootstrap CIs are strictly wider than unclustered row-level CIs.
    unclustered = evaluate_site_classification(y_dup, s_dup, sites_dup, n_bootstrap=500, seed=17)
    clustered = evaluate_site_classification(
        y_dup, s_dup, sites_dup, patient_ids=pids_dup, n_bootstrap=500, seed=17
    )
    assert clustered.pooled_auroc_ci_low is not None
    assert clustered.pooled_auroc_ci_high is not None
    assert unclustered.pooled_auroc_ci_low is not None
    assert unclustered.pooled_auroc_ci_high is not None
    assert (clustered.pooled_auroc_ci_high - clustered.pooled_auroc_ci_low) > (
        unclustered.pooled_auroc_ci_high - unclustered.pooled_auroc_ci_low
    )
    by_c = {s.site_id: s for s in clustered.site_summaries}
    by_u = {s.site_id: s for s in unclustered.site_summaries}
    for sid in ("SiteA", "SiteB"):
        c_lo = by_c[sid].auroc_ci_low
        c_hi = by_c[sid].auroc_ci_high
        u_lo = by_u[sid].auroc_ci_low
        u_hi = by_u[sid].auroc_ci_high
        assert c_lo is not None
        assert c_hi is not None
        assert u_lo is not None
        assert u_hi is not None
        assert (c_hi - c_lo) > (u_hi - u_lo)

    # Cross-site patient_id overlap is rejected by default without leaking raw IDs.
    pids_overlap = pids_dup.copy()
    pids_overlap[50] = "SECRET_OVERLAP_ID"
    pids_overlap[0] = "SECRET_OVERLAP_ID"
    with pytest.raises(ContractViolationError, match="overlap") as exc_info:
        evaluate_site_classification(y_dup, s_dup, sites_dup, patient_ids=pids_overlap)
    assert "SECRET_OVERLAP_ID" not in str(exc_info.value)

    # Explicit opt-in permits execution and emits aggregate-only error finding.
    allowed = evaluate_site_classification(
        y_dup,
        s_dup,
        sites_dup,
        patient_ids=pids_overlap,
        allow_patient_overlap=True,
        n_bootstrap=20,
        seed=1,
    )
    overlap_findings = [f for f in allowed.findings if f.code == "cross_site_patient_overlap"]
    assert len(overlap_findings) == 1
    assert overlap_findings[0].severity == "error"
    assert "1 patient(s)" in overlap_findings[0].message
    assert "1 site pair(s)" in overlap_findings[0].message
    assert "SECRET_OVERLAP_ID" not in overlap_findings[0].message

    # Parameter validation checks.
    with pytest.raises(ContractViolationError, match="allow_patient_overlap"):
        evaluate_site_classification(
            y_dup,
            s_dup,
            sites_dup,
            allow_patient_overlap="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(ContractViolationError, match="n_bootstrap"):
        evaluate_site_classification(y_dup, s_dup, sites_dup, n_bootstrap=5)
    with pytest.raises(ContractViolationError, match="seed"):
        evaluate_site_classification(y_dup, s_dup, sites_dup, seed=-1)
    with pytest.raises(ContractViolationError, match="ci_level"):
        evaluate_site_classification(y_dup, s_dup, sites_dup, ci_level=1.0)
