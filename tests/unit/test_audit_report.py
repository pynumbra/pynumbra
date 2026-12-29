# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pynumbra.analysis.attribution import AttributionSanityResult
from pynumbra.analysis.decision_stability import DecisionFlipAuditResult
from pynumbra.analysis.interventions import PerturbationStabilityResult
from pynumbra.analysis.signal_audit import SignalAuditResult, audit_feature_signals
from pynumbra.analysis.uncertainty import calibration_metrics
from pynumbra.artifacts import (
    AUDIT_REPORT_SCHEMA,
    AUDIT_REPORT_SCHEMA_VERSION,
    AuditReport,
    ChecklistItem,
    build_audit_report,
    build_run_manifest,
    write_audit_report_csv_dir,
    write_audit_report_json,
    write_audit_report_markdown,
)
from pynumbra.core.cohort_audit import CohortRow, audit_cohort_integrity
from pynumbra.core.findings import Finding
from pynumbra.core.identity import CaseRef
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.evaluation.cohort import CaseMetricRecord
from pynumbra.evaluation.decision import (
    decision_curve_analysis,
    survival_decision_curve_analysis,
)
from pynumbra.evaluation.external import (
    evaluate_external_validation,
    evaluate_site_classification,
    evaluate_site_survival,
)
from pynumbra.evaluation.survival import (
    evaluate_horizon_survival_calibration,
    fit_survival_recalibrator,
)


def _sample_cohort_audit() -> Any:
    rows = [
        CohortRow(
            case_id=f"C{i:02d}",
            patient_id=f"P{i // 2:02d}",
            site_id="SITE_A" if i < 6 else "SITE_B",
            timepoint=float(i % 2),
            label=int(i % 2),
            secondary_labels={"reviewer_2": int(i % 2)},
            metadata={"age": float(50 + i), "biomarker": None if i == 3 else float(i)},
        )
        for i in range(12)
    ]
    return audit_cohort_integrity(rows)


def _sample_signal_audit() -> SignalAuditResult:
    rng = np.random.default_rng(7)
    n = 40
    y = np.array([0, 1] * (n // 2), dtype=int)
    sites = np.array(["SITE_A"] * (n // 2) + ["SITE_B"] * (n // 2))
    x = np.column_stack(
        [
            y.astype(float) + 0.1 * rng.normal(size=n),
            rng.normal(size=n),
        ]
    )
    table = FeatureTable(
        modality="tabular",
        sample_ids=tuple(f"S{i:02d}" for i in range(n)),
        patient_ids=tuple(f"P{i:02d}" for i in range(n)),
        feature_names=("feat_sig", "feat_noise"),
        values=x,
    )
    return audit_feature_signals(table, y, sites)


def _sample_live_artifacts() -> dict[str, Any]:
    rng = np.random.default_rng(42)
    n = 60
    y = np.array([0, 1] * (n // 2), dtype=int)
    probs = np.clip(0.2 + 0.6 * y + rng.normal(0.0, 0.12, size=n), 0.01, 0.99)
    sites = np.array(["SITE_A"] * 30 + ["SITE_B"] * 30)
    patients = np.array([f"PAT_{i // 2:02d}" for i in range(n)])

    times = np.linspace(2.0, 48.0, n) + rng.uniform(0.0, 6.0, size=n)
    events = np.array([1 if (i % 3 != 0) else 0 for i in range(n)], dtype=int)
    risks = np.linspace(0.8, -0.8, n) + rng.normal(0.0, 0.9, size=n)
    surv_prob = np.clip(np.exp(-np.exp(risks - 0.5)), 0.02, 0.98)

    cohort_audit = _sample_cohort_audit()
    signal_audit = _sample_signal_audit()
    site_cls = evaluate_site_classification(y, probs, sites, n_bins=5, min_site_samples=10)
    site_surv = evaluate_site_survival(
        times,
        events,
        risks,
        sites,
        patient_ids=patients,
        horizon_time=24.0,
        predicted_survival=surv_prob,
        n_bootstrap=20,
        seed=0,
    )
    ref_records = [
        CaseMetricRecord(CaseRef(case_id=f"R{i}"), f"P{i}", {"score": 0.8 + 0.01 * i})
        for i in range(6)
    ]
    ext_records = [
        CaseMetricRecord(CaseRef(case_id=f"E{i}"), f"Q{i}", {"score": 0.72 + 0.01 * i})
        for i in range(6)
    ]
    ext_val = evaluate_external_validation(
        ref_records,
        {"SITE_B": ext_records},
        reference_site_name="SITE_A",
        n_bootstrap=50,
        seed=0,
    )
    calibration = calibration_metrics(probs, y, n_bins=5)
    surv_cal = evaluate_horizon_survival_calibration(
        times, events, surv_prob, horizon_time=24.0, n_bins=4
    )
    recal = fit_survival_recalibrator(
        times, events, risks, horizon_time=24.0, method="slope_intercept"
    )
    dca = decision_curve_analysis(y, probs, thresholds=[0.1, 0.25, 0.5, 0.75])
    sdca = survival_decision_curve_analysis(
        times,
        events,
        1.0 - surv_prob,
        horizon_time=24.0,
        thresholds=[0.1, 0.25, 0.5, 0.75],
    )
    perturb = PerturbationStabilityResult(
        perturbation_name="contour_shift_1mm",
        n_samples=30,
        spearman_rho=0.94,
        icc_agreement=0.92,
        mean_abs_delta=0.03,
        median_abs_delta=0.02,
        p95_abs_delta=0.07,
        max_abs_delta=0.11,
        threshold=0.5,
        n_reclassified=1,
        reclassification_rate=1 / 30,
        findings=(),
    )
    flip = DecisionFlipAuditResult(
        policy_name="risk_tier_v1",
        n_cases=30,
        flip_count=2,
        flip_rate=2 / 30,
        escalation_count=1,
        escalation_rate=0.5,
        deescalation_count=1,
        deescalation_rate=0.5,
        tier_confusion={"low": {"low": 14, "high": 1}, "high": {"low": 1, "high": 14}},
        condition_flip_counts={"score_band": 2},
        case_records=(),
        flip_detection_auroc=0.82,
        flip_risk_coverage=None,
        findings=(),
    )
    attr = AttributionSanityResult(
        control_name="layer_randomization",
        signed_spearman_rho=0.12,
        unsigned_spearman_rho=0.45,
        unsigned_vs_input_delta_rho=0.18,
        passed_signed_check=True,
        unsigned_input_artifact_detected=False,
        findings=(),
    )
    manifest = build_run_manifest(
        run_id="run_001",
        workflow="evaluation.multisite",
        status="completed",
        seed=42,
        split_digest="a" * 64,
        model={"name": "linear_baseline", "version": "1.0"},
        input_digests={"cohort_sha256": "b" * 64},
        outputs={"n_samples": n},
        findings=(Finding(code="info_note", message="Completed cleanly.", severity="info"),),
    )
    return {
        "run_manifests": [manifest],
        "cohort_audit": cohort_audit,
        "signal_audit": signal_audit,
        "external_validation": ext_val,
        "site_classification": site_cls,
        "site_survival": site_surv,
        "calibration": calibration,
        "survival_calibration": surv_cal,
        "recalibration": recal,
        "decision_curve": dca,
        "survival_decision_curve": sdca,
        "perturbation_stability": perturb,
        "decision_flip_audit": flip,
        "attribution_sanity": attr,
    }


def _parse_csv(text: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(text, newline="")))


def test_empty_report_never_fabricates_verified_statuses() -> None:
    r1 = build_audit_report(report_id="empty_01", title="Empty Report")
    r2 = build_audit_report(report_id="empty_01", title="Empty Report")

    assert r1.to_json() == r2.to_json()
    assert r1.content_digest() == r2.content_digest()

    payload = r1.to_dict()
    assert payload["schema"] == AUDIT_REPORT_SCHEMA
    assert payload["schema_version"] == AUDIT_REPORT_SCHEMA_VERSION
    assert payload["checklist_summary"]["verified"] == 0
    assert payload["checklist_summary"]["failed"] == 0
    assert "research use only" in payload["limitations"][0].lower()

    frameworks = {item.framework for item in r1.checklist}
    assert frameworks == {
        "TRIPOD+AI (BMJ 2024)",
        "CLAIM 2024",
        "FUTURE-AI (BMJ 2025)",
        "PROBAST+AI (BMJ 2025)",
    }
    for item in r1.checklist:
        assert item.status == "requires_human_review"
        if not item.machine_verifiable:
            assert item.evidence_sections == ()

    md = r1.to_markdown()
    assert "Research Use Only" in md
    assert "No run manifests supplied." in md
    assert "No findings recorded." in md
    assert "No evaluation or audit sections supplied." in md


@pytest.mark.parametrize("task_type", ["segmentation", "dose", "extraction"])
def test_task_type_not_applicable_and_evidence_override(task_type: str) -> None:
    report = build_audit_report(
        report_id=f"na_{task_type}",
        title="Task NA Check",
        task_type=task_type,
    )
    by_id = {item.item_id: item for item in report.checklist}
    assert by_id["TRIPOD-AI-16"].status == "not_applicable"
    assert by_id["TRIPOD-AI-17"].status == "not_applicable"
    assert by_id["PROBAST-AI-D2"].status == "not_applicable"
    assert by_id["PROBAST-AI-D4a"].status == "not_applicable"
    assert by_id["CLAIM-31"].status == (
        "not_applicable" if task_type == "extraction" else "requires_human_review"
    )

    # Supplying calibration even for segmentation evaluates actual evidence honestly.
    with_evidence = build_audit_report(
        report_id=f"ev_{task_type}",
        title="Override Check",
        task_type=task_type,
        calibration={"converged": False, "n_samples": 10},
    )
    by_id_ev = {item.item_id: item for item in with_evidence.checklist}
    assert by_id_ev["TRIPOD-AI-16"].status == "failed"


def test_live_objects_match_deserialized_json_dicts_byte_for_byte() -> None:
    artifacts = _sample_live_artifacts()
    live_report = build_audit_report(
        report_id="full_live_01",
        title="Full Multi-Site Audit",
        task_type="multimodal",
        **artifacts,
    )

    dict_kwargs: dict[str, Any] = {
        key: ([m.to_dict() for m in val] if key == "run_manifests" else val.to_dict())
        for key, val in artifacts.items()
    }
    dict_report = build_audit_report(
        report_id="full_live_01",
        title="Full Multi-Site Audit",
        task_type="multimodal",
        **dict_kwargs,
    )

    assert live_report.to_json() == dict_report.to_json()
    assert live_report.content_digest() == dict_report.content_digest()
    assert live_report.to_markdown() == dict_report.to_markdown()
    assert live_report.to_csv_tables() == dict_report.to_csv_tables()

    by_id = {item.item_id: item for item in live_report.checklist}
    assert by_id["TRIPOD-AI-03"].status == "requires_human_review"
    assert by_id["TRIPOD-AI-03"].machine_verifiable is False
    assert by_id["CLAIM-06"].status == "requires_human_review"
    assert by_id["FUTURE-AI-G1"].status == "requires_human_review"
    assert by_id["PROBAST-AI-D1"].status == "requires_human_review"

    assert by_id["TRIPOD-AI-09"].status == "verified"
    assert by_id["TRIPOD-AI-12"].status == "verified"
    assert "split_digest=present" in by_id["TRIPOD-AI-12"].rationale
    assert by_id["CLAIM-31"].status == "verified"

    tables = live_report.to_csv_tables()
    expected_tables = {
        "run_manifests.csv",
        "findings.csv",
        "checklist.csv",
        "section_summaries.csv",
        "site_classification.csv",
        "site_survival.csv",
        "decision_curve.csv",
        "survival_decision_curve.csv",
        "calibration_bins.csv",
        "survival_calibration_bins.csv",
        "signal_audit_features.csv",
        "cohort_missingness.csv",
    }
    assert expected_tables.issubset(tables.keys())
    for csv_text in tables.values():
        assert "\r" not in csv_text
        rows = _parse_csv(csv_text)
        assert len(rows) >= 1

    # Verify headers and populated rows for section-specific CSV tables.
    cls_rows = _parse_csv(tables["site_classification.csv"])
    assert cls_rows[0][:4] == ["site_id", "n_samples", "n_positive", "prevalence"]
    assert len(cls_rows) == 3

    surv_rows = _parse_csv(tables["site_survival.csv"])
    assert surv_rows[0][:5] == ["site_id", "n_samples", "n_events", "event_rate", "c_index"]
    assert len(surv_rows) == 3

    dca_rows = _parse_csv(tables["decision_curve.csv"])
    assert dca_rows[0] == [
        "threshold",
        "net_benefit_model",
        "net_benefit_all",
        "net_benefit_none",
        "net_interventions_avoided_per_100",
    ]
    assert len(dca_rows) == 5

    sdca_rows = _parse_csv(tables["survival_decision_curve.csv"])
    assert sdca_rows[0] == dca_rows[0]
    assert len(sdca_rows) == 5

    cal_rows = _parse_csv(tables["calibration_bins.csv"])
    assert cal_rows[0] == ["bin_index", "count", "mean_confidence", "observed_accuracy"]
    assert len(cal_rows) == 6

    scal_rows = _parse_csv(tables["survival_calibration_bins.csv"])
    assert scal_rows[0] == [
        "bin_index",
        "n_samples",
        "n_events_by_horizon",
        "mean_predicted_event_probability",
        "km_observed_event_probability",
    ]
    assert len(scal_rows) >= 2

    sig_rows = _parse_csv(tables["signal_audit_features.csv"])
    assert sig_rows[0][:2] == ["feature_name", "within_site_auroc"]
    assert len(sig_rows) == 3

    miss_rows = _parse_csv(tables["cohort_missingness.csv"])
    assert miss_rows[0] == ["scope", "field_name", "missing_rate", "missingness_gap"]
    assert any(row[0] == "overall" for row in miss_rows[1:])


def test_blocking_failures_and_warning_propagation() -> None:
    failed_manifest = build_run_manifest(
        run_id="run_fail",
        workflow="eval.test",
        status="failed",
        seed=1,
        split_digest=None,
        model=None,
        findings=(Finding(code="warn_m", message="Minor caveat.", severity="warning"),),
    )
    report = build_audit_report(
        report_id="fail_01",
        title="Failure Cases",
        task_type="classification",
        run_manifests=[failed_manifest],
        cohort_audit={
            "duplicate_case_ids": ["C01"],
            "cross_site_patient_ids": ["P01"],
            "overall_missingness": {},
            "site_missingness": {},
            "findings": [],
        },
        calibration={"converged": False, "n_samples": 20, "bin_counts": [10, 10]},
        recalibration={"converged": False, "method": "slope_intercept"},
        attribution_sanity={
            "passed_signed_check": False,
            "unsigned_input_artifact_detected": True,
            "findings": [],
        },
        decision_curve={
            "n_samples": 20,
            "thresholds": [0.2],
            "net_benefit_model": [0.1],
            "net_benefit_all": [0.1],
            "net_benefit_none": [0.0],
            "net_interventions_avoided_per_100": [0.0],
            "findings": [
                {"code": "dca_warn", "severity": "warning", "message": "Warn only."},
            ],
        },
        perturbation_stability={
            "perturbation_name": "jitter",
            "findings": [
                {"code": "fatal_instability", "severity": "critical", "message": "Severe drop."},
            ],
        },
    )

    by_id = {item.item_id: item for item in report.checklist}
    assert by_id["TRIPOD-AI-09"].status == "failed"
    assert "duplicate_case_ids=1" in by_id["TRIPOD-AI-09"].rationale
    assert "cross_site_patient_ids=1" in by_id["TRIPOD-AI-09"].rationale
    assert by_id["PROBAST-AI-D4b"].status == "failed"
    assert by_id["TRIPOD-AI-12"].status == "failed"
    assert by_id["CLAIM-15"].status == "failed"
    assert by_id["CLAIM-22"].status == "failed"
    assert by_id["FUTURE-AI-T1"].status == "failed"
    assert by_id["TRIPOD-AI-16"].status == "failed"
    assert by_id["PROBAST-AI-D4a"].status == "failed"
    assert by_id["CLAIM-31"].status == "failed"
    assert by_id["FUTURE-AI-E1"].status == "failed"
    assert by_id["CLAIM-28"].status == "failed"
    assert "fatal_instability" in by_id["CLAIM-28"].finding_codes

    # Warning-only section remains verified and carries warning finding codes.
    assert by_id["TRIPOD-AI-17"].status == "verified"
    assert by_id["TRIPOD-AI-17"].finding_codes == ("dca_warn",)
    assert "warnings: dca_warn" in by_id["TRIPOD-AI-17"].rationale


def test_finding_deduplication_and_deterministic_sorting() -> None:
    dup = Finding(code="alpha", message="Same msg", severity="warning")
    report = build_audit_report(
        report_id="dedup_01",
        title="Dedup Check",
        extra_findings=[
            {"code": "zeta", "severity": "info", "message": "Info msg"},
            dup,
            dup.to_dict(),
            {"code": "beta", "severity": "error", "message": "Err msg"},
            {"code": "gamma", "severity": "critical", "message": "Crit msg"},
        ],
    )
    assert [(f.severity, f.code) for f in report.findings] == [
        ("critical", "gamma"),
        ("error", "beta"),
        ("warning", "alpha"),
        ("info", "zeta"),
    ]


def test_nonfinite_float_and_numpy_normalization() -> None:
    report = build_audit_report(
        report_id="norm_01",
        title="Normalization Check",
        extra_sections={
            "custom_metrics": {
                "nan_val": float("nan"),
                "inf_val": math.inf,
                "ninf_val": -math.inf,
                "np_bool": np.bool_(True),
                "np_int": np.int64(7),
                "np_float": np.float32(1.5),
                "np_nan": np.float64("nan"),
                "np_arr": np.array([1.0, float("inf"), 3.0]),
                "nested_tuple": (1, 2, {"a": None}),
            },
            "empty_nested": {"items": [1, 2, 3]},
        },
    )
    parsed = json.loads(report.to_json())
    cm = parsed["sections"]["custom_metrics"]
    assert cm["nan_val"] is None
    assert cm["inf_val"] is None
    assert cm["ninf_val"] is None
    assert cm["np_bool"] is True
    assert cm["np_int"] == 7
    assert cm["np_float"] == 1.5
    assert cm["np_nan"] is None
    assert cm["np_arr"] == [1.0, None, 3.0]
    assert cm["nested_tuple"] == [1, 2, {"a": None}]
    assert "Section payload recorded" in report.to_markdown()


@pytest.mark.parametrize(
    "phi_key",
    [
        "PatientName",
        "PatientID",
        "PatientBirthDate",
        "StudyDate",
        "InstitutionName",
        "ReferringPhysicianName",
        "AccessionNumber",
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "SOPInstanceUID",
    ],
)
def test_rejects_raw_dicom_phi_keys_without_echoing_value(phi_key: str) -> None:
    secret = "SECRET_SHOULD_NOT_LEAK_12345"
    with pytest.raises(ContractViolationError) as exc_info:
        build_audit_report(
            report_id="phi_01",
            title="PHI Test",
            extra_sections={"bad": {"nested": [{phi_key: secret}]}},
        )
    assert phi_key in str(exc_info.value)
    assert secret not in str(exc_info.value)


def test_validation_error_branches() -> None:
    with pytest.raises(ContractViolationError, match="report_id"):
        build_audit_report(report_id="bad id!", title="Title")
    with pytest.raises(ContractViolationError, match="title"):
        build_audit_report(report_id="ok_01", title="   ")
    with pytest.raises(InputError, match="task_type"):
        build_audit_report(report_id="ok_01", title="Title", task_type="invalid")

    with pytest.raises(ContractViolationError, match=r"ChecklistItem\.status"):
        ChecklistItem(
            framework="X",
            item_id="1",
            title="T",
            status="pass",  # type: ignore[arg-type]
            machine_verifiable=True,
        )
    with pytest.raises(ContractViolationError, match="framework"):
        ChecklistItem(
            framework="",
            item_id="1",
            title="T",
            status="verified",
            machine_verifiable=True,
        )
    with pytest.raises(ContractViolationError, match="item_id"):
        ChecklistItem(
            framework="X",
            item_id=" ",
            title="T",
            status="verified",
            machine_verifiable=True,
        )
    with pytest.raises(ContractViolationError, match="title"):
        ChecklistItem(
            framework="X",
            item_id="1",
            title="",
            status="verified",
            machine_verifiable=True,
        )

    with pytest.raises(ContractViolationError, match="title"):
        AuditReport(report_id="ok_01", title="", task_type="unspecified")
    with pytest.raises(InputError, match="task_type"):
        AuditReport(report_id="ok_01", title="T", task_type="nope")

    # Malformed mappings, objects, findings, extra_sections, limitations
    class BadToDict:
        def to_dict(self) -> list[int]:
            return [1, 2]

    with pytest.raises(ContractViolationError, match=r"callable \.to_dict"):
        build_audit_report(report_id="ok_01", title="T", calibration=123)
    with pytest.raises(ContractViolationError, match="must return a mapping"):
        build_audit_report(report_id="ok_01", title="T", calibration=BadToDict())
    with pytest.raises(ContractViolationError, match="non-JSON value"):
        build_audit_report(report_id="ok_01", title="T", extra_sections={"x": {"obj": object()}})
    with pytest.raises(ContractViolationError, match="must be strings"):
        build_audit_report(report_id="ok_01", title="T", extra_sections={"x": {1: "a"}})
    with pytest.raises(ContractViolationError, match="extra_sections must be a mapping"):
        build_audit_report(report_id="ok_01", title="T", extra_sections=["nope"])  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="non-empty strings"):
        build_audit_report(report_id="ok_01", title="T", extra_sections={"": {}})
    with pytest.raises(ContractViolationError, match="reserved section name"):
        build_audit_report(report_id="ok_01", title="T", extra_sections={"calibration": {}})
    with pytest.raises(ContractViolationError, match="limitations entries"):
        build_audit_report(report_id="ok_01", title="T", limitations=[123])  # type: ignore[list-item]

    # Malformed findings
    with pytest.raises(ContractViolationError, match="Malformed 'findings'"):
        build_audit_report(
            report_id="ok_01",
            title="T",
            calibration={"findings": "not-a-list"},
        )
    with pytest.raises(ContractViolationError, match="Malformed finding"):
        build_audit_report(report_id="ok_01", title="T", extra_findings=["bad"])  # type: ignore[list-item]
    with pytest.raises(ContractViolationError, match="required keys"):
        build_audit_report(report_id="ok_01", title="T", extra_findings=[{"code": "a"}])
    with pytest.raises(ContractViolationError, match="'code' must be non-empty"):
        build_audit_report(
            report_id="ok_01",
            title="T",
            extra_findings=[{"code": "", "message": "m", "severity": "info"}],
        )
    with pytest.raises(ContractViolationError, match="'message' must be non-empty"):
        build_audit_report(
            report_id="ok_01",
            title="T",
            extra_findings=[{"code": "c", "message": " ", "severity": "info"}],
        )
    with pytest.raises(ContractViolationError, match="unsupported severity"):
        build_audit_report(
            report_id="ok_01",
            title="T",
            extra_findings=[{"code": "c", "message": "m", "severity": "fatal"}],
        )
    with pytest.raises(ContractViolationError, match="Forbidden raw DICOM PHI key"):
        build_audit_report(
            report_id="ok_01",
            title="T",
            extra_findings=[
                {"code": "c", "message": "m", "severity": "info", "PatientName": "REDACT"}
            ],
        )

    # Malformed run_manifests
    valid_m = build_run_manifest(run_id="m1", workflow="w", status="completed").to_dict()
    with pytest.raises(ContractViolationError, match="RunManifest or mapping"):
        build_audit_report(report_id="ok_01", title="T", run_manifests=["bad"])  # type: ignore[list-item]
    with pytest.raises(ContractViolationError, match="schema"):
        build_audit_report(
            report_id="ok_01", title="T", run_manifests=[{**valid_m, "schema": "other"}]
        )
    with pytest.raises(ContractViolationError, match="missing required key"):
        build_audit_report(report_id="ok_01", title="T", run_manifests=[{"run_id": "x"}])
    with pytest.raises(ContractViolationError, match="run_id must be a string"):
        build_audit_report(report_id="ok_01", title="T", run_manifests=[{**valid_m, "run_id": 5}])
    with pytest.raises(ContractViolationError, match="workflow"):
        build_audit_report(
            report_id="ok_01", title="T", run_manifests=[{**valid_m, "workflow": ""}]
        )
    with pytest.raises(ContractViolationError, match="status"):
        build_audit_report(
            report_id="ok_01", title="T", run_manifests=[{**valid_m, "status": "running"}]
        )
    with pytest.raises(ContractViolationError, match="seed"):
        build_audit_report(report_id="ok_01", title="T", run_manifests=[{**valid_m, "seed": True}])
    with pytest.raises(ContractViolationError, match="split_digest"):
        build_audit_report(
            report_id="ok_01", title="T", run_manifests=[{**valid_m, "split_digest": 123}]
        )
    with pytest.raises(ContractViolationError, match="model"):
        build_audit_report(report_id="ok_01", title="T", run_manifests=[{**valid_m, "model": "x"}])
    with pytest.raises(ContractViolationError, match="input_digests"):
        build_audit_report(
            report_id="ok_01", title="T", run_manifests=[{**valid_m, "input_digests": []}]
        )
    with pytest.raises(ContractViolationError, match="environment"):
        build_audit_report(
            report_id="ok_01", title="T", run_manifests=[{**valid_m, "environment": []}]
        )
    with pytest.raises(ContractViolationError, match="limitations"):
        build_audit_report(
            report_id="ok_01", title="T", run_manifests=[{**valid_m, "limitations": [1]}]
        )

    # Distinct environments and None findings payload are handled cleanly.
    env_m1 = {**valid_m, "environment": {"python": "3.11", "platform": {"system": "Linux"}}}
    env_m2 = {**valid_m, "run_id": "m2", "environment": {"python": "3.12"}}
    r_multi = build_audit_report(
        report_id="ok_multi",
        title="Multi Title\nLine",
        run_manifests=[env_m1, env_m2],
        calibration={"findings": None, "n_samples": 10},
        extra_findings=[
            Finding(
                code="quote_test",
                message='Has "quotes", commas | pipes, and\nnewline',
                severity="info",
            )
        ],
    )
    md = r_multi.to_markdown()
    assert "(+1 distinct env)" in md
    assert "# Multi Title Line" in md
    assert "commas \\| pipes, and newline" in md
    findings_rows = _parse_csv(r_multi.to_csv_tables()["findings.csv"])
    assert findings_rows[1][2] == 'Has "quotes", commas | pipes, and\nnewline'


def test_atomic_writers_and_overwrite_guards(tmp_path: Path) -> None:
    report = build_audit_report(report_id="write_01", title="Writer Test")
    json_path = tmp_path / "out" / "report.json"
    md_path = tmp_path / "out" / "report.md"
    csv_dir = tmp_path / "csv_out"

    write_audit_report_json(report, json_path)
    write_audit_report_markdown(report, md_path)
    written_csv = write_audit_report_csv_dir(report, csv_dir)
    assert json_path.read_text(encoding="utf-8") == report.to_json()
    assert md_path.read_text(encoding="utf-8") == report.to_markdown()
    assert set(written_csv) == {
        "run_manifests.csv",
        "findings.csv",
        "checklist.csv",
        "section_summaries.csv",
    }

    with pytest.raises(InputError, match="already exists"):
        write_audit_report_json(report, json_path)
    with pytest.raises(InputError, match="already exists"):
        write_audit_report_markdown(report, md_path)
    with pytest.raises(InputError, match="already exists"):
        write_audit_report_csv_dir(report, csv_dir)

    with pytest.raises(InputError, match="directory"):
        write_audit_report_markdown(report, csv_dir)
    with pytest.raises(InputError, match="not a directory"):
        write_audit_report_csv_dir(report, json_path)

    # Pre-check prevents partial write when one target CSV already exists.
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    (partial_dir / "section_summaries.csv").write_text("existing", encoding="utf-8")
    with pytest.raises(InputError, match="already exists"):
        write_audit_report_csv_dir(report, partial_dir)
    assert not (partial_dir / "checklist.csv").exists()

    # Overwrite=True succeeds cleanly.
    write_audit_report_json(report, json_path, overwrite=True)
    write_audit_report_markdown(report, md_path, overwrite=True)
    write_audit_report_csv_dir(report, csv_dir, overwrite=True)


def test_ca001_minimal_and_empty_manifests_do_not_falsely_verify() -> None:
    bare_manifest = {
        "schema": "pynumbra.run_manifest",
        "schema_version": "0.1.0",
        "run_id": "bare_01",
        "workflow": "eval.bare",
        "status": "completed",
        "seed": None,
        "split_digest": None,
        "model": None,
        "input_digests": {},
        "environment": {},
        "findings": [],
        "limitations": [],
    }
    r_bare = build_audit_report(
        report_id="ca001_bare",
        title="Bare Completed Manifest",
        run_manifests=[bare_manifest],
    )
    by_id_bare = {item.item_id: item for item in r_bare.checklist}
    for item_id in ("TRIPOD-AI-12", "CLAIM-15", "CLAIM-22", "FUTURE-AI-T1"):
        assert by_id_bare[item_id].status == "requires_human_review"

    empty_manifest = {
        **bare_manifest,
        "run_id": "empty_01",
        "status": "empty",
        "seed": 42,
        "split_digest": "a" * 64,
        "model": {"name": "m"},
        "input_digests": {"x": "b" * 64},
        "environment": {"python": "3.11"},
    }
    r_empty = build_audit_report(
        report_id="ca001_empty",
        title="Empty Status Manifest",
        run_manifests=[empty_manifest],
    )
    by_id_empty = {item.item_id: item for item in r_empty.checklist}
    for item_id in ("TRIPOD-AI-12", "CLAIM-15", "CLAIM-22", "FUTURE-AI-T1"):
        assert by_id_empty[item_id].status == "requires_human_review"

    # split_digest alone still does not verify CLAIM-15 without cohort_audit.
    split_only = {**bare_manifest, "run_id": "split_01", "split_digest": "c" * 64, "seed": 7}
    r_split = build_audit_report(
        report_id="ca001_split",
        title="Split Without Cohort Audit",
        run_manifests=[split_only],
    )
    by_id_split = {item.item_id: item for item in r_split.checklist}
    assert by_id_split["TRIPOD-AI-12"].status == "verified"
    assert by_id_split["CLAIM-15"].status == "requires_human_review"
    assert "cohort_audit" in by_id_split["CLAIM-15"].rationale
    assert by_id_split["CLAIM-22"].status == "requires_human_review"
    assert by_id_split["FUTURE-AI-T1"].status == "requires_human_review"

    # Missing seed with completed manifest + env + digests keeps TRIPOD-AI-12 unverified.
    no_seed = {
        **bare_manifest,
        "run_id": "noseed_01",
        "split_digest": "d" * 64,
        "environment": {"python": "3.11"},
        "input_digests": {"x": "e" * 64},
    }
    r_noseed = build_audit_report(
        report_id="ca001_noseed",
        title="No Seed",
        run_manifests=[no_seed],
    )
    by_id_noseed = {item.item_id: item for item in r_noseed.checklist}
    assert by_id_noseed["TRIPOD-AI-12"].status == "requires_human_review"
    assert "missing seed" in by_id_noseed["TRIPOD-AI-12"].rationale
    assert by_id_noseed["CLAIM-22"].status == "verified"
    assert by_id_noseed["FUTURE-AI-T1"].status == "verified"

    # Missing environment keeps CLAIM-22 unverified; missing split_digest keeps TRIPOD-AI-12.
    no_env_or_split = {
        **bare_manifest,
        "run_id": "noenv_01",
        "seed": 11,
        "model": {"name": "m"},
    }
    r_noenv = build_audit_report(
        report_id="ca001_noenv",
        title="No Env Or Split",
        run_manifests=[no_env_or_split],
    )
    by_id_noenv = {item.item_id: item for item in r_noenv.checklist}
    assert by_id_noenv["CLAIM-22"].status == "requires_human_review"
    assert "missing environment" in by_id_noenv["CLAIM-22"].rationale
    assert by_id_noenv["TRIPOD-AI-12"].status == "requires_human_review"
    assert "missing split_digest" in by_id_noenv["TRIPOD-AI-12"].rationale
    assert by_id_noenv["FUTURE-AI-T1"].status == "verified"


def test_ca002_empty_and_wrong_typed_known_sections() -> None:
    report = build_audit_report(
        report_id="ca002_empty",
        title="Empty Known Sections",
        task_type="classification",
        cohort_audit={},
        signal_audit={},
        external_validation={},
        site_classification={},
        site_survival={},
        calibration={},
        survival_calibration={},
        recalibration={},
        decision_curve={},
        survival_decision_curve={},
        perturbation_stability={},
        decision_flip_audit={},
        attribution_sanity={},
    )
    assert report.to_dict()["checklist_summary"]["verified"] == 0
    assert report.to_dict()["checklist_summary"]["failed"] == 0

    with pytest.raises(ContractViolationError, match="duplicate_case_ids"):
        build_audit_report(
            report_id="ca002_bad1",
            title="Bad",
            cohort_audit={"duplicate_case_ids": "C01"},
        )
    with pytest.raises(ContractViolationError, match="duplicate_case_ids"):
        build_audit_report(
            report_id="ca002_bad1b",
            title="Bad",
            cohort_audit={"duplicate_case_ids": [123]},
        )
    with pytest.raises(ContractViolationError, match="cross_site_patient_ids"):
        build_audit_report(
            report_id="ca002_bad2",
            title="Bad",
            cohort_audit={"cross_site_patient_ids": "P01"},
        )
    with pytest.raises(ContractViolationError, match="site_missingness"):
        build_audit_report(
            report_id="ca002_bad2b",
            title="Bad",
            cohort_audit={"site_missingness": {"SITE_A": "bad"}},
        )
    with pytest.raises(ContractViolationError, match="converged"):
        build_audit_report(
            report_id="ca002_bad3",
            title="Bad",
            calibration={"converged": "false"},
        )
    with pytest.raises(ContractViolationError, match="converged"):
        build_audit_report(
            report_id="ca002_bad4",
            title="Bad",
            recalibration={"converged": "false"},
        )
    with pytest.raises(ContractViolationError, match="passed_signed_check"):
        build_audit_report(
            report_id="ca002_bad5",
            title="Bad",
            attribution_sanity={"passed_signed_check": "false"},
        )
    with pytest.raises(ContractViolationError, match="unsigned_input_artifact_detected"):
        build_audit_report(
            report_id="ca002_bad6",
            title="Bad",
            attribution_sanity={"unsigned_input_artifact_detected": "true"},
        )


def test_ca003_to_dict_mutation_does_not_corrupt_report_or_digest() -> None:
    manifest = build_run_manifest(
        run_id="mut_01",
        workflow="eval.mut",
        status="completed",
        parameters={"nested": {"flag": True}},
        input_digests={"data": "a" * 64},
    )
    report = build_audit_report(
        report_id="ca003_mut",
        title="Immutability Check",
        run_manifests=[manifest],
        extra_sections={"custom": {"items": [1, 2, {"k": "v"}]}},
    )
    digest_before = report.content_digest()
    json_before = report.to_json()

    mutated = report.to_dict()
    mutated["run_manifests"][0]["parameters"]["nested"]["flag"] = False
    mutated["sections"]["custom"]["items"][2]["k"] = "tampered"
    mutated["sections"]["custom"]["items"].append(999)

    assert report.content_digest() == digest_before
    assert report.to_json() == json_before


def test_ca005_malformed_nested_csv_fields_rejected() -> None:
    with pytest.raises(ContractViolationError, match="site_summaries"):
        build_audit_report(
            report_id="ca005_1",
            title="Bad",
            site_classification={"site_summaries": "bad"},
        )
    with pytest.raises(ContractViolationError, match=r"site_summaries\[0\]"):
        build_audit_report(
            report_id="ca005_2",
            title="Bad",
            site_survival={"site_summaries": ["not-a-map"]},
        )
    with pytest.raises(ContractViolationError, match="bins"):
        build_audit_report(
            report_id="ca005_3",
            title="Bad",
            survival_calibration={"bins": [123]},
        )
    with pytest.raises(ContractViolationError, match="feature_reports"):
        build_audit_report(
            report_id="ca005_4",
            title="Bad",
            signal_audit={"feature_reports": "bad"},
        )
    with pytest.raises(ContractViolationError, match="bin_confidences"):
        build_audit_report(
            report_id="ca005_5",
            title="Bad",
            calibration={"bin_counts": [1, 2], "bin_confidences": "bad"},
        )
    with pytest.raises(ContractViolationError, match="net_benefit_model"):
        build_audit_report(
            report_id="ca005_6",
            title="Bad",
            decision_curve={"thresholds": [0.5], "net_benefit_model": "bad"},
        )
    with pytest.raises(ContractViolationError, match="net_interventions_avoided_per_100"):
        build_audit_report(
            report_id="ca005_7",
            title="Bad",
            survival_decision_curve={
                "thresholds": [0.5],
                "net_interventions_avoided_per_100": 123,
            },
        )
    # Direct AuditReport construction also rejects malformed CSV structures loudly.
    raw_report = AuditReport(
        report_id="ca005_direct",
        title="Direct",
        task_type="classification",
        sections={"site_classification": {"site_summaries": ["bad"]}},
    )
    with pytest.raises(ContractViolationError, match=r"site_summaries\[0\]"):
        raw_report.to_csv_tables()


def test_ca006_zero_dim_numpy_array_normalization() -> None:
    report = build_audit_report(
        report_id="ca006_0d",
        title="0-D NumPy Array",
        extra_sections={
            "scalars": {
                "float_0d": np.array(2.5),
                "nan_0d": np.array(float("nan")),
                "int_0d": np.array(9),
                "bool_0d": np.array(True),
                "str_0d": np.array("ok"),
            }
        },
    )
    scalars = report.to_dict()["sections"]["scalars"]
    assert scalars == {
        "bool_0d": True,
        "float_0d": 2.5,
        "int_0d": 9,
        "nan_0d": None,
        "str_0d": "ok",
    }
