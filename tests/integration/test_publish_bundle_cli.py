# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import pynumbra
from pynumbra import artifacts, viz
from pynumbra.analysis.uncertainty import calibration_metrics
from pynumbra.artifacts.hashing import sha256_file
from pynumbra.artifacts.privacy_gate import PrivacyGateConfig
from pynumbra.artifacts.publish import load_and_verify_deid_receipt, publish_audit_bundle
from pynumbra.artifacts.report import build_audit_report
from pynumbra.artifacts.run_manifest import build_run_manifest
from pynumbra.cli.main import main
from pynumbra.core.cohort_audit import CohortRow, audit_cohort_integrity
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.evaluation.decision import decision_curve_analysis
from pynumbra.evaluation.external import evaluate_site_classification


def _sample_report():
    rng = np.random.default_rng(11)
    n = 40
    y = np.array([0, 1] * (n // 2), dtype=np.int64)
    p = np.clip(0.2 + 0.6 * y + rng.normal(0.0, 0.12, size=n), 0.02, 0.98)
    sites = ["SITE_A"] * 20 + ["SITE_B"] * 20
    pids = [f"PAT_{i:03d}" for i in range(n)]
    cohort = audit_cohort_integrity(
        [
            CohortRow(
                case_id=f"CASE_{i:03d}",
                patient_id=pids[i],
                site_id=sites[i],
                label=int(y[i]),
                metadata={"x": float(p[i])},
            )
            for i in range(n)
        ]
    )
    site_cls = evaluate_site_classification(y, p, sites, patient_ids=pids, n_bootstrap=40, seed=5)
    cal = calibration_metrics(p, y, n_bins=5)
    dca = decision_curve_analysis(y, p)
    run_m = build_run_manifest(
        run_id="run_pub_01",
        workflow="evaluation.classification",
        status="completed",
        seed=5,
        split_digest="a" * 64,
        input_digests={"cohort_sha256": "b" * 64},
    )
    return build_audit_report(
        report_id="audit_pub_01",
        title="Synthetic Multi-Site Benchmark Audit",
        task_type="classification",
        run_manifests=[run_m],
        cohort_audit=cohort,
        site_classification=site_cls,
        calibration=cal,
        decision_curve=dca,
    )


def test_export_all_parity() -> None:
    expected_artifacts = {
        "PrivacyGateConfig",
        "PrivacyGateResult",
        "PrivacyViolation",
        "SmallCellSuppressionResult",
        "audit_export_privacy",
        "suppress_small_cells",
        "PublicationTable",
        "build_table1_cohort_summary",
        "build_table2_evaluation_summary",
        "escape_latex",
        "export_publication_table",
        "export_table_docx",
        "PublishedBundleResult",
        "load_and_verify_deid_receipt",
        "publish_audit_bundle",
    }
    expected_viz = {
        "JOURNAL_PRESETS",
        "OKABE_ITO_CYCLE",
        "OKABE_ITO_PALETTE",
        "export_publication_figure",
        "plot_calibration_publication",
        "plot_decision_curve_publication",
        "plot_kaplan_meier_publication",
        "plot_risk_coverage_publication",
        "plot_signal_audit_dotplot",
        "plot_slice_montage_publication",
    }
    assert expected_artifacts.issubset(set(artifacts.__all__))
    assert expected_artifacts.issubset(set(pynumbra.__all__))
    assert expected_viz.issubset(set(viz.__all__))
    assert expected_viz.issubset(set(pynumbra.__all__))


def test_publish_audit_bundle_end_to_end_and_fail_closed(tmp_path: Path) -> None:
    report = _sample_report()
    receipt_path = tmp_path / "deid_receipt.json"
    receipt_payload = {
        "schema": "pynumbra.deid_receipt",
        "schema_version": "0.1.0",
        "status": "completed",
        "policy_version": "v1",
        "n_cases": 40,
        "vault_digest": "c" * 64,
    }
    receipt_path.write_text(json.dumps(receipt_payload), encoding="utf-8")
    expected_receipt_sha = sha256_file(receipt_path)

    out_dir = tmp_path / "bundle"
    res = publish_audit_bundle(
        report,
        out_dir,
        table_formats=("csv", "md", "tex"),
        small_cell_k=5,
        skip_figures=True,
        deid_receipt=receipt_path,
    )
    assert res.output_dir == out_dir.resolve()
    assert res.deid_receipt_sha256 == expected_receipt_sha
    assert res.privacy_gate.passed is True
    assert (out_dir / "report.json").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "privacy_gate.json").exists()
    assert (out_dir / "run_manifest.json").exists()
    assert (out_dir / "tables" / "table1_cohort_summary.tex").exists()
    assert (out_dir / "tables" / "table2_evaluation_summary.csv").exists()
    for slug in ("tripod_ai", "claim_2024", "future_ai", "probast_ai"):
        assert (out_dir / "checklists" / f"{slug}.md").exists()
        assert (out_dir / "checklists" / f"{slug}.csv").exists()
    assert (out_dir / "checklists" / "checklist_all.json").exists()

    manifest_data = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest_data["input_digests"]["deid_receipt_sha256"] == expected_receipt_sha
    assert str(receipt_path) not in json.dumps(manifest_data)
    for rel_path, recorded_sha in manifest_data["outputs"]["bundle_files"].items():
        assert sha256_file(out_dir / rel_path) == recorded_sha

    # overwrite=False rejects existing bundle.
    with pytest.raises(InputError, match="already exists"):
        publish_audit_bundle(report, out_dir, skip_figures=True, overwrite=False)

    # overwrite=True succeeds cleanly.
    publish_audit_bundle(report, out_dir, skip_figures=True, overwrite=True)

    # Fail-closed: leaking figure artifact prevents output_dir creation.
    def _leaky_renderer(fig_dir: Path, _rep: object, _ctx: dict[str, object]) -> dict[str, Path]:
        leaky = fig_dir / "bad.svg"
        leaky.write_text("<svg><text>/Users/alice/secret.png</text></svg>", encoding="utf-8")
        return {"bad.svg": leaky}

    blocked_dir = tmp_path / "blocked_bundle"
    with pytest.raises(ContractViolationError, match="privacy gate"):
        publish_audit_bundle(
            report,
            blocked_dir,
            figure_renderer=_leaky_renderer,
            skip_figures=False,
        )
    assert not blocked_dir.exists()

    # Leaking deid_receipt fails closed.
    bad_receipt = tmp_path / "bad_receipt.json"
    bad_receipt.write_text(json.dumps({"note": "owner@example.org"}), encoding="utf-8")
    with pytest.raises(ContractViolationError, match="privacy_email_detected"):
        load_and_verify_deid_receipt(bad_receipt, privacy_config=PrivacyGateConfig(strict=True))
    with pytest.raises(InputError, match="does not exist"):
        load_and_verify_deid_receipt(tmp_path / "missing_receipt.json")
    with pytest.raises(InputError, match="directory"):
        load_and_verify_deid_receipt(tmp_path)
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe")
    with pytest.raises(InputError, match="UTF-8"):
        load_and_verify_deid_receipt(bad_utf8)
    bad_json = tmp_path / "bad_json.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(InputError, match="Invalid JSON"):
        load_and_verify_deid_receipt(bad_json)
    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(InputError, match="JSON object"):
        load_and_verify_deid_receipt(list_json)

    # In-memory mapping deid_receipt + extra_tables + custom run_id + empty checklist branch.
    mem_sha, mem_summary = load_and_verify_deid_receipt(
        {"schema": "pynumbra.deid_receipt", "status": "completed", "n_series": 4, "ignored": [1]}
    )
    assert len(mem_sha) == 64
    assert mem_summary["n_series"] == 4
    assert "ignored" not in mem_summary

    from pynumbra.artifacts.tables import PublicationTable

    extra_tbl = PublicationTable(
        table_id="tbl_extra",
        title="Extra Table",
        headers=("Metric", "Value"),
        rows=(("X", "1.0"),),
    )
    out_extra = tmp_path / "bundle_extra"
    res_extra = publish_audit_bundle(
        report,
        out_extra,
        extra_tables={"tbl_extra": extra_tbl},
        deid_receipt={"schema": "pynumbra.deid_receipt", "status": "completed", "n_cases": 40},
        skip_figures=True,
        run_id="custom_pub_run",
    )
    assert (out_extra / "tables" / "tbl_extra.tex").exists()
    assert res_extra.manifest.run_id == "custom_pub_run"

    # Invalid arguments and file-target rejections.
    file_target = tmp_path / "not_a_dir"
    file_target.write_text("x", encoding="utf-8")
    with pytest.raises(InputError, match="not a directory"):
        publish_audit_bundle(report, file_target, skip_figures=True)
    with pytest.raises(ContractViolationError, match="AuditReport"):
        publish_audit_bundle(object(), tmp_path / "nope", skip_figures=True)  # type: ignore[arg-type]
    with pytest.raises(InputError, match="non-negative"):
        publish_audit_bundle(report, tmp_path / "nope", small_cell_k=-1, skip_figures=True)

    # Empty checklist markdown branch & _safe_run_id fallback.
    from pynumbra.artifacts.publish import _checklist_markdown, _commit_staged_dir, _safe_run_id

    assert "(none)" in _checklist_markdown("EMPTY", [])
    with pytest.raises(ContractViolationError):
        _safe_run_id("!!!")
    assert _safe_run_id("demo_01") == "publish_demo_01"

    # Explicit table1 with complementary risk warning flows into privacy_gate.json.
    from pynumbra.core.findings import Finding

    t1_comp = PublicationTable(
        table_id="t1_comp",
        title="Table 1",
        headers=("Characteristic", "Overall", "SITE_A", "SITE_B"),
        rows=(("Cat", "12", "<5", "10"),),
        findings=(
            Finding(
                code="privacy_small_cell_suppressed",
                severity="info",
                message="Suppressed 1 small cell.",
            ),
            Finding(
                code="privacy_complementary_suppression_risk",
                severity="warning",
                message="Single suppressed cell in row.",
            ),
        ),
    )
    out_comp = tmp_path / "bundle_comp"
    res_comp = publish_audit_bundle(
        report,
        out_comp,
        table1=t1_comp,
        table2=extra_tbl,
        skip_figures=True,
    )
    assert res_comp.privacy_gate.suppressed_cells == 1
    assert res_comp.privacy_gate.complementary_risk_count == 1

    # _commit_staged_dir rejects file target and overwrite=False on existing directory.
    stage_tmp = tmp_path / "stage_tmp"
    stage_tmp.mkdir()
    (stage_tmp / "a.txt").write_text("ok", encoding="utf-8")
    with pytest.raises(InputError, match="not a directory"):
        _commit_staged_dir(stage_tmp, file_target, overwrite=True)
    existing_dir = tmp_path / "existing_dir"
    existing_dir.mkdir()
    with pytest.raises(InputError, match="already exists"):
        _commit_staged_dir(stage_tmp, existing_dir, overwrite=False)
    # overwrite=True replaces existing dir cleanly.
    _commit_staged_dir(stage_tmp, existing_dir, overwrite=True)
    assert (existing_dir / "a.txt").exists()


def test_cli_report_publish_bundle_end_to_end(tmp_path: Path) -> None:
    report = _sample_report()
    cal_path = tmp_path / "cal.json"
    dca_path = tmp_path / "dca.json"
    cohort_path = tmp_path / "cohort.json"
    site_cls_path = tmp_path / "site_cls.json"
    cal_path.write_text(json.dumps(report.sections["calibration"]), encoding="utf-8")
    dca_path.write_text(json.dumps(report.sections["decision_curve"]), encoding="utf-8")
    cohort_path.write_text(json.dumps(report.sections["cohort_audit"]), encoding="utf-8")
    site_cls_path.write_text(json.dumps(report.sections["site_classification"]), encoding="utf-8")

    # Backward-compatible existing flags still work.
    legacy_json = tmp_path / "legacy.json"
    rc_legacy = main(
        [
            "report",
            "--report-id",
            "cli_legacy",
            "--title",
            "Legacy CLI Report",
            "--calibration",
            str(cal_path),
            "--json",
            str(legacy_json),
        ]
    )
    assert rc_legacy == 0
    assert legacy_json.exists()

    # Publish bundle with --skip-figures.
    bundle_skip = tmp_path / "bundle_skip"
    rc_skip = main(
        [
            "report",
            "--report-id",
            "cli_skip",
            "--title",
            "CLI Core Bundle",
            "--cohort-audit",
            str(cohort_path),
            "--site-classification",
            str(site_cls_path),
            "--calibration",
            str(cal_path),
            "--decision-curve",
            str(dca_path),
            "--publish-bundle",
            str(bundle_skip),
            "--skip-figures",
            "--small-cell-k",
            "5",
        ]
    )
    assert rc_skip == 0
    assert (bundle_skip / "run_manifest.json").exists()
    assert not list((bundle_skip / "figures").glob("*"))

    # Publish bundle WITH real matplotlib figures + deid_receipt.
    pytest.importorskip("matplotlib")
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(
        json.dumps({"schema": "pynumbra.deid_receipt", "status": "completed", "n_cases": 40}),
        encoding="utf-8",
    )
    bundle_full = tmp_path / "bundle_full"
    rc_full = main(
        [
            "report",
            "--report-id",
            "cli_full",
            "--title",
            "CLI Full Bundle",
            "--cohort-audit",
            str(cohort_path),
            "--site-classification",
            str(site_cls_path),
            "--calibration",
            str(cal_path),
            "--decision-curve",
            str(dca_path),
            "--publish-bundle",
            str(bundle_full),
            "--table-formats",
            "csv,md,tex",
            "--figure-formats",
            "svg,pdf,png",
            "--journal-preset",
            "single_column",
            "--deid-receipt",
            str(receipt_path),
        ]
    )
    assert rc_full == 0
    for stem in ("calibration", "decision_curve"):
        for ext in ("svg", "pdf", "png"):
            assert (bundle_full / "figures" / f"{stem}.{ext}").exists()
    manifest = json.loads((bundle_full / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["outputs"]["deid_receipt_sha256"] == sha256_file(receipt_path)


def test_blocked_optional_imports_pure_numpy_smoke(tmp_path: Path) -> None:
    code = f"""
import importlib.abc
import sys
from pathlib import Path

BLOCKED = {{
    "matplotlib", "scipy", "pandas", "docx",
    "torch", "monai", "sklearn", "nibabel", "SimpleITK",
}}

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"Blocked optional package: {{fullname}}")
        return None

sys.meta_path.insert(0, Blocker())

import pynumbra
from pynumbra.artifacts.privacy_gate import audit_export_privacy, suppress_small_cells
from pynumbra.artifacts.publish import publish_audit_bundle
from pynumbra.artifacts.report import build_audit_report
from pynumbra.artifacts.tables import build_table1_cohort_summary, build_table2_evaluation_summary

res = suppress_small_cells([[2, 10], [8, 12]], small_cell_k=5, row_totals=[12, 20])
assert res.rows[0][0] == "<5"
assert res.complementary_risk_rows == (0,)
assert audit_export_privacy({{"patient_id": "PAT_001"}}, strict=True).passed

rep = build_audit_report(report_id="smoke_01", title="Smoke Report", task_type="classification")
t1 = build_table1_cohort_summary({{"continuous": {{"x": [1, 2, 3, 4, 5, 6]}}}}, small_cell_k=5)
t2 = build_table2_evaluation_summary(rep, small_cell_k=5)
out = publish_audit_bundle(
    rep,
    Path({str(tmp_path / "smoke_bundle")!r}),
    table1=t1,
    table2=t2,
    skip_figures=True,
)
assert out.manifest_path.exists()
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
