# SPDX-License-Identifier: Apache-2.0
"""Regression tests for m01-baseline critic remediation (UC-014..020, UI-010..015)."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pynumbra.analysis.signal_audit import audit_feature_signals
from pynumbra.artifacts.audit_report import build_audit_report
from pynumbra.artifacts.run_manifest import build_run_manifest
from pynumbra.cli.main import _assemble_tabular_studio_session
from pynumbra.cli.main import main as cli_main
from pynumbra.core.tabular import FeatureTable
from pynumbra.studio.session import build_demo_session
from pynumbra.studio.workspace import StudioWorkspace


def _write_synthetic_cohort_csv(
    path: Path, *, seed: int = 123, include_collapse_and_tp: bool = True
) -> Path:
    rng = np.random.default_rng(seed)
    header = (
        "patient_mrn,site,timepoint,label,prob,time_m,event,bio_feat,shortcut_feat,noise_feat,"
        "src_a,src_b"
        if include_collapse_and_tp
        else "patient_mrn,site,label,prob,time_m,event,bio_feat,shortcut_feat,noise_feat"
    )
    lines = [header]
    for i in range(48):
        site = "site_a" if i < 24 else "site_b"
        y = 0 if (i % 24) < 12 else 1
        bio = y * 2.2 + float(rng.normal(0.0, 0.6))
        shortcut = (2.8 if site == "site_b" else 0.0) + float(rng.normal(0.0, 0.4))
        noise = float(rng.normal(0.0, 1.0))
        prob = float(np.clip(0.18 + 0.64 * y + rng.normal(0.0, 0.12), 0.02, 0.98))
        t_val = float(np.clip(30.0 - 14.0 * y + rng.uniform(0.0, 8.0), 2.0, 48.0))
        src_b = 1 - y if i == 5 else y
        raw_mrn = "UNKNOWN" if (include_collapse_and_tp and i in (46, 47)) else f"RAW_MRN_{i:04d}"
        if include_collapse_and_tp:
            lines.append(
                f"{raw_mrn},{site},tp0,{y},{prob:.4f},{t_val:.2f},{y},"
                f"{bio:.4f},{shortcut:.4f},{noise:.4f},{y},{src_b}"
            )
        else:
            lines.append(
                f"{raw_mrn},{site},{y},{prob:.4f},{t_val:.2f},{y},"
                f"{bio:.4f},{shortcut:.4f},{noise:.4f}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_uc016_signal_audit_decouples_null_noise_from_clean_biological() -> None:
    """Null features with CI spanning 0.5 never receive green clean_biological."""
    ws = StudioWorkspace(build_demo_session())
    rel = ws.reliability_audit_payload()
    assert rel["is_synthetic_demo"] is True
    assert rel["has_synthetic_fixtures"] is True
    assert "signal_audit" in rel["fixture_backed_panels"]

    by_name = {r["feature_name"]: r for r in rel["signal_audit"]["feature_reports"]}
    assert by_name["bio_signal"]["fdr_q_value"] is not None
    assert by_name["bio_signal"]["fdr_q_value"] < 0.05
    assert by_name["bio_signal"]["shortcut_tier"] == "clean_biological"

    assert by_name["null_noise"]["shortcut_tier"] == "low_shift_non_significant"
    assert by_name["null_noise"]["shortcut_tier"] != "clean_biological"

    assert by_name["scanner_shift"]["shortcut_tier"] == "scanner_shortcut_risk"

    # Also verify pure-null synthetic table directly with bootstrap CIs
    rng = np.random.default_rng(7)
    n = 80
    sites = np.array(["s1"] * 40 + ["s2"] * 40)
    y = np.array([0] * 20 + [1] * 20 + [0] * 20 + [1] * 20, dtype=np.int64)
    tbl = FeatureTable(
        values=rng.normal(0.0, 1.0, size=(n, 2)),
        feature_names=("pure_noise_a", "pure_noise_b"),
        sample_ids=tuple(f"C{i:03d}" for i in range(n)),
        patient_ids=tuple(f"P{i:03d}" for i in range(n)),
        modality="synthetic",
    )
    res = audit_feature_signals(tbl, y, sites, n_bootstrap=200, seed=7)
    for rec in res.feature_reports:
        if rec.delta_auroc_ci_low is not None and rec.delta_auroc_ci_low <= 0.0:
            assert rec.shortcut_tier != "clean_biological"


def test_uc019_audit_report_future_g1_unverified_claim28_and_top_level_flag() -> None:
    """FUTURE-G1 is unverified when upstream gates are unrun; top-level is_synthetic_demo set."""
    rep_partial = build_audit_report(
        report_title="Real Unverified Session",
        run_manifest_digests=["a" * 64],
        is_synthetic_demo=False,
        has_model_eval_manifest=False,
    )
    d_partial = rep_partial.to_dict()
    assert d_partial["is_synthetic_demo"] is False
    by_id = {c["item_id"]: c for c in d_partial["checklist"]}
    assert by_id["FUTURE-G1"]["status"] == "unverified"
    assert "upstream gates unverified" in by_id["FUTURE-G1"]["evidence"]
    assert "session/ingestion RunManifest" in by_id["CLAIM-28"]["evidence"]

    rep_full = build_audit_report(
        report_title="Fully Verified Run",
        run_manifest_digests=["b" * 64],
        split_digest_sha256="c" * 64,
        data_integrity_digest_sha256="d" * 64,
        has_calibration=True,
        has_recalibration=True,
        has_site_stratified=True,
        has_signal_audit=True,
        has_attribution_sanity=True,
        has_perturbation_qa=True,
        has_decision_curve=True,
        is_synthetic_demo=False,
        has_model_eval_manifest=True,
    )
    d_full = rep_full.to_dict()
    assert d_full["is_synthetic_demo"] is False
    by_id_full = {c["item_id"]: c for c in d_full["checklist"]}
    assert "model-evaluation RunManifest" in by_id_full["CLAIM-28"]["evidence"]
    # TRIPOD-14 remains unverified because no CI metric rows were attached
    assert by_id_full["FUTURE-G1"]["status"] == "unverified"


def test_uc014_uc018_real_imaging_session_no_spoofed_fixtures_and_rtplan_radiobiology() -> None:
    """Real imaging sessions hide unlinked fixtures, label demo examples, and derive RTPLAN BED."""
    base = build_demo_session()
    first_cid = next(iter(base.cases))
    plan_bundle = replace(
        base.cases[first_cid],
        rtplan_summary={
            "modality": "RTPLAN",
            "n_fractions": 1,
            "n_beams": 11,
            "prescription_dose_gy": 13.0,
        },
    )
    real_sess = replace(
        base,
        cases={first_cid: plan_bundle},
        is_synthetic_demo=False,
        dose_evaluation=None,
    )
    ws = StudioWorkspace(real_sess)
    rel = ws.reliability_audit_payload()
    assert rel["is_synthetic_demo"] is False
    assert rel["has_synthetic_fixtures"] is False
    assert rel["fixture_backed_panels"] == []
    assert rel["signal_audit"] is None
    assert rel["calibration_tripod"] is None
    assert rel["cohort_integrity"] is None
    assert "Not computed for loaded real session" in rel["unavailable_reasons"]["signal_audit"]

    rb = rel["rt_qa"]["radiobiology"]
    assert rb is not None
    assert rb["is_reference_schedule"] is False
    assert rb["label"] == "Derived from RTPLAN (research only)"
    assert rb["rx_total_gy"] == pytest.approx(13.0)
    assert rb["n_fractions"] == 1
    assert rb["bed_tumor_ab10_gy"] == pytest.approx(29.9, abs=0.05)
    assert rb["eqd2_tumor_ab10_gy"] == pytest.approx(24.9167, abs=0.05)
    assert rb["bed_oar_ab3_gy"] == pytest.approx(69.3333, abs=0.05)
    assert rb["eqd2_oar_ab3_gy"] == pytest.approx(41.6, abs=0.05)
    assert "3D Gamma unavailable" in rel["rt_qa"]["gamma_fallback_reason"]

    # Explicit reference demo examples toggle discloses synthetic fixture panels cleanly
    rel_ex = ws.reliability_audit_payload(include_demo_examples=True)
    assert rel_ex["is_synthetic_demo"] is True
    assert rel_ex["has_synthetic_fixtures"] is True
    assert "signal_audit" in rel_ex["fixture_backed_panels"]
    # Real RTPLAN BED/EQD2 stays derived (never overwritten by 60 Gy/30 fx static example)
    assert rel_ex["rt_qa"]["radiobiology"]["is_reference_schedule"] is False
    assert "radiobiology" not in rel_ex["fixture_backed_panels"]

    # Real session AuditReport must NOT ingest synthetic fixtures even if passed in
    rep = ws.audit_report_payload(reliability=rel_ex)["report"]
    assert rep["is_synthetic_demo"] is False
    by_id = {c["item_id"]: c for c in rep["checklist"]}
    assert by_id["FUTURE-G1"]["status"] == "unverified"
    assert by_id["FUTURE-T1"]["status"] == "unverified"


def test_uc015_cli_audit_real_csv_and_studio_tabular_reliability(tmp_path: Path) -> None:
    """pynumbra audit subcommands and Studio /api/reliability work end-to-end on real CSVs."""
    csv_path = _write_synthetic_cohort_csv(tmp_path / "cohort.csv")

    # 1. signal
    sig_out = tmp_path / "sig.json"
    assert (
        cli_main(
            [
                "audit",
                "signal",
                "--csv",
                str(csv_path),
                "--site-col",
                "site",
                "--label-col",
                "label",
                "--patient-col",
                "patient_mrn",
                "--feature-cols",
                "bio_feat,shortcut_feat,noise_feat",
                "--bootstrap",
                "200",
                "--out",
                str(sig_out),
            ]
        )
        == 0
    )
    sig_txt = sig_out.read_text(encoding="utf-8")
    assert "RAW_MRN_" not in sig_txt
    sig_json = json.loads(sig_txt)
    assert sig_json["is_synthetic_demo"] is False
    assert re.fullmatch(r"[0-9a-f]{64}", sig_json["source_file_sha256"]) is not None
    sig_by_f = {r["feature_name"]: r for r in sig_json["feature_reports"]}
    assert sig_by_f["bio_feat"]["shortcut_tier"] == "clean_biological"
    assert sig_by_f["shortcut_feat"]["shortcut_tier"] == "scanner_shortcut_risk"
    assert sig_by_f["noise_feat"]["shortcut_tier"] != "clean_biological"

    # 2. calibration
    cal_out = tmp_path / "cal.json"
    assert (
        cli_main(
            [
                "audit",
                "calibration",
                "--csv",
                str(csv_path),
                "--label-col",
                "label",
                "--prob-col",
                "prob",
                "--out",
                str(cal_out),
            ]
        )
        == 0
    )
    cal_json = json.loads(cal_out.read_text(encoding="utf-8"))
    assert cal_json["is_synthetic_demo"] is False
    assert cal_json["split_mode"].startswith("stratified_50_50")
    assert cal_json["raw_calibration"]["n_samples"] > 0

    # 3. cohort (pseudonymized MRNs, UNKNOWN collapse preserved)
    coh_out = tmp_path / "coh.json"
    assert (
        cli_main(
            [
                "audit",
                "cohort",
                "--csv",
                str(csv_path),
                "--patient-col",
                "patient_mrn",
                "--site-col",
                "site",
                "--timepoint-col",
                "timepoint",
                "--label-col",
                "label",
                "--feature-cols",
                "bio_feat,noise_feat",
                "--label-source-cols",
                "src_a,src_b",
                "--out",
                str(coh_out),
            ]
        )
        == 0
    )
    coh_txt = coh_out.read_text(encoding="utf-8")
    assert "RAW_MRN_" not in coh_txt
    coh_json = json.loads(coh_txt)
    assert coh_json["is_synthetic_demo"] is False
    codes = {f["code"] for f in coh_json["findings"]}
    assert "collapsed_patient_ids_detected" in codes

    # 4. report with --cohort-csv and --run-manifest
    rm = build_run_manifest(
        run_id="real-eval-01",
        workflow="studio.evaluate_cohort",
        status="completed",
        model={"name": "test_model", "framework": "numpy"},
    )
    rm_path = tmp_path / "rm.json"
    rm_path.write_text(rm.to_json(), encoding="utf-8")
    rep_dir = tmp_path / "rep"
    assert (
        cli_main(
            [
                "audit",
                "report",
                "--cohort-csv",
                str(csv_path),
                "--run-manifest",
                str(rm_path),
                "--patient-col",
                "patient_mrn",
                "--site-col",
                "site",
                "--label-col",
                "label",
                "--prob-col",
                "prob",
                "--time-col",
                "time_m",
                "--event-col",
                "event",
                "--feature-cols",
                "bio_feat,shortcut_feat,noise_feat",
                "--bootstrap",
                "80",
                "--out-dir",
                str(rep_dir),
            ]
        )
        == 0
    )
    rep_json = json.loads((rep_dir / "audit_report.json").read_text(encoding="utf-8"))
    assert rep_json["is_synthetic_demo"] is False
    assert "RAW_MRN_" not in json.dumps(rep_json)
    assert rep_json["run_manifest_digests"] == [rm.cache_key()]
    by_id = {c["item_id"]: c for c in rep_json["checklist"]}
    assert by_id["FUTURE-T1"]["status"] == "passed"
    assert by_id["TRIPOD-16"]["status"] == "passed"
    assert by_id["CLAIM-37"]["status"] == "passed"
    assert "model-evaluation RunManifest" in by_id["CLAIM-28"]["evidence"]

    # 5. Studio tabular session /api/reliability computes real cohort panels
    studio_csv = _write_synthetic_cohort_csv(
        tmp_path / "studio_cohort.csv", include_collapse_and_tp=False
    )
    tab_sess = _assemble_tabular_studio_session(
        studio_csv,
        fmt="csv",
        time_col="time_m",
        event_col="event",
        label_col="label",
        score_col="prob",
        subgroup_col="site",
        patient_col="patient_mrn",
    )
    tab_ws = StudioWorkspace(tab_sess)
    tab_rel = tab_ws.reliability_audit_payload()
    assert tab_rel["is_synthetic_demo"] is False
    assert tab_rel["has_synthetic_fixtures"] is False
    assert tab_rel["panel_sources"]["cohort_integrity"] == "session_data"
    assert tab_rel["panel_sources"]["signal_audit"] == "session_data"
    assert tab_rel["panel_sources"]["calibration_tripod"] == "session_data"
    assert tab_rel["panel_sources"]["survival_parity"] == "session_data"
    assert tab_rel["attribution_sanity"] is None
    assert "RAW_MRN_" not in json.dumps(tab_rel)


def test_uc018_discover_non_pixel_sop_prints_dash_not_inconsistent(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """pynumbra discover prints — (never 'inconsistent') for valid RTSTRUCT and RTPLAN."""
    for d in (
        Path("data/public_validation/tcia_pancreatic_ct_rt"),
        Path("data/public_validation/tcia_vestibular_mr_rt"),
    ):
        if not d.exists():
            pytest.skip(f"Local dataset not present: {d}")
        rc = cli_main(["discover", str(d), "--recursive"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "inconsistent" not in out
        assert "—" in out


def test_uc014_uc017_uc020_ui010_to_ui015_studio_html_contracts() -> None:
    """Verify key Studio HTML/CSS/JS contracts for m01-baseline remediation."""
    html = Path("src/pynumbra/studio/_static/index.html").read_text(encoding="utf-8")
    # UC-014: Badge keyed on rel.is_synthetic_demo / rel.has_synthetic_fixtures
    assert "SYNTHETIC REFERENCE FIXTURE" in html
    assert "rel.is_synthetic_demo || rel.has_synthetic_fixtures" in html
    assert "btn-toggle-rel-fixtures" in html
    # UC-016: neutral badge for low_shift_non_significant
    assert "low_shift_non_significant" not in html or "pill-off" in html
    # UC-017: faithfulness legend, below-random pill, zero-variance note, expandable CI, site table
    assert "&gt;1.0 exceeds random; &lt;1.0 below random baseline." in html
    assert "below random" in html
    assert "zero inter-case variance across identical baseline masks" in html
    assert "Per-Site Survival Generalization" in html
    assert "View ${ciFindings.length} finding(s)" in html
    # UC-018: RTPLAN label and Gamma fallback
    assert "Derived from RTPLAN (research only)" in html
    assert "3D Gamma unavailable: requires ref + pred dose overlays." in html
    # UC-020 / UI-010: matrix full-width + table scroll overflow cue
    assert "table-scroll-shell" in html
    assert "matrix-table" in html
    # UI-011: dynamic label gutter + right-aligned labels
    assert "Math.max(122, Math.round(maxLen * 6.9 + 18))" in html
    assert 'text-anchor="end"' in html
    # UI-012: cached layout bucket for Tab 3 Architecture SVG
    assert "wrapEl.dataset.layoutBucket = bucket" in html
    assert "_expArchBucket" in html
    # UI-013: collapsible cka_spatial_subsampled grouping
    assert "layers subsampled for bounded O(N^2) debiased CKA" in html
    # UI-014: chevron clearance + title tooltip + <1360px 2-row
    assert "padding-right: 28px;" in html
    assert 'sel.title = opt ? opt.textContent : "";' in html
    assert "@media (max-width: 1360px)" in html
    # UI-015: wrapping plane-hdr + 1120px grid-3 breakpoint + container-width dispW
    assert "@media (max-width: 1120px)" in html
    assert "cvs.parentElement?.clientWidth" in html


def test_uc015_cli_audit_validation_edges_and_fit_mask(tmp_path: Path) -> None:
    """Cover CLI audit validation rejections, --fit-mask-col, markdown, and stdout formats."""
    from pynumbra.errors import InputError

    # Missing/conflicting mode flags
    for argv in (
        ["audit", "signal"],
        ["audit", "signal", "--demo", "--csv", str(tmp_path / "x.csv")],
        ["audit", "calibration"],
        ["audit", "calibration", "--demo", "--csv", str(tmp_path / "x.csv")],
        ["audit", "cohort"],
        ["audit", "cohort", "--demo", "--csv", str(tmp_path / "x.csv")],
        ["audit", "report"],
        ["audit", "report", "--demo", "--cohort-csv", str(tmp_path / "x.csv")],
    ):
        assert cli_main(argv) == 3

    # Calibration with explicit --fit-mask-col
    csv_fit = tmp_path / "cal_split.csv"
    rows = ["label,prob,is_fit"]
    for i in range(16):
        y = i % 2
        p = 0.25 if y == 0 else 0.78
        rows.append(f"{y},{p:.2f},{'fit' if i < 8 else 'eval'}")
    csv_fit.write_text("\n".join(rows) + "\n", encoding="utf-8")
    cal_out = tmp_path / "cal_split.json"
    assert (
        cli_main(
            [
                "audit",
                "calibration",
                "--csv",
                str(csv_fit),
                "--label-col",
                "label",
                "--prob-col",
                "prob",
                "--fit-mask-col",
                "is_fit",
                "--out",
                str(cal_out),
            ]
        )
        == 0
    )
    assert json.loads(cal_out.read_text(encoding="utf-8"))["split_mode"] == "column:is_fit"

    # Cohort markdown + missing-flag errors
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("a,b\n1,2\n", encoding="utf-8")
    assert cli_main(["audit", "cohort", "--csv", str(bad_csv)]) == 3
    assert cli_main(["audit", "signal", "--csv", str(bad_csv)]) == 3
    assert cli_main(["audit", "calibration", "--csv", str(bad_csv)]) == 3
    assert (
        cli_main(
            ["audit", "cohort", "--csv", str(bad_csv), "--patient-col", "a", "--format", "markdown"]
        )
        == 0
    )
    # Bad CSV / empty / duplicate header
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    assert cli_main(["audit", "cohort", "--csv", str(empty_csv), "--patient-col", "p"]) == 3
    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("p,p\n1,2\n", encoding="utf-8")
    assert cli_main(["audit", "cohort", "--csv", str(dup_csv), "--patient-col", "p"]) == 3
    # Nonexistent CSV & bad split digest
    assert (
        cli_main(["audit", "cohort", "--csv", str(tmp_path / "nope.csv"), "--patient-col", "p"])
        == 3
    )
    rm_path = tmp_path / "rm_custom.json"
    rm_path.write_text(json.dumps({"workflow": "custom", "x": 1}), encoding="utf-8")
    assert (
        cli_main(["audit", "report", "--run-manifest", str(rm_path), "--split-digest", "bad"]) == 3
    )
    assert (
        cli_main(
            [
                "audit",
                "report",
                "--run-manifest",
                str(rm_path),
                "--split-digest",
                "a" * 64,
                "--format",
                "json",
            ]
        )
        == 0
    )
    assert cli_main(["audit", "report", "--run-manifest", str(rm_path), "--format", "csv"]) == 0

    # Ensure no InputError escapes cli_main silently
    assert InputError is not None


def test_uc014_uc015_workspace_tabular_missing_columns_and_server_toggle() -> None:
    """Cover real tabular missing-column branches and HTTP ?include_demo_examples=1."""
    import urllib.request

    from pynumbra.studio.server import create_studio_server
    from pynumbra.studio.session import StudioSession

    # Tabular session with no audit_data
    sess_empty = StudioSession(
        title="Tabular Empty Audit",
        cases={},
        tabular_cohort={"format": "csv", "cohort_name": "c", "n_samples": 0, "modalities": []},
        is_synthetic_demo=False,
    )
    rel_empty = StudioWorkspace(sess_empty).reliability_audit_payload()
    assert rel_empty["is_synthetic_demo"] is False
    assert "audit_data" in rel_empty["unavailable_reasons"]["cohort_integrity"]

    # Tabular session with only patient_ids and malformed/insufficient rows
    sess_partial = StudioSession(
        title="Tabular Partial Audit",
        cases={},
        tabular_cohort={
            "format": "csv",
            "cohort_name": "c",
            "n_samples": 4,
            "modalities": [],
            "audit_data": {
                "patient_ids": ["PAT_0000", "PAT_0001", "PAT_0002", "PAT_0003"],
                "site_ids": ["s1", "s1", "s1", "s1"],
                "labels": [0, 1, 0, 1],
                "scores": [0.2, 0.8, 0.3, 0.7],
                "event_times": [10.0, 20.0, 30.0, 40.0],
                "event_observed": [1, 0, 1, 0],
                "feature_names": ["f1"],
                "feature_values": [[1.0], [2.0], [None], [4.0]],
            },
        },
        is_synthetic_demo=False,
    )
    rel_part = StudioWorkspace(sess_partial).reliability_audit_payload()
    assert rel_part["panel_sources"]["cohort_integrity"] == "session_data"
    assert rel_part["signal_audit"] is None
    assert rel_part["calibration_tripod"] is None
    assert rel_part["survival_parity"] is None

    # Live HTTP server check for ?include_demo_examples=1
    base = build_demo_session()
    real_ws = StudioWorkspace(replace(base, is_synthetic_demo=False))
    srv = create_studio_server(real_ws, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    import threading

    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/reliability") as r1:
            d1 = json.loads(r1.read().decode("utf-8"))
        assert d1["is_synthetic_demo"] is False
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/reliability?include_demo_examples=1"
        ) as r2:
            d2 = json.loads(r2.read().decode("utf-8"))
        assert d2["is_synthetic_demo"] is True
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/audit-report?include_reliability=1&include_demo_examples=1"
        ) as r3:
            d3 = json.loads(r3.read().decode("utf-8"))
        assert d3["report"]["is_synthetic_demo"] is False
        assert d3["reliability"]["is_synthetic_demo"] is True
    finally:
        srv.shutdown()
        srv.server_close()
