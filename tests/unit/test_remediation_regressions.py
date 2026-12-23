# SPDX-License-Identifier: Apache-2.0
"""Regression tests for baseline critic remediation (UC-001..014, UI-001..011)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from pynumbra.analysis import (
    audit_feature_signals,
    compare_clinical_late_fusion,
    compare_faithfulness_baselines,
    compute_benjamini_hochberg_fdr,
    evaluate_insertion_faithfulness,
    paired_bootstrap_delta_auroc,
)
from pynumbra.analysis.interventions import _edt_3d_numpy
from pynumbra.artifacts import (
    AuditMetricRow,
    build_audit_report,
    build_run_manifest,
    write_audit_report,
)
from pynumbra.cli.main import main as cli_main
from pynumbra.core import (
    CaseRecord,
    CaseRef,
    ClinicalDocument,
    EvidenceSpan,
    ExtractedClaim,
    ExtractionRecord,
    FeatureTable,
    nested_splits,
)
from pynumbra.evaluation import (
    audit_cohort_integrity,
    compute_integrated_brier_score,
    evaluate_site_survival,
    evaluate_structured_extraction,
    evaluate_survival_calibration,
    evaluate_survival_decision_curve,
    fit_survival_recalibrator,
)
from pynumbra.studio import StudioWorkspace, build_demo_session
from pynumbra.studio.workspace import build_brain_multimodal_session


def _wcag_contrast(fg_hex: str, bg_hex: str) -> float:
    def _lum(hx: str) -> float:
        h = hx.lstrip("#")
        rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    la, lb = _lum(fg_hex), _lum(bg_hex)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def test_cohort_integrity_auditor_detects_all_anomalies_without_phi() -> None:
    rep = audit_cohort_integrity(
        patient_ids=["SECRET_P01", "SECRET_P02", "SECRET_P03", "SECRET_P01", "UNKNOWN", "UNKNOWN"],
        site_ids=["site_a", "site_a", "site_b", "site_b", "site_b", "site_b"],
        record_ids=["REC_1", "REC_2", "REC_3", "REC_1", "REC_5", "REC_6"],
        timepoints=["tp0", "tp0", "tp0", "tp0", "tp0", "tp0"],
        features={
            "age_yr": [60.0, 61.0, 75.0, 76.0, 74.0, 77.0],
            "marker_x": [1.0, 1.2, None, None, None, 2.0],
        },
        labels=[0, 0, 1, 1, 1, 1],
        label_sources={
            "registry": [0, 0, 1, 1, 1, 0],
            "pathology": [0, 0, 1, 1, 1, 1],
        },
    )
    codes = {f.code for f in rep.findings}
    assert "duplicate_record_ids" in codes
    assert "duplicate_patient_timepoints" in codes
    assert "collapsed_patient_ids_detected" in codes
    assert "cross_site_patient_overlap" in codes
    assert "site_missingness_spike" in codes
    assert "cross_source_label_discordance" in codes
    assert "site_prevalence_shift" in codes
    assert "site_covariate_shift" in codes

    dumped_json = rep.to_json()
    dumped_md = rep.to_markdown()
    assert "SECRET_P01" not in dumped_json
    assert "SECRET_P01" not in dumped_md
    assert "REC_1" not in dumped_json
    json.loads(dumped_json)

    # Determinism check
    rep2 = audit_cohort_integrity(
        patient_ids=["SECRET_P01", "SECRET_P02", "SECRET_P03", "SECRET_P01", "UNKNOWN", "UNKNOWN"],
        site_ids=["site_a", "site_a", "site_b", "site_b", "site_b", "site_b"],
        record_ids=["REC_1", "REC_2", "REC_3", "REC_1", "REC_5", "REC_6"],
        timepoints=["tp0", "tp0", "tp0", "tp0", "tp0", "tp0"],
        features={
            "age_yr": [60.0, 61.0, 75.0, 76.0, 74.0, 77.0],
            "marker_x": [1.0, 1.2, None, None, None, 2.0],
        },
        labels=[0, 0, 1, 1, 1, 1],
        label_sources={
            "registry": [0, 0, 1, 1, 1, 0],
            "pathology": [0, 0, 1, 1, 1, 1],
        },
    )
    assert rep.input_digest_sha256 == rep2.input_digest_sha256


def test_survival_recalibration_ibs_site_survival_and_dca() -> None:
    rng = np.random.default_rng(123)
    n = 120
    risk_true = rng.normal(0.0, 1.0, size=n)
    # Event times inversely related to risk_true
    times = np.clip(np.exp(2.8 - 0.7 * risk_true + rng.normal(0.0, 0.35, size=n)), 1.0, 60.0)
    events = (rng.uniform(0.0, 1.0, size=n) < 0.75).astype(np.int64)
    # Intentionally miscalibrated raw survival probabilities (too optimistic)
    s24_raw = np.clip(1.0 / (1.0 + np.exp(risk_true - 1.2)), 0.05, 0.98)
    s12_raw = np.clip(s24_raw + 0.12, 0.05, 0.99)

    fit_idx = slice(0, 60)
    ev_idx = slice(60, 120)
    recal = fit_survival_recalibrator(
        times[fit_idx], events[fit_idx], s24_raw[fit_idx], 24.0, method="slope_intercept"
    )
    s24_cal = recal.transform(s24_raw[ev_idx])
    cal_raw = evaluate_survival_calibration(times[ev_idx], events[ev_idx], s24_raw[ev_idx], 24.0)
    cal_post = evaluate_survival_calibration(times[ev_idx], events[ev_idx], s24_cal, 24.0)
    assert cal_raw.ipcw_brier is not None
    assert cal_post.ipcw_brier is not None
    assert cal_post.ipcw_brier < cal_raw.ipcw_brier

    ibs_res = compute_integrated_brier_score(
        times[ev_idx], events[ev_idx], {12.0: s12_raw[ev_idx], 24.0: s24_raw[ev_idx]}
    )
    assert ibs_res.ibs is not None
    assert 0.0 <= ibs_res.ibs <= 0.5

    sites = ["site_a"] * 30 + ["site_b"] * 30
    site_rep = evaluate_site_survival(
        times[ev_idx],
        events[ev_idx],
        1.0 - s24_raw[ev_idx],
        sites,
        survival_probs_by_horizon={12.0: s12_raw[ev_idx], 24.0: s24_raw[ev_idx]},
        n_bootstrap=40,
        seed=7,
    )
    assert site_rep.n_sites == 2
    assert all(s.c_index is not None and s.c_index > 0.65 for s in site_rep.by_site)
    json.dumps(site_rep.to_dict(), allow_nan=False)

    sdca = evaluate_survival_decision_curve(times[ev_idx], events[ev_idx], 1.0 - s24_cal, 24.0)
    assert sdca.thresholds.shape == sdca.net_benefit_model.shape
    assert np.all(sdca.net_benefit_none == 0.0)


def test_signal_audit_fdr_insertion_faithfulness_and_nested_splits() -> None:
    rng = np.random.default_rng(19)
    n = 100
    sites = np.array(["site_a"] * 50 + ["site_b"] * 50)
    y = np.array([0] * 25 + [1] * 25 + [0] * 25 + [1] * 25, dtype=np.int64)
    strong = y * 2.0 + rng.normal(0.0, 0.7, size=n)
    noise = rng.normal(0.0, 1.0, size=n)
    tbl = FeatureTable(
        values=np.column_stack([strong, noise]),
        feature_names=("strong_sig", "null_noise"),
        sample_ids=tuple(f"S_{i:03d}" for i in range(n)),
        patient_ids=tuple(f"P_{i:03d}" for i in range(n)),
        modality="synth",
    )
    sig = audit_feature_signals(tbl, y, sites, n_bootstrap=60, seed=19)
    by_name = {r.feature_name: r for r in sig.feature_reports}
    assert by_name["strong_sig"].fdr_q_value is not None
    assert by_name["strong_sig"].fdr_q_value < 0.1
    assert by_name["strong_sig"].delta_auroc_ci_low is not None
    assert by_name["strong_sig"].delta_auroc_ci_low > 0.2

    qs = compute_benjamini_hochberg_fdr([0.001, 0.04, 0.5])
    assert qs[0] <= qs[1] <= qs[2] <= 1.0

    paired = paired_bootstrap_delta_auroc(y, noise, strong, n_bootstrap=60, seed=19)
    assert paired.delta_auroc > 0.25
    assert paired.ci_low > 0.1

    # Insertion + multi-baseline faithfulness
    x = rng.normal(0.0, 1.0, size=(6, 6, 6)).astype(np.float32)
    w = np.zeros_like(x)
    w[2:5, 2:5, 2:5] = 2.0
    attr = (w * x).astype(np.float64)
    ins = evaluate_insertion_faithfulness(
        lambda a: float(np.sum(a * w)), x, attr, fractions=(0.1, 0.25), n_random_trials=4, seed=0
    )
    assert ins.points[0].faithfulness_ratio > 1.0
    cmp_b = compare_faithfulness_baselines(
        lambda a: float(np.sum(a * w)),
        x,
        attr,
        baselines=("zero", "mean", "noise", "blur"),
        fractions=(0.1, 0.25),
        n_random_trials=3,
        seed=0,
    )
    assert [s.baseline_name for s in cmp_b.summaries] == ["zero", "mean", "noise", "blur"]

    # Nested CV zero leakage + late fusion
    records = [
        CaseRecord(
            case_id=f"C_{i:03d}",
            patient_id=f"P_{i // 2:03d}",
            site_id="site_a" if i < 50 else "site_b",
            label=int(y[i]),
        )
        for i in range(n)
    ]
    nplan = nested_splits(
        records,
        outer_strategy="leave_site_out",
        inner_strategy="group_kfold",
        inner_folds=3,
        seed=5,
    )
    for nf in nplan.folds:
        outer_p = nf.outer_fold.test_patient_ids()
        for inf in nf.inner_plan.folds:
            assert not (outer_p & inf.train_patient_ids())
            assert not (outer_p & inf.test_patient_ids())

    clin_t = FeatureTable(
        values=strong[:, None],
        feature_names=("clin",),
        sample_ids=tbl.sample_ids,
        patient_ids=tbl.patient_ids,
        modality="clinical",
    )
    aux_t = FeatureTable(
        values=np.column_stack([y * 1.2 + rng.normal(0.0, 0.7, size=n), noise]),
        feature_names=("aux_1", "aux_2"),
        sample_ids=tbl.sample_ids,
        patient_ids=tbl.patient_ids,
        modality="aux",
    )
    lf = compare_clinical_late_fusion(
        clin_t, aux_t, y, records, outer_strategy="leave_site_out", inner_folds=3, n_bootstrap=40
    )
    assert 0.5 <= lf.late_fusion_auroc <= 1.0


def test_randomize_pytorch_model_is_non_mutating() -> None:
    torch = pytest.importorskip("torch")
    from pynumbra.models.pytorch import randomize_pytorch_model

    net = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU(), torch.nn.Linear(3, 1))
    orig_w = net[0].weight.detach().clone()
    rand_net = randomize_pytorch_model(net, seed=42)
    assert torch.equal(net[0].weight, orig_w), "Source module must never be mutated."
    assert not torch.equal(rand_net[0].weight, orig_w), "Copy weights must be randomized."


def test_audit_report_exports_and_cli_audit_subcommands(tmp_path: Path) -> None:
    rm = build_run_manifest(
        run_id="test-audit-0001",
        workflow="test_audit",
        status="completed",
        model={"name": "m1", "framework": "numpy"},
    )
    rep = build_audit_report(
        report_title="Unit Test Audit",
        run_manifest_digests=[rm.run_id],
        split_digest_sha256="a" * 64,
        data_integrity_digest_sha256="b" * 64,
        metrics=[
            AuditMetricRow(
                scope="site_a",
                metric_name="auroc",
                value=0.85,
                ci_low=0.75,
                ci_high=0.93,
                n_samples=50,
            )
        ],
        has_calibration=True,
        has_recalibration=True,
        has_site_stratified=True,
        has_signal_audit=True,
        has_attribution_sanity=True,
        has_perturbation_qa=True,
        has_decision_curve=True,
        is_synthetic_demo=True,
    )
    out = write_audit_report(rep, tmp_path)
    assert set(out.keys()) == {"json", "markdown", "csv"}
    assert "TRIPOD+AI (2024)" in out["markdown"].read_text(encoding="utf-8")
    assert "CLAIM (2024)" in out["csv"].read_text(encoding="utf-8")
    assert "FUTURE-AI (2025)" in out["json"].read_text(encoding="utf-8")

    # CLI integration checks
    assert (
        cli_main(
            ["audit", "signal", "--demo", "--bootstrap", "20", "--out", str(tmp_path / "sig.json")]
        )
        == 0
    )
    assert cli_main(["audit", "calibration", "--demo", "--out", str(tmp_path / "cal.json")]) == 0
    assert (
        cli_main(
            ["audit", "cohort", "--demo", "--format", "json", "--out", str(tmp_path / "coh.json")]
        )
        == 0
    )
    assert (
        cli_main(
            ["audit", "cohort", "--demo", "--format", "markdown", "--out", str(tmp_path / "coh.md")]
        )
        == 0
    )
    assert cli_main(["audit", "report", "--demo", "--out-dir", str(tmp_path / "rep")]) == 0
    assert (tmp_path / "rep" / "audit_report.md").is_file()
    for jf in (tmp_path / "sig.json", tmp_path / "cal.json", tmp_path / "coh.json"):
        payload = json.loads(jf.read_text(encoding="utf-8"))
        assert payload["is_synthetic_demo"] is True
    rep_json = json.loads((tmp_path / "rep" / "audit_report.json").read_text(encoding="utf-8"))
    assert rep_json["metadata"]["is_synthetic_demo"] is True
    assert rep_json["run_manifest_digests"]
    assert all(re.fullmatch(r"[0-9a-f]{64}", d) for d in rep_json["run_manifest_digests"])


def test_extraction_splits_offset_mismatch_from_ungrounded_and_expected_null() -> None:
    doc = ClinicalDocument(doc_id="D1", text="Margin status: negative for tumor.")
    rec = ExtractionRecord(
        case=CaseRef(case_id="C1"),
        model_name="m",
        claims=(
            ExtractedClaim(
                field_name="margin",
                value="negative",
                evidence=(EvidenceSpan(doc_id="D1", start=10, end=20, quoted_text="negative"),),
            ),
            ExtractedClaim(
                field_name="grade",
                value="G2",
                evidence=(EvidenceSpan(doc_id="NO_DOC", start=0, end=2),),
            ),
            ExtractedClaim(field_name="extra", value=None, abstained=True),
        ),
    )
    res = evaluate_structured_extraction(
        [rec],
        {"C1": {"margin": "negative", "grade": "G2", "extra": None}},
        {"D1": doc},
    )
    d = res.to_dict()
    assert d["n_spans_offset_mismatch"] == 1
    assert d["n_spans_ungrounded"] == 1
    assert d["n_spans_hallucinated"] == 2
    by_f = {r["field_name"]: r for r in d["claim_audits"]}
    assert by_f["extra"]["expected_is_null"] is True
    assert by_f["margin"]["expected_is_null"] is False


def test_edt_3d_numpy_parity_against_scipy() -> None:
    ndimage = pytest.importorskip("scipy.ndimage")
    zz, yy, xx = np.ogrid[:64, :64, :64]
    mask = ((zz - 32) ** 2 + (yy - 32) ** 2 + (xx - 32) ** 2) <= 12**2
    spacing = (3.0, 1.1, 0.9)
    d_np_in = _edt_3d_numpy(mask, spacing)
    d_sp_in = ndimage.distance_transform_edt(mask, sampling=spacing)
    assert float(np.max(np.abs(d_np_in - d_sp_in))) < 1e-10
    d_np_out = _edt_3d_numpy(~mask, spacing)
    d_sp_out = ndimage.distance_transform_edt(~mask, sampling=spacing)
    assert float(np.max(np.abs(d_np_out - d_sp_out))) < 1e-10


def test_studio_backend_scope_notes_nifti_and_non_zero_oar_dvh() -> None:
    rt_ws = StudioWorkspace(build_demo_session())
    assert isinstance(rt_ws.status_dict()["has_nifti"], bool)
    rt_an = rt_ws.session.analytics_payload()
    assert "classification" in rt_an["cohort_scope_notes"]
    assert rt_an["cohort_scope_notes"]["classification"] is not None
    assert rt_an["cohort_scope_notes"]["survival"] is not None
    assert rt_an["dvh_curves"]["OAR_SpinalCord"]["max_gy"] > 0.5

    br_ws = StudioWorkspace(build_brain_multimodal_session())
    br_an = br_ws.session.analytics_payload()
    assert br_an["classification"]["n_samples"] == len(br_ws.session.cases)
    assert br_an["survival"]["n_samples"] == len(br_ws.session.cases)
    assert br_an["cohort_scope_notes"]["classification"] is None

    rel = rt_ws.reliability_audit_payload()
    assert rel["rt_qa"]["tg263"] is not None
    assert rel["rt_qa"]["radiobiology"]["bed_tumor_ab10_gy"] == pytest.approx(72.0)
    rep = rt_ws.audit_report_payload()
    assert len(rep["report"]["checklist"]) >= 10


def test_studio_html_wcag_chart_contrast_and_accessibility_contracts() -> None:
    html = Path("src/pynumbra/studio/_static/index.html").read_text(encoding="utf-8")

    # UC-001: dynamic failure_threshold, never hardcoded 0.20 legend/split
    assert "const isFail = failThr !== null && pt.error_score > failThr;" in html
    assert "err &le; ${failThr.toFixed(3)}" in html
    assert "err &gt; ${failThr.toFixed(3)}" in html
    assert "err ≤ 0.20" not in html
    assert "error_score > 0.2" not in html

    # UC-002: correct binary calibration semantics
    assert 'xLabel: "Mean Predicted Probability"' in html
    assert 'yLabel: "Observed Event Rate (fraction)"' in html
    assert "Observed Accuracy (fraction)" not in html

    # UC-010: split NLP span metrics & Expected column
    assert "Offset Mismatches" in html
    assert "Ungrounded Citations" in html
    assert "null/abstain" in html

    # UI-001: WCAG 3:1 contrast for ALL --chart-* tokens in both Dark and Light themes
    dark_block = html.split('html[data-theme="light"]')[0]
    light_block = html.split('html[data-theme="light"]')[1].split("}")[0]
    dark_vars = dict(re.findall(r"(--chart-[a-z0-9]+):\s*(#[0-9a-fA-F]{6})", dark_block))
    light_vars = dict(re.findall(r"(--chart-[a-z0-9]+):\s*(#[0-9a-fA-F]{6})", light_block))
    assert len(dark_vars) >= 12
    assert len(light_vars) >= 12
    for key, hex_col in dark_vars.items():
        if key == "--chart-halo":
            continue
        assert _wcag_contrast(hex_col, "#192647") >= 3.0, f"Dark {key}={hex_col} fails 3:1"
    for key, hex_col in light_vars.items():
        if key == "--chart-halo":
            continue
        assert _wcag_contrast(hex_col, "#ffffff") >= 3.0, f"Light {key}={hex_col} fails 3:1"

    # CA-009: forbid hardcoded chart hex literals in renderExplorerArchSvg and renderAnalytics
    arch_fn = html.split("function renderExplorerArchSvg(")[1].split("function ")[0]
    an_fn = html.split("function renderAnalytics(")[1].split("function renderDiscoveryAndNlp(")[0]
    for fn_name, fn_body in (("renderExplorerArchSvg", arch_fn), ("renderAnalytics", an_fn)):
        for bad_hex in ("#f59e0b", "#f43f5e", "#64748b", "#00d2ff", "#0072B2"):
            assert bad_hex.lower() not in fn_body.lower(), (
                f"Hardcoded {bad_hex} found inside {fn_name}"
            )

    # CA-010: cohort_scope_notes wired to ALL 7 decoupled Tab 5 stat elements
    for stat_id in (
        "roc-stats",
        "pr-stats",
        "cal-stats",
        "rc-stats",
        "km-stats",
        "cr-stats",
        "dca-stats",
    ):
        idx = an_fn.rindex(f'getElementById("{stat_id}")')
        snippet = an_fn[idx : idx + 360]
        assert "cohort_scope_notes" in snippet or "ScopeNote" in snippet, (
            f"Missing cohort_scope_notes disclosure in #{stat_id}"
        )

    # UI-004, UI-006, UI-007, UI-008, UI-009 static contracts
    assert "No inspectable layers (activations:NO)" in html
    assert "#exp-layer-select { min-width: 190px;" in html
    assert "cmp-kpi-grid" in html
    assert "max-height: 560px;" in html
    assert "font-variant-numeric: tabular-nums;" in html
    assert ".metric-tags > div { white-space: nowrap; }" in html
    assert "mpr-toolbar-row" in html
    assert "ArrowRight" in html
    assert "ArrowLeft" in html
    assert len(re.findall(r"<th\b(?![^>]*\bscope=)[^>]*>", html)) == 0
    assert 'role="status" aria-live="polite"' in html
    assert 'id="voxel-readout"' in html
    assert 'role="img" aria-label="Executed model architecture graph' in html


def test_studio_http_reliability_and_audit_report_endpoints() -> None:
    import threading
    import urllib.request

    from pynumbra.studio import create_studio_server

    ws = StudioWorkspace(build_demo_session())
    srv = create_studio_server(ws, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/reliability") as resp:
            assert resp.status == 200
            rel = json.loads(resp.read().decode("utf-8"))
            assert "signal_audit" in rel
            assert "calibration_tripod" in rel
            assert "survival_parity" in rel
        with urllib.request.urlopen(f"{base}/api/audit-report?download=1") as resp:
            assert resp.status == 200
            assert "audit_report.json" in resp.headers.get("Content-Disposition", "")
            rep = json.loads(resp.read().decode("utf-8"))
            assert "report" in rep
        with urllib.request.urlopen(f"{base}/api/audit-report?format=markdown&download=1") as resp:
            assert resp.status == 200
            assert "audit_report.md" in resp.headers.get("Content-Disposition", "")
            assert "TRIPOD+AI" in resp.read().decode("utf-8")
        with urllib.request.urlopen(f"{base}/api/audit-report?format=csv&download=1") as resp:
            assert resp.status == 200
            assert "audit_report.csv" in resp.headers.get("Content-Disposition", "")
            assert "FUTURE-AI" in resp.read().decode("utf-8")
    finally:
        srv.shutdown()
        srv.server_close()


def test_edt_3d_numpy_edge_cases_and_cli_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    empty = np.zeros((6, 6, 6), dtype=np.bool_)
    assert np.all(_edt_3d_numpy(empty, (1.0, 1.0, 1.0)) == 0.0)
    full = np.ones((6, 6, 6), dtype=np.bool_)
    assert np.all(np.isinf(_edt_3d_numpy(full, (1.0, 1.0, 1.0))))
    # Trigger >256 1D Felzenszwalb-Huttenlocher fallback branch
    from pynumbra.analysis.interventions import _edt_1d_batch_exact

    line = np.full((1, 260), np.inf, dtype=np.float64)
    line[0, 100] = 0.0
    out = _edt_1d_batch_exact(line, 2.0)
    assert out[0, 100] == 0.0
    assert out[0, 103] == pytest.approx(36.0)

    assert cli_main(["audit", "report", "--demo", "--format", "json"]) == 0
    assert "TRIPOD+AI" in capsys.readouterr().out
    assert cli_main(["audit", "report", "--demo", "--format", "csv"]) == 0
    assert "CLAIM" in capsys.readouterr().out
    assert cli_main(["audit", "report", "--demo", "--format", "markdown"]) == 0
    assert "FUTURE-AI" in capsys.readouterr().out
    assert cli_main(["audit", "signal", "--demo", "--bootstrap", "10"]) == 0
    assert "bio_signal" in capsys.readouterr().out
    assert cli_main(["audit", "calibration", "--demo"]) == 0
    assert "raw_calibration" in capsys.readouterr().out
    assert cli_main(["audit", "cohort", "--demo"]) == 0
    assert "cohort_integrity" in capsys.readouterr().out


def test_new_modules_validation_and_edge_coverage() -> None:
    from pynumbra.errors import ContractViolationError, InputError

    # Clean cohort with FeatureTable input and zero anomalies
    ft = FeatureTable(
        values=np.array([[1.0], [1.1], [1.0], [1.1]]),
        feature_names=("x",),
        sample_ids=("S1", "S2", "S3", "S4"),
        patient_ids=("P1", "P2", "P3", "P4"),
        modality="clin",
    )
    clean_rep = audit_cohort_integrity(
        patient_ids=["P1", "P2", "P3", "P4"],
        site_ids=["a", "a", "b", "b"],
        features=ft,
        labels=[0, 1, 0, 1],
    )
    assert "No integrity anomalies detected." in clean_rep.to_markdown()
    with pytest.raises(InputError):
        audit_cohort_integrity(patient_ids=[])
    with pytest.raises(ContractViolationError):
        audit_cohort_integrity(patient_ids=["P1"], collapse_min_records=1)
    with pytest.raises(ContractViolationError):
        audit_cohort_integrity(patient_ids=["P1"], missingness_spike_delta=0.0)
    with pytest.raises(ContractViolationError):
        audit_cohort_integrity(patient_ids=["P1"], prevalence_gap_threshold=2.0)
    with pytest.raises(ContractViolationError):
        audit_cohort_integrity(patient_ids=["P1"], smd_threshold=-1.0)
    with pytest.raises(ContractViolationError):
        audit_cohort_integrity(patient_ids=["P1"], discordance_threshold=1.5)
    with pytest.raises(InputError):
        audit_cohort_integrity(patient_ids=["P1", "P2"], site_ids=["a"])
    with pytest.raises(InputError):
        audit_cohort_integrity(patient_ids=["P1", "P2"], record_ids=["R1"])
    with pytest.raises(InputError):
        audit_cohort_integrity(patient_ids=["P1", "P2"], timepoints=["t0"])
    with pytest.raises(InputError):
        audit_cohort_integrity(patient_ids=["P1", "P2"], labels=[0])
    with pytest.raises(InputError):
        audit_cohort_integrity(patient_ids=["P1", "P2"], label_sources={"r": [0]})
    with pytest.raises(InputError):
        audit_cohort_integrity(patient_ids=["P1", "P2"], features={"x": [1.0]})
    with pytest.raises(InputError):
        audit_cohort_integrity(patient_ids=["P1", "P2"], features=ft)
    with pytest.raises(InputError):
        audit_cohort_integrity(patient_ids=["P1", "P2"], labels=[2, 0])

    # AuditReport empty metrics + failure/unverified states
    empty_rep = build_audit_report(
        report_title="Empty Test",
        findings=[
            __import__("pynumbra.core.findings", fromlist=["Finding"]).Finding(
                code="duplicate_record_ids", severity="warning", message="dup"
            )
        ],
    )
    md = empty_rep.to_markdown()
    assert "No metric rows provided." in md
    assert "FAILED" in md
    assert "UNVERIFIED" in md
    with pytest.raises(InputError):
        build_audit_report(report_title="   ")

    # Survival baseline_hazard recalibration + beyond-support + validation
    t = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0])
    e = np.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=np.int64)
    sp = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9])
    rec_bh = fit_survival_recalibrator(t, e, sp, 10.0, method="baseline_hazard")
    assert rec_bh.slope == pytest.approx(1.0)
    assert rec_bh.transform(sp).shape == sp.shape
    sdca_warn = evaluate_survival_decision_curve(t, e, 1.0 - sp, 30.0)
    assert any(f.code == "survival_dca_horizon_beyond_followup" for f in sdca_warn.findings)
    sdca_neg = evaluate_survival_decision_curve(t, e, 1.0 - sp, 10.0, thresholds=[0.1, 0.5, 0.9])
    assert sdca_neg.thresholds.shape == (3,)
    with pytest.raises(InputError):
        evaluate_survival_decision_curve(t, e, 1.0 - sp[:4], 10.0)
    with pytest.raises(ContractViolationError):
        evaluate_survival_decision_curve(t, e, 1.0 - sp, -1.0)
    with pytest.raises(InputError):
        evaluate_survival_decision_curve(t, np.array([2] * 8), 1.0 - sp, 10.0)
    with pytest.raises(InputError):
        evaluate_survival_decision_curve(t, e, np.array([1.5] * 8), 10.0)
    with pytest.raises(ContractViolationError):
        evaluate_survival_decision_curve(t, e, 1.0 - sp, 10.0, thresholds=[])
    with pytest.raises(ContractViolationError):
        evaluate_survival_decision_curve(t, e, 1.0 - sp, 10.0, thresholds=[1.0])
    with pytest.raises(InputError):
        compute_integrated_brier_score(t, e, {10.0: sp})
    with pytest.raises(ContractViolationError):
        compute_integrated_brier_score(t, e, {-1.0: sp, 10.0: sp})
    with pytest.raises(InputError):
        compute_integrated_brier_score(t, e, {5.0: sp[:3], 10.0: sp})
    with pytest.raises(InputError):
        compute_integrated_brier_score(t, e, {5.0: np.full(8, 2.0), 10.0: sp})
    with pytest.raises(ContractViolationError):
        evaluate_survival_calibration(t, e, sp, -5.0)
    with pytest.raises(ContractViolationError):
        evaluate_survival_calibration(t, e, sp, 10.0, n_bins=0)
    with pytest.raises(InputError):
        evaluate_survival_calibration(t, e, sp[:2], 10.0)
    with pytest.raises(InputError):
        evaluate_survival_calibration(t, e, np.full(8, 1.5), 10.0)
    with pytest.raises(ContractViolationError):
        fit_survival_recalibrator(t, e, sp, 10.0, method="bad")  # type: ignore[arg-type]  # invalid input test
    with pytest.raises(ContractViolationError):
        fit_survival_recalibrator(t, e, sp, -1.0)
    with pytest.raises(InputError):
        fit_survival_recalibrator(t, e, sp[:3], 10.0)
    with pytest.raises(InputError):
        fit_survival_recalibrator(t, e, np.full(8, -0.5), 10.0)
    with pytest.raises(InputError):
        evaluate_site_survival(t, e, np.zeros(3), ["a"] * 8)
    with pytest.raises(InputError):
        evaluate_site_survival(t, e, 1.0 - sp, ["a"] * 3)
    with pytest.raises(InputError):
        evaluate_site_survival(t, e, 1.0 - sp, ["a"] * 8, patient_ids=["p"])
    with pytest.raises(ContractViolationError):
        evaluate_site_survival(t, e, 1.0 - sp, ["a"] * 8, n_bootstrap=-1)
    with pytest.raises(ContractViolationError):
        evaluate_site_survival(t, e, 1.0 - sp, ["a"] * 8, ci_level=1.5)

    # _edt_1d_weighted multi-parabola hull branch coverage
    from pynumbra.analysis.interventions import _edt_1d_weighted

    f_multi = np.array([np.inf, 0.0, np.inf, 4.0, 0.0, np.inf, 100.0, 0.0, np.inf])
    res_fh = _edt_1d_weighted(f_multi, 1.0)
    assert res_fh[1] == 0.0
    assert res_fh[4] == 0.0
    assert res_fh[7] == 0.0
    assert res_fh[0] == 1.0
    assert _edt_1d_weighted(np.empty(0, dtype=np.float64), 1.0).size == 0

    # FDR & paired bootstrap validation + patient-clustered branch
    with pytest.raises(InputError):
        compute_benjamini_hochberg_fdr([])
    with pytest.raises(InputError):
        compute_benjamini_hochberg_fdr([1.5])
    y_pb = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    sa_pb = np.array([0.4, 0.5, 0.4, 0.6, 0.5, 0.4, 0.6, 0.5])
    sb_pb = np.array([0.1, 0.2, 0.15, 0.25, 0.75, 0.8, 0.85, 0.9])
    res_pb = paired_bootstrap_delta_auroc(
        y_pb,
        sa_pb,
        sb_pb,
        patient_ids=["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"],
        n_bootstrap=40,
        seed=3,
    )
    assert res_pb.n_clusters == 4


def test_audit_fixes_ca001_through_ca015() -> None:
    from dataclasses import replace

    from pynumbra.core import SpatialImage
    from pynumbra.core.findings import Finding
    from pynumbra.errors import ContractViolationError, InputError
    from pynumbra.studio.session import StudioOverlay

    # CA-001: Real session (is_synthetic_demo=False) must NEVER spoof passed synthetic items
    real_sess = replace(build_demo_session(), is_synthetic_demo=False)
    real_ws = StudioWorkspace(real_sess)
    real_rep = real_ws.audit_report_payload()["report"]
    assert real_rep["metadata"]["is_synthetic_demo"] is False
    checklist_by_id = {c["item_id"]: c for c in real_rep["checklist"]}
    for unrun_id in ("TRIPOD-9a", "TRIPOD-16", "FUTURE-T1", "FUTURE-E1", "FUTURE-R1"):
        assert checklist_by_id[unrun_id]["status"] == "unverified", unrun_id
    assert all(
        m["scope"] not in ("synthetic_tripod", "synthetic_survival") for m in real_rep["metrics"]
    )
    assert real_rep["data_integrity_digest_sha256"] is None

    # CA-002: RunManifest SHA-256 cache_key digests (64 hex chars), never run_id strings
    demo_ws = StudioWorkspace(build_demo_session())
    demo_rep = demo_ws.audit_report_payload()["report"]
    expected_ck = demo_ws.session.manifests_payload()[0]["cache_key"]
    assert demo_rep["run_manifest_digests"] == [expected_ck]
    assert re.fullmatch(r"[0-9a-f]{64}", expected_ck) is not None

    # CA-003: Infinite pairwise covariate SMD flags shift while keeping strict JSON valid
    inf_rep = audit_cohort_integrity(
        patient_ids=["P1", "P2", "P3", "P4"],
        site_ids=["a", "a", "b", "b"],
        features={"const_shifted": [1.0, 1.0, 5.0, 5.0]},
    )
    assert inf_rep.site_shift is not None
    assert "const_shifted" in inf_rep.site_shift.shifted_covariates
    assert any(f.code == "site_covariate_shift" for f in inf_rep.findings)
    json.loads(inf_rep.to_json())

    # CA-004: input_digest_sha256 changes for record_ids, timepoints, features, label_sources
    base_d = audit_cohort_integrity(
        patient_ids=["P1", "P2"],
        site_ids=["a", "b"],
        record_ids=["R1", "R2"],
        timepoints=["t0", "t0"],
        features={"x": [1.0, 2.0]},
        label_sources={"src1": [0, 1]},
    ).input_digest_sha256
    assert (
        audit_cohort_integrity(
            patient_ids=["P1", "P2"],
            site_ids=["a", "b"],
            record_ids=["R1", "R9"],
            timepoints=["t0", "t0"],
            features={"x": [1.0, 2.0]},
            label_sources={"src1": [0, 1]},
        ).input_digest_sha256
        != base_d
    )
    assert (
        audit_cohort_integrity(
            patient_ids=["P1", "P2"],
            site_ids=["a", "b"],
            record_ids=["R1", "R2"],
            timepoints=["t0", "t1"],
            features={"x": [1.0, 2.0]},
            label_sources={"src1": [0, 1]},
        ).input_digest_sha256
        != base_d
    )
    assert (
        audit_cohort_integrity(
            patient_ids=["P1", "P2"],
            site_ids=["a", "b"],
            record_ids=["R1", "R2"],
            timepoints=["t0", "t0"],
            features={"x": [1.0, float("nan")]},
            label_sources={"src1": [0, 1]},
        ).input_digest_sha256
        != base_d
    )
    assert (
        audit_cohort_integrity(
            patient_ids=["P1", "P2"],
            site_ids=["a", "b"],
            record_ids=["R1", "R2"],
            timepoints=["t0", "t0"],
            features={"x": [1.0, 2.0]},
            label_sources={"src1": [0, 0]},
        ).input_digest_sha256
        != base_d
    )

    # CA-005: blank timepoints don't bypass collapse check; NaN labels excluded from pairing
    blank_rep = audit_cohort_integrity(
        patient_ids=["P1"] * 5,
        timepoints=["t1", "t2", "t3", "t4", "   "],
    )
    assert any(f.code == "collapsed_patient_ids_detected" for f in blank_rep.findings)
    nan_lbl_rep = audit_cohort_integrity(
        patient_ids=["P1", "P2"],
        label_sources={"a": [float("nan"), 1], "b": [float("nan"), 0]},
    )
    assert nan_lbl_rep.label_discordances[0].n_paired == 1
    assert nan_lbl_rep.label_discordances[0].discordance_rate == pytest.approx(1.0)

    # CA-006: evaluate_site_survival validates single-entry horizons and [0, 1] probs
    t_s = np.linspace(1.0, 20.0, 20)
    e_s = np.array([1, 0] * 10, dtype=np.int64)
    r_s = np.linspace(0.1, 0.9, 20)
    with pytest.raises(ContractViolationError):
        evaluate_site_survival(
            t_s, e_s, r_s, ["a"] * 20, survival_probs_by_horizon={-5.0: np.full(20, 0.5)}
        )
    with pytest.raises(ContractViolationError):
        evaluate_site_survival(
            t_s, e_s, r_s, ["a"] * 20, survival_probs_by_horizon={True: np.full(20, 0.5)}
        )
    with pytest.raises(InputError):
        evaluate_site_survival(
            t_s, e_s, r_s, ["a"] * 20, survival_probs_by_horizon={10.0: np.full(20, 2.5)}
        )

    # CA-007: pynumbra audit subcommands fail loudly without --demo
    for sub in ("signal", "calibration", "cohort", "report"):
        assert cli_main(["audit", sub]) == 3

    # CA-008: patient-clustered bootstrap & n_bootstrap/ci_level validation in signal_audit
    rng = np.random.default_rng(7)
    y_cl = np.tile([0, 0, 1, 1], 15).astype(np.int64)
    sites_cl = np.array(["a"] * 30 + ["b"] * 30)
    pids_cl = tuple(f"P_{i % 6}" for i in range(60))
    x_cl = y_cl * 1.5 + rng.normal(0.0, 0.8, size=60)
    tbl_cl = FeatureTable(
        values=x_cl[:, None],
        feature_names=("f1",),
        sample_ids=tuple(f"S_{i}" for i in range(60)),
        patient_ids=pids_cl,
        modality="synth",
    )
    with pytest.raises(InputError):
        audit_feature_signals(tbl_cl, y_cl, sites_cl, n_bootstrap=-1)
    with pytest.raises(InputError):
        audit_feature_signals(tbl_cl, y_cl, sites_cl, n_bootstrap=20, ci_level=1.5)
    sig_cl = audit_feature_signals(tbl_cl, y_cl, sites_cl, n_bootstrap=40, seed=7)
    assert sig_cl.feature_reports[0].fdr_q_value is not None

    # CA-011: root-level nn.Parameter randomization without mutating source
    torch = pytest.importorskip("torch")
    from pynumbra.models.pytorch import randomize_pytorch_model

    class _RootParamMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(4))

    rp = _RootParamMod()
    orig_p = rp.scale.detach().clone()
    rp_copy = randomize_pytorch_model(rp, seed=9)
    assert torch.equal(rp.scale, orig_p)
    assert not torch.equal(rp_copy.scale, orig_p)

    # CA-012: damped 2x2 Newton-Raphson converges on strongly miscalibrated survival probs
    rng2 = np.random.default_rng(42)
    z2 = rng2.normal(0.0, 1.0, size=160)
    t2 = np.clip(np.exp(2.7 - 0.8 * z2 + rng2.normal(0.0, 0.7, size=160)), 1.0, 60.0)
    e2 = (rng2.uniform(0.0, 1.0, size=160) < 0.75).astype(np.int64)
    # Strongly miscalibrated (large cloglog intercept + slope distortion) yet unclipped/interior
    p2_shifted = np.clip(np.exp(-np.exp(1.1 + 0.55 * z2)), 1e-4, 1.0 - 1e-4)
    recal_nr = fit_survival_recalibrator(t2, e2, p2_shifted, 20.0, method="slope_intercept")
    assert recal_nr.converged is True
    assert recal_nr.intercept < -0.5

    # CA-013: insertion faithfulness rejects non-finite perturbed scores
    x_i = np.ones((2, 2), dtype=np.float32)
    a_i = np.array([[1.0, 2.0], [3.0, 4.0]])
    calls = {"n": 0}

    def _bad_pred(arr: np.ndarray) -> float:
        calls["n"] += 1
        return 0.0 if calls["n"] == 1 else float("nan")

    with pytest.raises(InputError, match="non-finite"):
        evaluate_insertion_faithfulness(_bad_pred, x_i, a_i, fractions=(0.25,), n_random_trials=2)

    # CA-014: gamma_qa path runs compute_gamma_index when pred_dose & ref_dose overlays exist
    sess_g = build_demo_session()
    first_cid = next(iter(sess_g.cases))
    g_geom = sess_g.cases[first_cid].image.geometry
    dose_arr = np.full(g_geom.shape, 50.0, dtype=np.float32)
    dose_img = SpatialImage(array=dose_arr, geometry=g_geom, intensity_unit="Gy")
    new_ov = dict(sess_g.cases[first_cid].overlays)
    new_ov["pred_dose"] = StudioOverlay(label="Pred Dose", image=dose_img)
    new_ov["ref_dose"] = StudioOverlay(label="Ref Dose", image=dose_img)
    new_cases = dict(sess_g.cases)
    new_cases[first_cid] = replace(sess_g.cases[first_cid], overlays=new_ov)
    ws_g = StudioWorkspace(replace(sess_g, cases=new_cases))
    rel_g = ws_g.reliability_audit_payload()
    assert rel_g["rt_qa"]["gamma_qa"]["criterion"] == "3%/3mm"
    assert rel_g["rt_qa"]["gamma_qa"]["pass_rate"] == pytest.approx(1.0)

    # CA-015: TRIPOD-9a prints only blocking error codes; AuditMetricRow rejects NaN; escapes '|'
    with pytest.raises(InputError):
        AuditMetricRow(scope="s", metric_name="m", value=float("nan"))
    rep_15 = build_audit_report(
        report_title="Escape | Test",
        metrics=[AuditMetricRow(scope="s|1", metric_name="m|1", value=0.5, notes="a|b")],
        findings=[
            Finding(code="duplicate_record_ids", severity="warning", message="dup"),
            Finding(code="unrelated_warning", severity="warning", message="other"),
        ],
    )
    t9a = next(c for c in rep_15.checklist if c.item_id == "TRIPOD-9a")
    assert "duplicate_record_ids" in t9a.evidence
    assert "unrelated_warning" not in t9a.evidence
    md_15 = rep_15.to_markdown()
    assert "a\\|b" in md_15


def test_studio_reliability_ui_keys_match_payload() -> None:
    payload = StudioWorkspace(build_demo_session()).reliability_audit_payload()
    html = (
        Path(__file__).resolve().parents[2] / "src/pynumbra/studio/_static/index.html"
    ).read_text(encoding="utf-8")
    pts = payload["selective_classification"]["points"]
    for key in re.findall(
        r"\bpt\.([a-z_]+)", html[html.index("async function loadReliabilityAndAuditReport") :]
    ):
        assert key in pts[0], key
    assert "icc_agreement" in html
    assert "icc_a1" not in html
    assert payload["perturbation_qa"]["stability"]["icc_agreement"] is not None
    partial = [p for p in pts if p["coverage"] < 1.0]
    assert any(p["n_deferred_positives"] > 0 for p in partial)
    for p in partial:
        assert p["n_deferred_positives"] <= p["n_deferred"]
        if p["deferred_positive_rate"] is not None:
            assert p["n_deferred_positives"] == round(p["deferred_positive_rate"] * p["n_deferred"])


def test_cohort_integrity_canonical_int_float_labels() -> None:
    def run(a: list, b: list):
        return audit_cohort_integrity(
            patient_ids=["P1", "P2", "P3", "P4"],
            site_ids=["A", "A", "B", "B"],
            label_sources={"registry": a, "pathology": b},
        )

    r1 = run([0, 1, 0, None], [0.0, 1.0, 0.0, float("nan")])
    r2 = run([0, 1, 0, None], [0, 1, 0, None])
    r3 = run([np.int64(0), True, 0, None], [np.float64(0.0), 1.0, 0.0, None])
    for r in (r1, r3):
        d = r.label_discordances[0]
        assert d.n_paired == 3
        assert d.n_discordant == 0
        assert d.discordance_rate == 0.0
    assert r1.input_digest_sha256 == r2.input_digest_sha256 == r3.input_digest_sha256
    bad = run([0, 1, 0, None], [1.0, 1.0, 0.0, None])
    assert bad.label_discordances[0].n_discordant == 1
