# SPDX-License-Identifier: Apache-2.0
"""Targeted regression tests for m03 domain/utility and design/HCI critic remediation."""

from __future__ import annotations

import json
import math
import re
import threading
import urllib.error
import urllib.request
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pynumbra.cli.main import _assemble_dicom_studio_session, _assemble_tabular_studio_session
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import SpatialImage
from pynumbra.core.text import ClinicalDocument, EvidenceSpan, ExtractedClaim, ExtractionRecord
from pynumbra.errors import ContractViolationError
from pynumbra.evaluation.extraction import evaluate_structured_extraction
from pynumbra.imaging.datasets import load_cbioportal_study_json
from pynumbra.models.contracts import ModelTask
from pynumbra.studio.server import create_studio_server
from pynumbra.studio.session import StudioCaseBundle, StudioSession, build_demo_session
from pynumbra.studio.workspace import StudioWorkspace


def _post_json(url: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            return int(exc.code), json.loads(exc.read().decode("utf-8"))
        finally:
            exc.close()


# ---------------------------------------------------------------------------
# UC-016: cBioPortal sample_by_patient mutation missingness (no zero-impute)
# ---------------------------------------------------------------------------


def test_cbioportal_sample_by_patient_prevents_wild_type_imputation(tmp_path: Path) -> None:
    bundle: dict[str, Any] = {
        "study_id": "synth_cbio",
        "patient_ids": ["P1", "P2", "P3"],
        "sample_by_patient": {"P1": "S1", "P2": "S2"},
        "clinical": [
            {"patientId": "P1", "clinicalAttributeId": "OS_MONTHS", "value": "12"},
            {"patientId": "P1", "clinicalAttributeId": "OS_STATUS", "value": "1:DECEASED"},
            {"patientId": "P2", "clinicalAttributeId": "OS_MONTHS", "value": "24"},
            {"patientId": "P2", "clinicalAttributeId": "OS_STATUS", "value": "0:LIVING"},
            {"patientId": "P3", "clinicalAttributeId": "OS_MONTHS", "value": "18"},
            {"patientId": "P3", "clinicalAttributeId": "OS_STATUS", "value": "0:LIVING"},
        ],
        "mutations": [
            {"patientId": "P1", "gene": {"hugoGeneSymbol": "TP53"}},
        ],
        "mrna_zscores": [
            {"patientId": "P1", "hugoGeneSymbol": "EGFR", "value": 1.2},
            {"patientId": "P2", "hugoGeneSymbol": "EGFR", "value": -0.5},
        ],
    }
    p = tmp_path / "study.json"
    p.write_text(json.dumps(bundle), encoding="utf-8")

    cohort = load_cbioportal_study_json(p)
    tp53_idx = cohort.mutations.feature_names.index("TP53")
    assert cohort.mutations.values[0, tp53_idx] == 1.0  # P1 mutated
    assert cohort.mutations.values[1, tp53_idx] == 0.0  # P2 sampled, no row -> WT
    assert np.isnan(cohort.mutations.values[2, tp53_idx])  # P3 un-sampled -> NaN
    assert np.all(np.isnan(cohort.mutations.values[2, :]))
    assert any(f.code == "mutation_panel_coverage_assumed" for f in cohort.findings)

    # Explicit sequenced_patient_ids overrides sample_by_patient
    cohort_ovr = load_cbioportal_study_json(p, sequenced_patient_ids=["P1"])
    assert cohort_ovr.mutations.values[0, tp53_idx] == 1.0
    assert np.isnan(cohort_ovr.mutations.values[1, tp53_idx])
    assert np.isnan(cohort_ovr.mutations.values[2, tp53_idx])

    # Backward compatibility when sample_by_patient is absent
    del bundle["sample_by_patient"]
    p_legacy = tmp_path / "legacy.json"
    p_legacy.write_text(json.dumps(bundle), encoding="utf-8")
    cohort_leg = load_cbioportal_study_json(p_legacy)
    assert cohort_leg.mutations.values[2, tp53_idx] == 0.0
    assert any(f.code == "mutation_sampling_unverified" for f in cohort_leg.findings)

    # Malformed non-mapping sample_by_patient fails loudly
    bundle["sample_by_patient"] = ["P1"]
    p_bad = tmp_path / "bad.json"
    p_bad.write_text(json.dumps(bundle), encoding="utf-8")
    with pytest.raises(ContractViolationError, match="sample_by_patient"):
        load_cbioportal_study_json(p_bad)


def test_real_hnsc_tcga_mutation_missingness_and_stratified_km() -> None:
    hnsc_path = Path("data/public_validation/cbioportal_hnsc_tcga/hnsc_tcga_sample.json")
    if not hnsc_path.is_file():
        pytest.skip("Optional public validation file hnsc_tcga_sample.json not present locally.")

    sess = _assemble_tabular_studio_session(hnsc_path)
    tab = sess.tabular_payload()
    assert tab is not None
    mod_by_name = {m["modality"]: m for m in tab["modalities"]}
    mut_miss = mod_by_name["mutations"]["overall_missing_fraction"]
    rna_miss = mod_by_name["transcriptomics"]["overall_missing_fraction"]
    assert mut_miss >= 34 / 120 - 1e-6
    assert mut_miss == pytest.approx(rna_miss, abs=1e-6)
    assert any(f["code"] == "mutation_panel_coverage_assumed" for f in tab["findings"])

    # UC-021: defaults to well-populated CLINICAL_STAGE and provides OS + DFS + stratified KM
    assert tab["subgroup_column"] == "CLINICAL_STAGE"
    an = sess.analytics_payload()
    assert "OS" in an["survival_endpoints"]
    assert "DFS" in an["survival_endpoints"]
    assert "CLINICAL_STAGE" in an["stratified_km"]
    assert an["stratified_km"]["CLINICAL_STAGE"]["n_missing_excluded"] == 0
    assert an["stratified_km"]["TP53_MUT"]["n_missing_excluded"] == 34

    # CA-003: Both OS and DFS endpoints carry full-span binned KM at-risk summaries
    for ep_key in ("OS", "DFS"):
        for container in (sess.survival_endpoints, an["survival_endpoints"]):
            ep = container[ep_key]
            summary = ep["kaplan_meier_at_risk_summary"]
            raw_rows = ep["kaplan_meier"]["at_risk_table"]
            assert isinstance(summary, list)
            assert len(summary) > 0
            assert summary[0]["time"] == pytest.approx(raw_rows[0]["time"])
            assert summary[-1]["time_end"] == pytest.approx(raw_rows[-1]["time"])
            assert sum(r["n_events"] for r in summary) == ep["n_events"]
            assert sum(r["n_censored"] for r in summary) == ep["n_censored"]
    dfs_ep = an["survival_endpoints"]["DFS"]
    assert dfs_ep["n_events"] == 35
    assert dfs_ep["n_censored"] == 52
    assert sum(r["n_events"] for r in dfs_ep["kaplan_meier_at_risk_summary"]) == 35
    assert sum(r["n_censored"] for r in dfs_ep["kaplan_meier_at_risk_summary"]) == 52

    # Stage 2: full-row cohort audit on the real cohort is bounded and privacy-preserving.
    audit = tab["cohort_audit"]
    assert audit["n_rows"] == 120
    assert audit["n_unique_cases"] == 120
    assert audit["n_unique_patients"] == 120
    assert audit["sites"] == ["__unspecified__"]
    assert len(audit["metadata_columns"]) <= 25
    assert "EGFR" not in audit["metadata_columns"]
    assert "TP53" not in audit["metadata_columns"]
    assert tab["cohort_audit_meta"]["metadata_columns_truncated"] is False
    assert an["site_survival"] is None
    assert an["survival_dca"] is None
    assert an["survival_recalibration"] is None
    skip_codes = {f["code"] for f in tab["findings"]}
    assert "site_survival_skipped_no_site_col" in skip_codes
    assert "survival_dca_skipped_missing_scores" in skip_codes
    assert "survival_recalibration_skipped_no_site_col" in skip_codes

    raw_source = json.loads(hnsc_path.read_text(encoding="utf-8"))
    raw_patient_ids = [str(pid) for pid in raw_source["patient_ids"]]
    host_dir = str(hnsc_path.resolve().parent)
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        saved_text = sess.save(Path(tmp_dir) / "saved").read_text(encoding="utf-8")
        saved_obj = json.loads(saved_text)
        assert saved_obj["schema_version"] == "2.0"
        assert saved_obj["tabular_cohort"]["cohort_audit"]["n_rows"] == 120
        assert saved_obj["analytics"]["site_survival"] is None
        assert saved_obj["analytics"]["survival_dca"] is None
        assert saved_obj["analytics"]["survival_recalibration"] is None

    server = create_studio_server(sess, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        with urllib.request.urlopen(f"{base}/api/tabular", timeout=10) as resp:
            http_tab_text = resp.read().decode("utf-8")
        with urllib.request.urlopen(f"{base}/api/analytics", timeout=10) as resp:
            http_an_text = resp.read().decode("utf-8")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
    http_tab_obj = json.loads(http_tab_text)
    assert http_tab_obj["cohort_audit"]["n_rows"] == 120
    assert len(http_tab_obj["cohort_audit"]["metadata_columns"]) <= 25
    for payload_text in (saved_text, http_tab_text, http_an_text):
        assert host_dir not in payload_text
        for raw_pid in raw_patient_ids:
            assert raw_pid not in payload_text


def test_analytics_payload_enriches_missing_endpoint_at_risk_summary() -> None:
    raw_rows = [
        {"time": float(i + 1), "n_at_risk": 30 - i, "n_events": 1, "n_censored": 0}
        for i in range(30)
    ]
    sess = StudioSession(
        title="KM Enrich Test",
        cases={},
        tabular_cohort={"cohort_name": "synth", "n_samples": 30, "modalities": []},
        survival_endpoints={
            "DFS": {
                "label": "Disease-Free Survival (DFS)",
                "n_samples": 30,
                "n_events": 30,
                "n_censored": 0,
                "kaplan_meier": {"at_risk_table": raw_rows, "time_unit": "months"},
            }
        },
    )
    an = sess.analytics_payload()
    summary = an["survival_endpoints"]["DFS"]["kaplan_meier_at_risk_summary"]
    assert len(summary) == 12
    assert summary[0]["time"] == pytest.approx(1.0)
    assert summary[-1]["time_end"] == pytest.approx(30.0)
    assert sum(r["n_events"] for r in summary) == 30
    assert sum(r["n_censored"] for r in summary) == 0


# ---------------------------------------------------------------------------
# UC-007: Smart initial crosshair avoiding empty superior air padding
# ---------------------------------------------------------------------------


def test_initial_crosshair_avoids_air_padding_and_prefers_mask_centroid() -> None:
    geom = SpatialGeometry(shape=(40, 24, 24), affine=np.eye(4))
    arr = np.full((40, 24, 24), -1000.0, dtype=np.float32)
    arr[4:18, 6:18, 6:18] = 50.0  # foreground strictly in inferior slices 4..17
    img = SpatialImage(array=arr, geometry=geom, intensity_unit="HU")

    # Without mask -> foreground midpoint (~11), never empty air slice 20
    bundle_no_mask = StudioCaseBundle(case_id="AIR_01", image=img)
    ic = bundle_no_mask.to_summary_dict()["initial_crosshair"]
    assert 4 <= ic["s"] <= 17
    assert ic["reason"] == "foreground_midpoint"
    assert ic["air_padded_slices"] >= 20

    # With mask -> ROI centroid
    mask_arr = np.zeros((40, 24, 24), dtype=np.bool_)
    mask_arr[6:10, 8:12, 10:14] = True
    mask_img = SpatialImage(array=mask_arr, geometry=geom, intensity_unit="mask")
    bundle_mask = StudioCaseBundle(case_id="AIR_02", image=img, reference_mask=mask_img)
    ic_m = bundle_mask.to_summary_dict()["initial_crosshair"]
    assert ic_m["s"] == 8
    assert ic_m["reason"] == "reference_mask_centroid"


# ---------------------------------------------------------------------------
# UC-010: Per-claim provenance audit table & demo DOC_01 annotations
# ---------------------------------------------------------------------------


def test_extraction_claim_audits_and_demo_nlp_provenance() -> None:
    doc = ClinicalDocument(
        doc_id="DOC_A",
        text="Finding: lesion pT2, margin clear.",
        case=CaseRef(case_id="C1"),
    )
    audit = evaluate_structured_extraction(
        predictions=[
            ExtractionRecord(
                case=CaseRef(case_id="C1"),
                model_name="test_extractor",
                claims=(
                    ExtractedClaim(
                        field_name="t_stage",
                        value="pT2",
                        evidence=(
                            EvidenceSpan(doc_id="DOC_A", start=16, end=19, quoted_text="pT2"),
                        ),
                    ),
                    ExtractedClaim(
                        field_name="margin",
                        value="clear",
                        evidence=(
                            EvidenceSpan(doc_id="DOC_A", start=10, end=15, quoted_text="clear"),
                        ),
                    ),
                    ExtractedClaim(
                        field_name="grade",
                        value="G2",
                        evidence=(EvidenceSpan(doc_id="MISSING_DOC", start=0, end=2),),
                    ),
                    ExtractedClaim(field_name="nodes", value="N0", evidence=()),
                    ExtractedClaim(field_name="extra", value=None, abstained=True),
                ),
            )
        ],
        references={
            "C1": {
                "t_stage": "pT2",
                "margin": "clear",
                "grade": "G2",
                "nodes": "N0",
                "extra": None,
            }
        },
        documents={"DOC_A": doc},
    )
    payload = audit.to_dict()
    assert payload["n_spans_total"] == 3
    assert payload["n_spans_hallucinated"] == 2
    by_field = {r["field_name"]: r for r in payload["claim_audits"]}
    assert by_field["t_stage"]["span_status"] == "exact_substring"
    assert by_field["t_stage"]["doc_sha256"] == doc.text_sha256
    assert by_field["margin"]["span_status"] == "offset_mismatch"
    assert by_field["grade"]["span_status"] == "doc_missing"
    assert by_field["nodes"]["span_status"] == "no_evidence"
    assert by_field["extra"]["span_status"] == "abstained"
    assert "lesion pT2" not in json.dumps(payload)

    # Demo session: DOC_01 t_stage is exact, margin_status is intentionally offset by 3
    demo = build_demo_session()
    nlp = demo.nlp_payload()
    assert nlp is not None
    assert math.isclose(nlp["exact_accuracy"], 1.0)
    assert math.isclose(nlp["hallucinated_citation_rate"], 1.0 / 3.0, rel_tol=1e-6)
    demo_statuses = {(r["case_id"], r["field_name"]): r["span_status"] for r in nlp["claim_audits"]}
    assert demo_statuses[("DEMO_01", "t_stage")] == "exact_substring"
    assert demo_statuses[("DEMO_01", "margin_status")] == "offset_mismatch"


# ---------------------------------------------------------------------------
# UC-011: Sanitized RTPLAN summary round-trip & real VS_MR_01 check
# ---------------------------------------------------------------------------


def test_rtplan_summary_round_trip_and_split_badge(tmp_path: Path) -> None:
    geom = SpatialGeometry(shape=(4, 8, 8), affine=np.eye(4))
    img = SpatialImage(
        array=np.zeros((4, 8, 8), dtype=np.float32), geometry=geom, intensity_unit="HU"
    )
    plan = {
        "modality": "RTPLAN",
        "rt_plan_geometry": "PATIENT",
        "n_fractions": 25,
        "n_beams": 2,
        "prescription_dose_gy": 50.0,
        "beams": [],
    }
    sess = StudioSession(
        title="RTPLAN Test",
        cases={
            "CASE_01": StudioCaseBundle(
                case_id="CASE_01", image=img, rtplan_summary=plan, split="val"
            )
        },
    )
    out = tmp_path / "sess"
    sess.save(out)
    loaded = StudioSession.load(out)
    summary = loaded.cases["CASE_01"].to_summary_dict()
    assert summary["rtplan_summary"] == plan
    assert summary["split"] == "val"


def test_real_vs_mr_rtplan_sanitized_metadata() -> None:
    vs_dir = Path("data/public_validation/tcia_vestibular_mr_rt")
    if not vs_dir.is_dir():
        pytest.skip("Optional public validation directory tcia_vestibular_mr_rt not present.")
    sess = _assemble_dicom_studio_session(vs_dir, case_id="VS_MR_01", recursive=True)
    summary = sess.overview_dict()["cases"][0]
    assert summary["modalities_present"]["rtplan"] is True
    plan = summary["rtplan_summary"]
    assert plan is not None
    assert plan["n_fractions"] == 1
    assert plan["n_beams"] >= 1
    assert "frame_of_reference_uid" not in plan
    assert "1.2.840." not in json.dumps(plan)


# ---------------------------------------------------------------------------
# UC-005: Live Model A vs Model B adapter comparison endpoint
# ---------------------------------------------------------------------------


def test_studio_compare_models_endpoint() -> None:
    ws = StudioWorkspace(build_demo_session())
    srv = create_studio_server(ws, host="127.0.0.1", port=0)
    port = int(srv.server_address[1])
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        st_bad, err = _post_json(
            f"http://127.0.0.1:{port}/api/workspace/compare-models",
            {"model_a": "missing_a", "model_b": "hu_threshold_blackbox"},
        )
        assert st_bad == 400
        assert "Unknown model_a" in err["error"]

        st_ok, res = _post_json(
            f"http://127.0.0.1:{port}/api/workspace/compare-models",
            {"model_a": "hu_threshold_blackbox", "model_b": "hu_threshold_blackbox"},
        )
        assert st_ok == 200
        assert res["prediction_max_abs_diff"] == pytest.approx(0.0)
        assert res["prediction_mean_abs_diff"] == pytest.approx(0.0)
        assert res["prediction_dice"] == pytest.approx(1.0)
        assert res["target_delta"] is None

        if any(m["key"] == "pytorch_3d_cnn" for m in ws.status_dict()["available_models"]):
            st_pt, res_pt = _post_json(
                f"http://127.0.0.1:{port}/api/workspace/compare-models",
                {"model_a": "pytorch_3d_cnn", "model_b": "pytorch_3d_cnn"},
            )
            assert st_pt == 200
            assert res_pt["prediction_max_abs_diff"] == pytest.approx(0.0)
            assert res_pt["target_delta"] == pytest.approx(0.0)
            assert len(res_pt["layer_cka"]) >= 1

            # CA-002: All 6 built-in cross-model pairs return clean 4xx JSON (never disconnect)
            cross_pairs = [
                ("hu_threshold_blackbox", "pytorch_3d_cnn", 400),
                ("pytorch_3d_cnn", "hu_threshold_blackbox", 400),
                ("hu_threshold_blackbox", "multimodal_fusion", 422),
                ("multimodal_fusion", "hu_threshold_blackbox", 422),
                ("pytorch_3d_cnn", "multimodal_fusion", 422),
                ("multimodal_fusion", "pytorch_3d_cnn", 422),
            ]
            for mod_a, mod_b, expected_status in cross_pairs:
                st_x, err_x = _post_json(
                    f"http://127.0.0.1:{port}/api/workspace/compare-models",
                    {"model_a": mod_a, "model_b": mod_b},
                )
                assert st_x == expected_status, f"{mod_a} vs {mod_b} returned {st_x}: {err_x}"
                assert isinstance(err_x.get("error"), str)
                assert err_x["error"]

            # Two distinct compatible PyTorch checkpoints compare cleanly with diff + CKA
            torch = pytest.importorskip("torch")
            nn = pytest.importorskip("torch.nn")
            from pynumbra.models.pytorch import PyTorchModelAdapter

            class _TinySeg(nn.Module):  # type: ignore[misc]
                def __init__(self, bias_shift: float) -> None:
                    super().__init__()
                    self.conv = nn.Conv3d(1, 2, kernel_size=1)
                    with torch.no_grad():
                        self.conv.weight.zero_()
                        self.conv.weight[0, 0] = 0.01
                        self.conv.weight[1, 0] = -0.01
                        self.conv.bias.copy_(torch.tensor([0.0, bias_shift]))

                def forward(self, x: Any) -> Any:
                    return self.conv(x)

            adp_a = PyTorchModelAdapter(
                _TinySeg(0.1),
                name="ckpt_a",
                task=ModelTask.SEGMENTATION,
                output_name="seg",
                apply_softmax=True,
            )
            adp_b = PyTorchModelAdapter(
                _TinySeg(0.6),
                name="ckpt_b",
                task=ModelTask.SEGMENTATION,
                output_name="seg",
                apply_softmax=True,
            )
            adp_2ch = PyTorchModelAdapter(
                nn.Conv3d(2, 2, kernel_size=1),
                name="ckpt_2ch",
                task=ModelTask.SEGMENTATION,
                output_name="seg",
                apply_softmax=True,
            )
            ws.register_adapter("ckpt_a", adp_a)
            ws.register_adapter("ckpt_b", adp_b)
            ws.register_adapter("ckpt_2ch", adp_2ch)

            st_diff, res_diff = _post_json(
                f"http://127.0.0.1:{port}/api/workspace/compare-models",
                {"model_a": "ckpt_a", "model_b": "ckpt_b"},
            )
            assert st_diff == 200
            assert res_diff["prediction_max_abs_diff"] > 0.01
            assert res_diff["target_delta"] is not None
            assert res_diff["target_delta"] > 0.01
            assert "conv" in res_diff["layer_cka"]

            # Custom PyTorch shape RuntimeError translates cleanly to HTTP 400 JSON
            st_rt, err_rt = _post_json(
                f"http://127.0.0.1:{port}/api/workspace/compare-models",
                {"model_a": "ckpt_a", "model_b": "ckpt_2ch"},
            )
            assert st_rt == 400
            assert "ckpt_2ch" in err_rt["error"]
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_byo_checkpoint_recipe_matches_and_executes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    nn = pytest.importorskip("torch.nn")

    readme_path = Path(__file__).resolve().parents[2] / "README.md"
    if not readme_path.is_file():
        pytest.skip("README.md not present next to tests directory.")
    readme_text = readme_path.read_text(encoding="utf-8")
    m_readme = re.search(
        r"### Attach Your Own Checkpoint in Studio.*?```python\n(.*?)\n```",
        readme_text,
        re.S,
    )
    assert m_readme is not None
    readme_recipe = m_readme.group(1).strip()

    html = (
        resources.files("pynumbra.studio")
        .joinpath("_static/index.html")
        .read_text(encoding="utf-8")
    )
    m_html = re.search(r'<pre id="byo-recipe-code"[^>]*>(.*?)</pre>', html, re.S)
    assert m_html is not None
    html_recipe = m_html.group(1).strip()

    assert readme_recipe == html_recipe
    assert len(readme_recipe.splitlines()) <= 20

    class _DummySegNet(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv3d(1, 2, kernel_size=1)

        def forward(self, x: Any) -> Any:
            return torch.softmax(self.conv(x), dim=1)

    ckpt_path = tmp_path / "weights.pt"
    torch.save(_DummySegNet().state_dict(), ckpt_path)

    captured: dict[str, Any] = {}

    def _fake_serve(ws: StudioWorkspace, *, open_browser: bool = False) -> None:
        captured["ws"] = ws
        captured["open_browser"] = open_browser

    import pynumbra.studio as studio_pkg

    monkeypatch.setattr(studio_pkg, "serve_studio", _fake_serve)
    patched_recipe = readme_recipe.replace("path/to/weights.pt", str(ckpt_path))
    ns: dict[str, Any] = {"MySegmentationNet": _DummySegNet}
    exec(patched_recipe, ns)

    ws = captured["ws"]
    assert captured["open_browser"] is True
    status = ws.status_dict()
    assert status["active_model_key"] == "my_segnet_v1"
    entry = next(m for m in status["available_models"] if m["key"] == "my_segnet_v1")
    assert entry["is_demo_adapter"] is False
    assert isinstance(entry["checkpoint_sha256"], str)
    assert len(entry["checkpoint_sha256"]) == 64


def test_workspace_rebuilds_preserve_stratified_km_and_survival_endpoints() -> None:
    geom = SpatialGeometry(shape=(4, 8, 8), affine=np.eye(4))
    img = SpatialImage(
        array=np.full((4, 8, 8), 80.0, dtype=np.float32), geometry=geom, intensity_unit="HU"
    )
    mask_arr = np.zeros((4, 8, 8), dtype=np.bool_)
    mask_arr[1:3, 2:6, 2:6] = True
    mask_img = SpatialImage(array=mask_arr, geometry=geom, intensity_unit="mask")

    strat_km = {"STAGE": {"n_missing_excluded": 0, "strata": [{"label": "I", "n": 10}]}}
    surv_eps = {
        "OS": {"label": "Overall Survival (OS)", "n_samples": 10, "n_events": 4, "n_censored": 6},
        "DFS": {
            "label": "Disease-Free Survival (DFS)",
            "n_samples": 10,
            "n_events": 3,
            "n_censored": 7,
        },
    }
    tab = {"cohort_name": "synth_cbio", "n_samples": 10, "modalities": []}

    # Path 1: combined session with cached analytics -> append merges analytics & preserves fields
    cached_sess = StudioSession(
        title="Cached Combined",
        cases={"CASE_0": StudioCaseBundle(case_id="CASE_0", image=img, reference_mask=mask_img)},
        tabular_cohort=tab,
        _cached_sections={
            "analytics": {
                "dvh_curves": {"PTV": {"doses_gy": [0.0, 1.0], "volumes_pct": [100.0, 0.0]}},
                "stratified_km": strat_km,
                "survival_endpoints": surv_eps,
            }
        },
    )

    def _fake_loader(*_args: Any, **_kwargs: Any) -> StudioSession:
        return StudioSession(
            title="New DICOM",
            cases={
                "CASE_1": StudioCaseBundle(case_id="CASE_1", image=img, reference_mask=mask_img)
            },
            _cached_sections={
                "analytics": {
                    "dvh_curves": {"GTV": {"doses_gy": [0.0, 2.0], "volumes_pct": [100.0, 0.0]}}
                }
            },
        )

    ws_cached = StudioWorkspace(
        cached_sess,
        dicom_scanner=lambda *_a, **_k: {"series": []},
        dicom_loader=_fake_loader,
    )
    ws_cached.load_dicom_directory("/fake", case_id="CASE_1", append=True)
    an_cached = ws_cached.session.analytics_payload()
    assert an_cached["stratified_km"] == strat_km
    assert an_cached["survival_endpoints"] == surv_eps
    assert "CASE_0:PTV" in an_cached["dvh_curves"]
    assert "CASE_1:GTV" in an_cached["dvh_curves"]

    # Path 2: live session -> append DICOM, _replace_session_analysis, evaluate_active_model
    live_sess = StudioSession(
        title="Live Combined",
        cases={"CASE_0": StudioCaseBundle(case_id="CASE_0", image=img, reference_mask=mask_img)},
        tabular_cohort=tab,
        stratified_km=strat_km,
        survival_endpoints=surv_eps,
    )
    ws_live = StudioWorkspace(
        live_sess,
        dicom_scanner=lambda *_a, **_k: {"series": []},
        dicom_loader=_fake_loader,
        default_model_key="hu_threshold_blackbox",
    )
    ws_live.load_dicom_directory("/fake", case_id="CASE_1", append=True)
    assert ws_live.session.analytics_payload()["stratified_km"] == strat_km
    assert ws_live.session.analytics_payload()["survival_endpoints"] == surv_eps

    ws_live._replace_session_analysis(  # pyright: ignore[reportPrivateUsage]
        case_id="CASE_0",
        model_spec=None,
        executed_graph=None,
        ch_diag=None,
    )
    assert ws_live.session.analytics_payload()["stratified_km"] == strat_km
    assert ws_live.session.analytics_payload()["survival_endpoints"] == surv_eps

    ws_live.evaluate_active_model()
    assert ws_live.session.analytics_payload()["stratified_km"] == strat_km
    assert ws_live.session.analytics_payload()["survival_endpoints"] == surv_eps


def test_csv_survival_dicom_append_preserves_km_and_demo_clears_km() -> None:
    from pynumbra.evaluation.survival import compute_kaplan_meier

    geom = SpatialGeometry(shape=(4, 8, 8), affine=np.eye(4))
    img = SpatialImage(
        array=np.full((4, 8, 8), 80.0, dtype=np.float32), geometry=geom, intensity_unit="HU"
    )
    mask_arr = np.zeros((4, 8, 8), dtype=np.bool_)
    mask_arr[1:3, 2:6, 2:6] = True
    mask_img = SpatialImage(array=mask_arr, geometry=geom, intensity_unit="mask")

    km_res = compute_kaplan_meier(
        np.array([4.0, 8.0, 12.0, 16.0], dtype=np.float64),
        np.array([1, 0, 1, 0], dtype=np.int64),
        time_unit="months",
    )
    strat_km = {"GROUP": {"n_missing_excluded": 0, "groups": [{"label": "A", "n": 2}]}}
    tab = {"cohort_name": "synth_csv", "n_samples": 4, "modalities": []}

    def _fake_loader(*_args: Any, **_kwargs: Any) -> StudioSession:
        return StudioSession(
            title="New DICOM",
            cases={
                "CASE_1": StudioCaseBundle(case_id="CASE_1", image=img, reference_mask=mask_img)
            },
        )

    # Live CSV survival session (survival_endpoints={}): append preserves KM & stratified_km
    live_csv = StudioSession(
        title="CSV Live",
        cases={"CASE_0": StudioCaseBundle(case_id="CASE_0", image=img, reference_mask=mask_img)},
        tabular_cohort=tab,
        kaplan_meier=km_res,
        stratified_km=strat_km,
        survival_endpoints={},
    )
    ws_csv_live = StudioWorkspace(
        live_csv,
        dicom_scanner=lambda *_a, **_k: {"series": []},
        dicom_loader=_fake_loader,
    )
    ws_csv_live.load_dicom_directory("/fake", case_id="CASE_1", append=True)
    an_live = ws_csv_live.session.analytics_payload()
    assert an_live["kaplan_meier"] == km_res.to_dict()
    assert an_live["stratified_km"] == strat_km

    # Cached CSV survival session (survival_endpoints={}): append preserves cached KM
    cached_csv = StudioSession(
        title="CSV Cached",
        cases={"CASE_0": StudioCaseBundle(case_id="CASE_0", image=img, reference_mask=mask_img)},
        tabular_cohort=tab,
        _cached_sections={
            "analytics": {
                "kaplan_meier": km_res.to_dict(),
                "stratified_km": strat_km,
                "site_survival": {"pooled_c_index": 0.75, "n_sites": 2},
                "survival_dca": {"n_samples": 4, "risk_source": "score_col_probability"},
                "survival_recalibration": {"evaluation_mode": "leave_site_out_oof"},
            }
        },
    )
    ws_csv_cached = StudioWorkspace(
        cached_csv,
        dicom_scanner=lambda *_a, **_k: {"series": []},
        dicom_loader=_fake_loader,
    )
    ws_csv_cached.load_dicom_directory("/fake", case_id="CASE_1", append=True)
    an_cached = ws_csv_cached.session.analytics_payload()
    assert an_cached["kaplan_meier"] == km_res.to_dict()
    assert an_cached["stratified_km"] == strat_km
    assert an_cached["site_survival"] == {"pooled_c_index": 0.75, "n_sites": 2}
    assert an_cached["survival_dca"] == {"n_samples": 4, "risk_source": "score_col_probability"}
    assert an_cached["survival_recalibration"] == {"evaluation_mode": "leave_site_out_oof"}

    # Imaging-only demo session (tabular_cohort=None): append still clears synthetic demo KM
    demo_sess = StudioSession(
        title="Demo Imaging Only",
        cases={"CASE_0": StudioCaseBundle(case_id="CASE_0", image=img, reference_mask=mask_img)},
        kaplan_meier=km_res,
        tabular_cohort=None,
    )
    ws_demo = StudioWorkspace(
        demo_sess,
        dicom_scanner=lambda *_a, **_k: {"series": []},
        dicom_loader=_fake_loader,
    )
    ws_demo.load_dicom_directory("/fake", case_id="CASE_1", append=True)
    assert ws_demo.session.analytics_payload()["kaplan_meier"] is None


def test_compare_adapters_output_bucket_order_matches_analysis() -> None:
    from pynumbra.models.callable import CallableModelAdapter
    from pynumbra.models.contracts import PredictionBundle

    # CA-008: when two adapters share both continuous_maps and masks, continuous_maps wins
    # (matching pynumbra.analysis.comparison._select_shared_output precedence).
    geom = SpatialGeometry(shape=(4, 8, 8), affine=np.eye(4))
    img = SpatialImage(
        array=np.full((4, 8, 8), 10.0, dtype=np.float32), geometry=geom, intensity_unit="HU"
    )
    sess = StudioSession(
        title="Bucket Order Test",
        cases={"C1": StudioCaseBundle(case_id="C1", image=img)},
    )

    class _DualBucketAdapter(CallableModelAdapter):
        def __init__(self, name: str, cont_val: float) -> None:
            super().__init__(
                lambda a: (a > 0).astype(np.bool_),
                name=name,
                task=ModelTask.SEGMENTATION,
                output_name="seg",
                output_kind="masks",
            )
            self._cont_val = cont_val

        def predict(
            self,
            image: SpatialImage | np.ndarray[Any, Any],
            *,
            case_ref: CaseRef | None = None,
        ) -> PredictionBundle:
            arr = np.asarray(image.array if isinstance(image, SpatialImage) else image)
            arr_f = np.asarray(arr, dtype=np.float32)
            return PredictionBundle(
                model_name=self.spec.name,
                task=self.spec.task,
                case_ref=case_ref,
                masks={"seg": (arr_f > 0).astype(np.bool_)},
                continuous_maps={
                    "cont": np.full((1, 1, *arr_f.shape), self._cont_val, dtype=np.float32)
                },
            )

    ws = StudioWorkspace(
        sess,
        adapters={
            "dual_a": _DualBucketAdapter("dual_a", 1.0),
            "dual_b": _DualBucketAdapter("dual_b", 2.5),
        },
        include_demo_adapters=False,
    )
    res = ws.compare_adapters("dual_a", "dual_b", case_id="C1")
    assert res["output_name"] == "cont"
    assert res["prediction_max_abs_diff"] == pytest.approx(1.5)
    assert res["target_delta"] == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# UI-001..UI-013 & UC-008/UC-009/UC-012/UC-018: WCAG contrast & HTML checks
# ---------------------------------------------------------------------------


def test_studio_html_wcag_aa_contrast_and_accessibility_contracts() -> None:
    html = (
        resources.files("pynumbra.studio")
        .joinpath("_static/index.html")
        .read_text(encoding="utf-8")
    )

    # WCAG 2.1 AA >= 4.5:1 on semantic tokens in both dark & light themes
    def hex_to_rgb(h: str) -> tuple[int, int, int]:
        h = h.lstrip("#")
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    def rgba_blend(rgba_str: str, bg: tuple[int, int, int]) -> tuple[int, int, int]:
        m = re.match(r"rgba\(\s*(\d+),\s*(\d+),\s*(\d+),\s*([\d.]+)\s*\)", rgba_str)
        assert m is not None
        r, g, b, a = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
        return (
            round(a * r + (1 - a) * bg[0]),
            round(a * g + (1 - a) * bg[1]),
            round(a * b + (1 - a) * bg[2]),
        )

    def rel_lum(rgb: tuple[int, int, int]) -> float:
        def ch(v: int) -> float:
            x = v / 255.0
            return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4

        return 0.2126 * ch(rgb[0]) + 0.7152 * ch(rgb[1]) + 0.0722 * ch(rgb[2])

    def contrast(fg: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
        hi, lo = sorted((rel_lum(fg), rel_lum(bg)), reverse=True)
        return (hi + 0.05) / (lo + 0.05)

    for pat in (r":root\s*\{(.*?)\}", r'html\[data-theme="light"\]\s*\{(.*?)\}'):
        m = re.search(pat, html, re.S)
        assert m is not None
        tv = {k: v.strip() for k, v in re.findall(r"--([\w-]+):\s*([^;]+);", m.group(1))}
        for base_key in ("card", "surface", "card-alt"):
            base_rgb = hex_to_rgb(tv[base_key])
            for fg_k, bg_k in (
                ("info-fg", "info-bg"),
                ("warn-fg", "warn-bg"),
                ("ok-fg", "ok-bg"),
                ("bad-fg", "bad-bg"),
                ("toast-fg", None),
                ("muted", None),
                ("text", None),
            ):
                fg = hex_to_rgb(tv[fg_k])
                bg = rgba_blend(tv[bg_k], base_rgb) if bg_k else base_rgb
                assert contrast(fg, bg) >= 4.5, f"{fg_k} on {bg_k or base_key} < 4.5:1"

    # CA-007: nested compositing check for .preset-card.active > .pill-ok in both themes
    m_preset_active = re.search(
        r"\.preset-card\.active\s*\{[^}]*background:\s*(rgba\([^)]+\))", html
    )
    assert m_preset_active is not None
    preset_active_bg = m_preset_active.group(1)
    for pat in (r":root\s*\{(.*?)\}", r'html\[data-theme="light"\]\s*\{(.*?)\}'):
        m = re.search(pat, html, re.S)
        assert m is not None
        tv = {k: v.strip() for k, v in re.findall(r"--([\w-]+):\s*([^;]+);", m.group(1))}
        ok_fg = hex_to_rgb(tv["ok-fg"])
        for base_key in ("card", "surface", "card-alt", "bg"):
            base_rgb = hex_to_rgb(tv[base_key])
            active_bg = rgba_blend(preset_active_bg, base_rgb)
            pill_on_active = rgba_blend(tv["ok-bg"], active_bg)
            assert contrast(ok_fg, pill_on_active) >= 4.5, (
                f"ok-fg on .preset-card.active({base_key}) > .pill-ok < 4.5:1"
            )

    # CA-004: forbid inline var(--rose) text errors and raw-hue SVG <text> fills
    assert 'style.color = "var(--rose)"' not in html
    assert "style.color = 'var(--rose)'" not in html
    assert not re.search(r"(?<![-\w])color\s*:\s*var\(--rose\)", html)
    assert not re.search(r'<text\b[^>]*fill="\$\{col\}"', html)

    # Key structural & accessibility markers
    for marker in (
        'role="tablist"',
        'role="tab"',
        'role="tabpanel"',
        ":focus-visible",
        ":disabled",
        ".table-scroll",
        "@media (max-width: 1100px)",
        "@media (max-width: 820px)",
        'id="byo-checkpoint-details"',
        "weights_only=True",
        'id="cmp-model-a"',
        'id="cmp-model-b"',
        'id="btn-compare-models"',
        'id="err-legend-row"',
        'id="rtplan-summary-card"',
        'id="km-endpoint-select"',
        'id="km-subgroup-select"',
        'id="exp-fmap-notice"',
        'id="occ-unit-lbl"',
        'step="any"',
        "No imaging case-modality availability matrix in this session.",
        "drawNeutralDeltaCanvas",
        "copyWithFeedback",
        'id="exp-arch-shell"',
        "min-width:${Math.min(totalW, 640)}px",
        "zero_fraction",
        "placedLabels",
    ):
        assert marker in html, f"Expected HTML marker missing: {marker!r}"
