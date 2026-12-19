# SPDX-License-Identifier: Apache-2.0
"""Targeted regression tests for m03 domain/utility and design/HCI critic remediation."""

from __future__ import annotations

import json
import math
import re
import threading
import urllib.error
import urllib.request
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
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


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
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# UI-001..UI-013 & UC-008/UC-009/UC-012/UC-018: WCAG contrast & HTML checks
# ---------------------------------------------------------------------------


def test_studio_html_wcag_aa_contrast_and_accessibility_contracts() -> None:
    html = Path("src/pynumbra/studio/_static/index.html").read_text(encoding="utf-8")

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
        card_rgb = hex_to_rgb(tv["card"])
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
            bg = rgba_blend(tv[bg_k], card_rgb) if bg_k else card_rgb
            assert contrast(fg, bg) >= 4.5, f"{fg_k} on {bg_k or 'card'} < 4.5:1"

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
        "min-width:${totalW}px",
        "zero_fraction",
    ):
        assert marker in html, f"Expected HTML marker missing: {marker!r}"
