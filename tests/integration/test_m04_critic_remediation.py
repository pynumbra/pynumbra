# SPDX-License-Identifier: Apache-2.0
"""Targeted regression tests for m04 domain/utility and design/HCI critic remediation."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.image import SpatialImage
from pynumbra.errors import CapabilityError
from pynumbra.studio.server import create_studio_server
from pynumbra.studio.session import StudioCaseBundle, StudioSession, build_demo_session
from pynumbra.studio.workspace import StudioWorkspace


def _get_json(url: str) -> tuple[int, dict[str, Any]]:
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            return int(exc.code), json.loads(exc.read().decode("utf-8"))
        finally:
            exc.close()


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


def _make_single_modality_session(
    case_id: str, modality: str, intensity_unit: str
) -> StudioSession:
    geom = SpatialGeometry(shape=(6, 16, 16), affine=np.eye(4), coordinate_system="LPS")
    arr = np.full((6, 16, 16), 40.0 if intensity_unit == "HU" else 120.0, dtype=np.float32)
    bundle = StudioCaseBundle(
        case_id=case_id,
        image=SpatialImage(array=arr, geometry=geom, intensity_unit=intensity_unit),
        modalities_present={modality: True},
    )
    return StudioSession(title=f"{modality.upper()} Single Case", cases={case_id: bundle})


# ---------------------------------------------------------------------------
# UC-022: Zero-branch multimodal compatibility guard across all explorer routes
# ---------------------------------------------------------------------------


def test_uc022_zero_branch_multimodal_guards_http_422_and_overview_short_circuit() -> None:
    pytest.importorskip("torch")
    mr_sess = _make_single_modality_session("DICOM_CASE_01", "mr", "mr")
    ws = StudioWorkspace(
        mr_sess,
        preset_key="dicom_study",
        default_model_key="multimodal_fusion",
    )

    ov = ws.explorer_overview(case_id="DICOM_CASE_01")
    assert ov["compatible_with_case"] is False
    assert ov["cls_probs"] is None
    assert ov["baseline_mean_prob"] is None
    assert ov["baseline_prob_slice"] is None
    assert ov["executed_graph"] is None
    assert ov["layers"] == []
    assert all(v is False for v in ov["branch_present"].values())
    assert all(v is False for v in ov["active_branches"].values())
    assert all(v == 0.0 for v in ov["branch_norms"].values())
    # Real MR input preview slice preserved (not fabricated zeros).
    assert np.allclose(np.asarray(ov["input_slice"], dtype=np.float64), 120.0)

    with pytest.raises(CapabilityError):
        ws.explorer_layer_maps("DICOM_CASE_01", "fusion_conv")
    with pytest.raises(CapabilityError):
        ws.explorer_ablate_channels("DICOM_CASE_01", layer_name="fusion_conv", channels=[0])
    with pytest.raises(CapabilityError):
        ws.explorer_occlude_region("DICOM_CASE_01", s=2, r=8, c=8, radius=2, fill_value=0.0)
    with pytest.raises(CapabilityError):
        ws.explorer_multimodal_probe("DICOM_CASE_01", active_modalities={"t1c_mri": False})

    srv = create_studio_server(ws, host="127.0.0.1", port=0)
    base = f"http://127.0.0.1:{int(srv.server_address[1])}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        st_ov, data_ov = _get_json(f"{base}/api/explorer/overview?case_id=DICOM_CASE_01")
        assert st_ov == 200
        assert data_ov["compatible_with_case"] is False
        assert data_ov["cls_probs"] is None
        assert data_ov["baseline_mean_prob"] is None
        assert data_ov["layers"] == []

        qs = urllib.parse.urlencode({"case_id": "DICOM_CASE_01", "layer": "fusion_conv"})
        st_lay, _ = _get_json(f"{base}/api/explorer/layer?{qs}")
        assert st_lay == 422

        st_abl, _ = _post_json(
            f"{base}/api/explorer/ablate-channels",
            {"case_id": "DICOM_CASE_01", "layer_name": "fusion_conv", "channels": [0]},
        )
        assert st_abl == 422

        st_occ, _ = _post_json(
            f"{base}/api/explorer/occlude",
            {"case_id": "DICOM_CASE_01", "s": 2, "r": 8, "c": 8, "radius": 2, "fill_value": 0.0},
        )
        assert st_occ == 422

        st_mm, _ = _post_json(
            f"{base}/api/explorer/multimodal-probe",
            {"case_id": "DICOM_CASE_01", "active_modalities": {"t1c_mri": False}},
        )
        assert st_mm == 422

        st_ev, _ = _post_json(
            f"{base}/api/workspace/evaluate",
            {"case_ids": ["DICOM_CASE_01"]},
        )
        assert st_ev == 422
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# UC-024: Auto-fallback from incompatible multimodal adapter on DICOM load
# ---------------------------------------------------------------------------


def test_uc024_load_dicom_auto_switches_away_from_multimodal_fusion() -> None:
    pytest.importorskip("torch")
    mr_sess = _make_single_modality_session("MR_01", "mr", "mr")
    ct_sess = _make_single_modality_session("CT_01", "ct", "HU")

    def _loader(
        path: str,
        ct_series: str | None,
        rtstruct_series: str | None,
        rtdose_series: str | None,
        case_id: str,
        recursive: bool,
        seg_series: str | None = None,
        /,
    ) -> StudioSession:
        _ = (ct_series, rtstruct_series, rtdose_series, case_id, recursive, seg_series)
        return mr_sess if "mr" in path else ct_sess

    # With torch available -> prefers pytorch_3d_cnn for both CT and MR.
    ws_torch = StudioWorkspace(
        build_demo_session(),
        preset_key="brain_rn_multimodal",
        default_model_key="multimodal_fusion",
        dicom_loader=_loader,
    )
    res_ct = ws_torch.load_dicom_directory("/fake/ct", case_id="CT_01", append=False)
    assert ws_torch.status_dict()["active_model_key"] == "pytorch_3d_cnn"
    assert res_ct["adapter_switch"]["previous_model_key"] == "multimodal_fusion"
    assert res_ct["adapter_switch"]["active_model_key"] == "pytorch_3d_cnn"
    assert any(
        f["code"] == "adapter_auto_switched_incompatible_modalities" for f in res_ct["findings"]
    )

    # Without pytorch_3d_cnn -> falls back to hu_threshold_blackbox with non-HU warning for MR.
    ws_no_pt = StudioWorkspace(
        build_demo_session(),
        preset_key="brain_rn_multimodal",
        default_model_key="multimodal_fusion",
        dicom_loader=_loader,
    )
    ws_no_pt._adapters.pop("pytorch_3d_cnn", None)
    ws_no_pt._adapters.pop("pytorch_3d_cnn_ckpt_05", None)
    res_mr = ws_no_pt.load_dicom_directory("/fake/mr", case_id="MR_01", append=False)
    assert ws_no_pt.status_dict()["active_model_key"] == "hu_threshold_blackbox"
    assert res_mr["adapter_switch"]["non_hu_warning"] is True
    assert "hu_threshold_blackbox" in res_mr["adapter_switch"]["reason"]

    # Append mode does NOT silently overwrite active adapter selection.
    ws_append = StudioWorkspace(
        build_demo_session(),
        preset_key="brain_rn_multimodal",
        default_model_key="multimodal_fusion",
        dicom_loader=_loader,
    )
    res_app = ws_append.load_dicom_directory("/fake/mr", case_id="MR_01", append=True)
    assert ws_append.status_dict()["active_model_key"] == "multimodal_fusion"
    assert "adapter_switch" not in res_app


# ---------------------------------------------------------------------------
# UC-005: Distinct built-in comparable PyTorch checkpoint pair out of the box
# ---------------------------------------------------------------------------


def test_uc005_builtin_comparable_checkpoint_pair_works_live() -> None:
    pytest.importorskip("torch")
    ws = StudioWorkspace(build_demo_session(), preset_key="rt_demo")
    status = ws.status_dict()
    by_key = {m["key"]: m for m in status["available_models"]}
    assert "pytorch_3d_cnn" in by_key
    assert "pytorch_3d_cnn_ckpt_05" in by_key
    assert by_key["pytorch_3d_cnn_ckpt_05"]["is_demo_adapter"] is True
    assert by_key["pytorch_3d_cnn_ckpt_05"]["weights_status"] == "synthetic_untrained"

    cmp_res = ws.compare_adapters("pytorch_3d_cnn", "pytorch_3d_cnn_ckpt_05")
    assert cmp_res["model_a_key"] == "pytorch_3d_cnn"
    assert cmp_res["model_b_key"] == "pytorch_3d_cnn_ckpt_05"
    assert cmp_res["prediction_max_abs_diff"] > 0.0
    assert cmp_res["target_delta"] is not None
    assert abs(float(cmp_res["target_delta"])) > 0.0
    assert len(cmp_res["layer_cka"]) >= 1


# ---------------------------------------------------------------------------
# UC-023: rt_demo empirical ECE confirms high miscalibration threshold
# ---------------------------------------------------------------------------


def test_uc023_rt_demo_empirical_ece_exceeds_miscalibration_threshold() -> None:
    an = build_demo_session().analytics_payload()
    assert an["classification"]["probabilities_calibrated"] is True
    assert an["calibration"]["expected_calibration_error"] >= 0.10
    assert an["calibration"]["expected_calibration_error"] == pytest.approx(0.25, abs=1e-3)


# ---------------------------------------------------------------------------
# UI-011..UI-016 & UC-023 static HTML/CSS/JS contracts
# ---------------------------------------------------------------------------


def test_m04_studio_html_remediation_contracts() -> None:
    html = (
        resources.files("pynumbra.studio")
        .joinpath("_static/index.html")
        .read_text(encoding="utf-8")
    )

    # UC-023 / UI-014: never render an unqualified green CALIBRATED pill
    assert ">CALIBRATED<" not in html
    assert "PROBABILITY SCALE (UNVERIFIED)" in html
    assert "MISCALIBRATED (ECE=" in html
    assert "expected_calibration_error" in html

    # UI-011: incompatible-case controls disabled, cls head unavailable, one-click switch CTA
    assert "const isCompatible = exp.compatible_with_case !== false;" in html
    assert "occBtnEl.disabled = !isCompatible;" in html
    assert "btn-exp-switch-compat" in html
    assert 'aria-disabled="true"' in html
    assert "drawNeutralUnavailableCanvas" in html

    # UI-012 / UC-005: preset-tracked resets, preloaded/mismatch notices, stale body cleared
    assert "lastCmpPresetKey" in html
    assert "Preloaded session comparison — click Compare Adapters to run selected pair." in html
    assert "PRECOMPUTED DEMO COMPARISON" in html
    assert "LIVE COMPARISON" in html
    assert "Comparison Unavailable (HTTP" in html
    assert "Self-comparison warning:" in html
    assert "grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) auto;" in html

    # UI-013: Tab 1 & Tab 2 adapter compatibility banners + load-dicom switch handling
    assert 'id="workspace-adapter-banner"' in html
    assert 'id="viewer-adapter-banner"' in html
    assert "loadRes.adapter_switch" in html
    assert "renderAdapterCompatibilityBanners" in html

    # UI-015: human-readable METRIC_LABELS map, consistent Sort labels, nowrap spacing
    assert "const METRIC_LABELS =" in html
    assert "function metricDisplayLabel(" in html
    assert 'recurrence_prob: "P(Recurrence)"' in html
    assert "metricDisplayLabel(k)" in html
    assert "metricDisplayLabel(mk)" in html
    assert "Worst Dice First (Triage)" not in html
    assert "spacing-cell" in html
    assert "row-actions" in html

    # UI-016: nowrap banner CTA, 2x2 fmap-grid-4, 2-row wrapped 8-node graph + overflow fade cue
    assert re.search(r"#btn-banner-load-real\s*\{[^}]*white-space:\s*nowrap", html)
    assert re.search(r"#btn-banner-load-real\s*\{[^}]*flex-shrink:\s*0", html)
    assert ".fmap-grid.fmap-grid-4" in html
    assert "const wrapFlow = nodes.length > 5;" in html
    assert "svg-scroll-shell.has-overflow::after" in html
    assert "updateSvgOverflowCue" in html

    # CA-001: selectCase calls renderAdapterCompatibilityBanners; refreshSessionViews runs after
    m_sel = re.search(r"async function selectCase\(caseId\)\s*\{.*?\n    \}", html, re.S)
    assert m_sel is not None
    assert "renderAdapterCompatibilityBanners();" in m_sel.group(0)
    assert (
        "if (targetCid) await selectCase(targetCid);\n        renderAdapterCompatibilityBanners();"
        in html
    )

    # CA-002: stale live comparison wording distinct from preloaded comparison wording
    assert "STALE LIVE COMPARISON" in html
    assert (
        "Displayed live comparison does not match current selectors — "
        "click Compare Adapters to run selected pair." in html
    )

    # CA-003: Tab 3 switch CTA passes #exp-delta-summary as detailEl
    assert 'document.getElementById("exp-delta-summary")' in html


def test_ur003_load_dicom_no_fallback_warning_branch() -> None:
    """When only a fusion adapter is registered, loading MR emits no-fallback warning."""
    pytest.importorskip("torch")
    mr_sess = _make_single_modality_session("MR_ONLY_01", "mr", "mr")

    def _loader(
        path: str,
        ct_series: str | None,
        rtstruct_series: str | None,
        rtdose_series: str | None,
        case_id: str,
        recursive: bool,
        seg_series: str | None = None,
        /,
    ) -> StudioSession:
        _ = (path, ct_series, rtstruct_series, rtdose_series, case_id, recursive, seg_series)
        return mr_sess

    ws = StudioWorkspace(
        build_demo_session(),
        preset_key="brain_rn_multimodal",
        default_model_key="multimodal_fusion",
        dicom_loader=_loader,
    )
    for key in list(ws._adapters):
        if key != "multimodal_fusion":
            ws._adapters.pop(key)

    res = ws.load_dicom_directory("/fake/mr", case_id="MR_ONLY_01", append=False)
    assert ws.status_dict()["active_model_key"] == "multimodal_fusion"
    assert "adapter_switch" not in res
    assert "adapter_compatibility_warning" in res
    assert "no compatible" in res["adapter_compatibility_warning"].lower()
    assert any(f["code"] == "adapter_incompatible_no_fallback" for f in res["findings"])


def test_ca001_ca002_ca003_studio_js_behavior_via_node() -> None:
    """Execute actual Studio JS helpers in Node to verify CA-001, CA-002, and CA-003."""
    if shutil.which("node") is None:
        pytest.skip("node runtime not available")

    html = (
        resources.files("pynumbra.studio")
        .joinpath("_static/index.html")
        .read_text(encoding="utf-8")
    )

    def _extract(pattern: str, name: str) -> str:
        m = re.search(pattern, html, re.S)
        assert m is not None, f"Could not extract {name} from index.html"
        return m.group(0)

    js_snippets = [
        _extract(r"const _BRAIN_FUSION_BRANCHES = \[.*?\];", "_BRAIN_FUSION_BRANCHES"),
        _extract(
            r"function getCompatibleSingleModalityAdapters\(.*?\n    \}",
            "getCompatibleSingleModalityAdapters",
        ),
        _extract(
            r"function isActiveAdapterCompatibleWithCase\(.*?\n    \}",
            "isActiveAdapterCompatibleWithCase",
        ),
        _extract(
            r"async function switchAdapterAndRefresh\(.*?\n    \}",
            "switchAdapterAndRefresh",
        ),
        _extract(
            r"function renderAdapterCompatibilityBanners\(.*?\n    \}",
            "renderAdapterCompatibilityBanners",
        ),
        _extract(
            r"function _comparisonMatchesSelectors\(.*?\n    \}",
            "_comparisonMatchesSelectors",
        ),
        _extract(
            r"function renderComparisonBody\(.*?\n    \}",
            "renderComparisonBody",
        ),
    ]

    harness = (
        "\n".join(js_snippets)
        + """
const assert = require("assert");
const escMap = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" };
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => escMap[c]);
const fmt = (v, d = 3) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(d) : "—");
const modelDisplayLabel = m => (m ? (m.name || m.key) : "");
const metricGlossaryTitle = k => k;
const _renderFindingsBanners = () => "";

function makeEl(id = "") {
  return {
    id,
    innerHTML: "",
    textContent: "",
    className: "",
    value: "",
    style: {},
    querySelectorAll: () => [],
  };
}
const els = {
  "workspace-adapter-banner": makeEl("workspace-adapter-banner"),
  "viewer-adapter-banner": makeEl("viewer-adapter-banner"),
  "workspace-status-msg": makeEl("workspace-status-msg"),
  "exp-delta-summary": makeEl("exp-delta-summary"),
  "exp-case": makeEl("exp-case"),
  "cmp-model-a": makeEl("cmp-model-a"),
  "cmp-model-b": makeEl("cmp-model-b"),
  "cmp-body": makeEl("cmp-body"),
};
const document = { getElementById: id => els[id] || null };
const toastCalls = [];
function setToast(el, msg, isError = false) {
  toastCalls.push({ id: el?.id, msg, isError });
  if (el) el.textContent = msg;
}
let postJsonImpl = async () => { throw new Error("boom 500"); };
const postJson = (...args) => postJsonImpl(...args);
const refreshSessionViews = async () => {};

const state = {
  wsStatus: {
    active_model_key: "multimodal_fusion",
    available_models: [
      { key: "multimodal_fusion", name: "brain_multimodal_fusion", is_multimodal: true },
      { key: "pytorch_3d_cnn", name: "studio_3d_segnet", is_multimodal: false },
    ],
  },
  overview: {
    is_synthetic_demo: false,
    cases: [
      {
        case_id: "CASE_A",
        modalities_present: { t1c_mri: true },
        available_overlays: {},
      },
      {
        case_id: "CASE_B",
        modalities_present: { mr: true },
        available_overlays: {},
      },
      {
        case_id: "CASE_C_NO_OV",
        modalities_present: { flair_mri: true, rcbv_perfusion: true },
        available_overlays: {},
      },
      {
        case_id: "CASE_D_WITH_OV",
        modalities_present: { flair_mri: true },
        available_overlays: { flair_mri: { label: "FLAIR" } },
      },
    ],
  },
  activeCase: "CASE_B",
  lastAdapterSwitch: null,
  lastComparison: null,
};

// CA-001: overlay requirement mirrors workspace._brain_branch_availability
assert.strictEqual(isActiveAdapterCompatibleWithCase(state.overview.cases[0]), true);
assert.strictEqual(isActiveAdapterCompatibleWithCase(state.overview.cases[1]), false);
assert.strictEqual(isActiveAdapterCompatibleWithCase(state.overview.cases[2]), false);
assert.strictEqual(isActiveAdapterCompatibleWithCase(state.overview.cases[3]), true);

// CA-001: string state.activeCase="CASE_B" drives banner instead of cases[0]="CASE_A"
renderAdapterCompatibilityBanners();
assert.strictEqual(els["workspace-adapter-banner"].style.display, "flex");
assert.ok(els["workspace-adapter-banner"].innerHTML.includes("CASE_B"));
assert.strictEqual(els["viewer-adapter-banner"].style.display, "flex");
assert.ok(els["viewer-adapter-banner"].innerHTML.includes("CASE_B"));

// Switching activeCase back to compatible CASE_A hides the banners
state.activeCase = "CASE_A";
renderAdapterCompatibilityBanners();
assert.strictEqual(els["workspace-adapter-banner"].style.display, "none");
assert.strictEqual(els["viewer-adapter-banner"].style.display, "none");

// Switching activeCase to CASE_C_NO_OV (flair_mri without overlay array) shows incompatible banner
state.activeCase = "CASE_C_NO_OV";
renderAdapterCompatibilityBanners();
assert.strictEqual(els["viewer-adapter-banner"].style.display, "flex");
assert.ok(els["viewer-adapter-banner"].innerHTML.includes("CASE_C_NO_OV"));

// CA-002: distinguish stale live comparison from preloaded comparison
const cmp = {
  model_a_key: "model_x",
  model_b_key: "model_y",
  model_a_name: "Model X",
  model_b_name: "Model Y",
  output_name: "seg",
  case_id: "CASE_A",
  prediction_max_abs_diff: 0.1,
  prediction_mean_abs_diff: 0.02,
  prediction_dice: 0.9,
  target_delta: 0.01,
  layer_cka: {},
};
els["cmp-model-a"].value = "pytorch_3d_cnn";
els["cmp-model-b"].value = "multimodal_fusion";

renderComparisonBody(cmp, { isLive: true });
assert.ok(els["cmp-body"].innerHTML.includes("STALE LIVE COMPARISON"));
assert.ok(
  els["cmp-body"].innerHTML.includes(
    "Displayed live comparison does not match current selectors"
  )
);
assert.ok(!els["cmp-body"].innerHTML.includes("Preloaded session comparison"));

renderComparisonBody(cmp, { isLive: false });
assert.ok(els["cmp-body"].innerHTML.includes("PRELOADED SESSION ARTIFACT"));
assert.ok(
  els["cmp-body"].innerHTML.includes(
    "Preloaded session comparison — click Compare Adapters to run selected pair."
  )
);

// CA-003: switchAdapterAndRefresh failure writes to Tab 3 detail element too
(async () => {
  await switchAdapterAndRefresh(
    "pytorch_3d_cnn",
    "CASE_B",
    null,
    els["exp-delta-summary"]
  );
  assert.ok(els["workspace-status-msg"].textContent.includes("boom 500"));
  assert.ok(els["exp-delta-summary"].textContent.includes("boom 500"));
  assert.strictEqual(toastCalls[toastCalls.length - 1].isError, true);
  console.log("CA-001/002/003 JS regression tests OK");
})().catch(err => {
  console.error(err);
  process.exit(1);
});
"""
    )

    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(harness)
        js_path = Path(tf.name)
    try:
        proc = subprocess.run(
            ["node", str(js_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        assert proc.returncode == 0, f"node failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
        assert "CA-001/002/003 JS regression tests OK" in proc.stdout
    finally:
        js_path.unlink(missing_ok=True)
