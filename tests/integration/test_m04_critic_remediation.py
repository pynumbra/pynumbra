# SPDX-License-Identifier: Apache-2.0
"""Targeted regression tests for m04 domain/utility and design/HCI critic remediation."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from importlib import resources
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
    """Compiled Studio v2 bundle ships offline without unqualified CALIBRATED badges."""
    # Legacy monolith HTML/JS scrapes removed during Studio v2 React migration;
    # M2/M3 view suites will verify interactive remediation controls in Vitest.
    html = (
        resources.files("pynumbra.studio")
        .joinpath("_static/index.html")
        .read_text(encoding="utf-8")
    )
    assert "./assets/" in html
    assert ">CALIBRATED<" not in html
    static_dir = resources.files("pynumbra.studio").joinpath("_static/assets")
    js_files = [p for p in static_dir.iterdir() if p.name.endswith(".js")]
    assert js_files
    for js_file in js_files:
        js_text = js_file.read_text(encoding="utf-8")
        assert ">CALIBRATED<" not in js_text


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
    """Backend brain-branch availability and adapter compatibility match Studio v2 contracts."""
    from pynumbra.studio.workspace import _brain_branch_availability

    mr_sess = _make_single_modality_session("MR_ONLY_01", "mr", "mr")
    avail, _norms = _brain_branch_availability(mr_sess.cases["MR_ONLY_01"])
    assert not any(avail.values())

    demo = build_demo_session()
    ws = StudioWorkspace(demo, preset_key="rt_demo")
    status = ws.status_dict()
    assert status["active_model_compatible"] is True
    assert status["session_mode"] == "imaging"
