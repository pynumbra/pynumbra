# SPDX-License-Identifier: Apache-2.0
"""Integration tests for PyNumbra Studio session serialization, HTTP routes, and CLI."""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pynumbra import (
    StudioSession,
    StudioWorkspace,
    build_brain_multimodal_session,
    build_demo_session,
    create_studio_server,
)
from pynumbra.cli.main import (
    _export_case_for_slicer_from_studio,
    _load_dicom_for_studio,
    _scan_dicom_for_studio,
    main,
)


def _http_get(url: str) -> tuple[int, str, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return int(resp.status), str(resp.headers.get("Content-Type", "")), resp.read()
    except urllib.error.HTTPError as err:
        try:
            return int(err.code), str(err.headers.get("Content-Type", "")), err.read()
        finally:
            err.close()


def _http_post(url: str, payload: dict[str, Any]) -> tuple[int, str, bytes]:
    return _http_post_raw(url, json.dumps(payload).encode("utf-8"))


def _http_post_raw(url: str, data: bytes) -> tuple[int, str, bytes]:
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return int(resp.status), str(resp.headers.get("Content-Type", "")), resp.read()
    except urllib.error.HTTPError as err:
        try:
            return int(err.code), str(err.headers.get("Content-Type", "")), err.read()
        finally:
            err.close()


def test_studio_demo_session_save_and_load_roundtrip(tmp_path: Path) -> None:
    """Demo session persists cleanly to disk and reloads with exact array & summary parity."""
    session = build_demo_session()
    assert "DEMO_01" in session.cases
    overview = session.overview_dict()
    assert overview["n_cases"] == 6
    assert overview["has_analytics"] is True
    assert overview["has_interventions"] is True
    assert overview["has_discovery"] is True
    assert overview["has_nlp"] is True
    cohort = session.cohort_payload()
    assert cohort is not None
    assert cohort["n_included_cases"] == 6
    assert len(session.manifests_payload()) == 1
    assert set(session.cases["DEMO_01"].overlays) == {"attribution", "dose", "uncertainty"}

    if importlib.util.find_spec("torch") is not None:
        assert session.graph_payload() is not None
        assert session.channels_payload()["diagnostics"] is not None
        assert session.channels_payload()["ablation"] is not None
        assert session.comparison_payload() is not None

    saved_path = session.save(tmp_path)
    assert saved_path == tmp_path / "session.json"
    assert saved_path.exists()

    reloaded = StudioSession.load(tmp_path)
    assert reloaded.overview_dict() == session.overview_dict()
    assert reloaded.cohort_payload() == session.cohort_payload()
    assert reloaded.analytics_payload() == session.analytics_payload()
    assert reloaded.interventions_payload() == session.interventions_payload()
    assert reloaded.discovery_payload() == session.discovery_payload()
    assert reloaded.nlp_payload() == session.nlp_payload()
    assert reloaded.manifests_payload() == session.manifests_payload()

    for ov_key in ("dose", "uncertainty", "attribution"):
        orig_slice = session.slice_payload("DEMO_01", plane="axial", index=4, overlay_key=ov_key)
        load_slice = reloaded.slice_payload("DEMO_01", plane="axial", index=4, overlay_key=ov_key)
        assert orig_slice["overlay_key"] == ov_key
        assert orig_slice["height"] == load_slice["height"]
        assert orig_slice["width"] == load_slice["width"]
        assert np.allclose(orig_slice["image"], load_slice["image"])
        assert np.allclose(orig_slice["overlay_map"], load_slice["overlay_map"])

    vox = reloaded.voxel_payload("DEMO_01", s=4, r=10, c=10)
    assert vox["voxel_index"] == [4, 10, 10]
    assert vox["coordinate_system"] == "LPS"
    assert set(vox["overlays"]) == {"attribution", "dose", "uncertainty"}

    # overlay_key="none" skips overlay extraction & repeated calls hit _bounds_cache
    no_ov_1 = reloaded.slice_payload("DEMO_01", plane="axial", index=4, overlay_key="none")
    no_ov_2 = reloaded.slice_payload("DEMO_01", plane="axial", index=5, overlay_key="none")
    assert no_ov_1["overlay_key"] is None
    assert no_ov_1["overlay_map"] is None
    assert no_ov_1["volume_min"] == no_ov_2["volume_min"]
    assert no_ov_1["volume_max"] == no_ov_2["volume_max"]


def test_studio_http_server_routes_and_error_handling() -> None:
    """Read-only HTTP server serves UI, API endpoints, 3-view slices, and clean 400/404 errors."""
    session = build_demo_session()
    server = create_studio_server(session, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"
        status, ctype, html = _http_get(f"{base}/")
        assert status == 200
        assert "text/html" in ctype
        assert b"PyNumbra Studio" in html

        for route in (
            "/api/health",
            "/api/overview",
            "/api/cohort",
            "/api/graph",
            "/api/channels",
            "/api/comparison",
            "/api/analytics",
            "/api/interventions",
            "/api/discovery",
            "/api/nlp",
            "/api/manifests",
            "/api/export/session.json",
        ):
            st, ct, body = _http_get(f"{base}{route}")
            assert st == 200
            assert "application/json" in ct
            json.loads(body.decode("utf-8"))

        for plane in ("axial", "coronal", "sagittal"):
            st, _, body = _http_get(
                f"{base}/api/cases/DEMO_01/slice?plane={plane}&index=4&overlay=uncertainty"
            )
            assert st == 200
            payload: dict[str, Any] = json.loads(body.decode("utf-8"))
            assert payload["plane"] == plane
            assert payload["index"] == 4
            assert payload["overlay_key"] == "uncertainty"
            assert payload["height"] > 0
            assert payload["width"] > 0

        st_vox, _, body_vox = _http_get(f"{base}/api/cases/DEMO_01/voxel?s=4&r=10&c=10")
        assert st_vox == 200
        vx = json.loads(body_vox.decode("utf-8"))
        assert vx["voxel_index"] == [4, 10, 10]
        assert len(vx["lps_mm"]) == 3

        st_vox_bad, _, _ = _http_get(f"{base}/api/cases/DEMO_01/voxel?s=999&r=0&c=0")
        assert st_vox_bad == 400

        st_missing, _, _ = _http_get(f"{base}/api/cases/UNKNOWN_CASE/slice?plane=axial&index=0")
        assert st_missing == 404

        st_bad_plane, _, _ = _http_get(f"{base}/api/cases/DEMO_01/slice?plane=oblique&index=0")
        assert st_bad_plane == 400

        st_bad_ov, _, _ = _http_get(f"{base}/api/cases/DEMO_01/slice?plane=axial&overlay=missing")
        assert st_bad_ov == 400

        st_unknown, _, _ = _http_get(f"{base}/api/does-not-exist")
        assert st_unknown == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_studio_cli_export_demo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI ``pynumbra studio --export-demo`` exports a valid session without serving."""
    out_dir = tmp_path / "demo_bundle"
    rc = main(["studio", "--export-demo", str(out_dir)])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "Exported PyNumbra Studio session" in captured
    assert (out_dir / "session.json").exists()
    reloaded = StudioSession.load(out_dir)
    assert len(reloaded.cases) == 6


def test_studio_cli_dicom_dir_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI ``pynumbra studio --dicom-dir`` loads CT geometry and exports a valid session."""
    from pynumbra.imaging import SyntheticCTSpec, write_synthetic_ct_series

    ct_dir = tmp_path / "ct_in"
    out_dir = tmp_path / "dicom_session"
    write_synthetic_ct_series(ct_dir, spec=SyntheticCTSpec(shape=(6, 16, 16)))

    rc = main(
        [
            "studio",
            "--dicom-dir",
            str(ct_dir),
            "--case-id",
            "SYNTH_CT_01",
            "--export-demo",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert "Exported PyNumbra Studio session" in capsys.readouterr().out
    reloaded = StudioSession.load(out_dir)
    assert "SYNTH_CT_01" in reloaded.cases
    assert reloaded.overview_dict()["n_case_manifests"] == 1
    assert reloaded.cases["SYNTH_CT_01"].image.geometry.shape == (6, 16, 16)


def test_studio_anisotropic_mpr_aspect_and_ui_schema_parity() -> None:
    """Thin-slice anisotropic volumes keep full slice resolution and exact HTML/JSON keys."""
    from importlib import resources

    from pynumbra import SpatialGeometry, SpatialImage, StudioCaseBundle

    # Mimic (75, 512, 512) CT with spacing (3.0, 0.977, 0.977) mm
    aff = np.diag([3.0, 1.0, 1.0, 1.0])
    aff[:3, :3] = np.array(
        [
            [0.0, 0.0, 0.977],
            [0.0, 0.977, 0.0],
            [3.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    geom = SpatialGeometry(shape=(75, 512, 512), affine=aff, coordinate_system="LPS")
    vol = SpatialImage(
        array=np.zeros((75, 512, 512), dtype=np.float32),
        geometry=geom,
        intensity_unit="HU",
    )
    sess = StudioSession(
        title="Anisotropic MPR Probe",
        cases={"CT_ANISO": StudioCaseBundle(case_id="CT_ANISO", image=vol)},
    )

    cor = sess.slice_payload("CT_ANISO", plane="coronal", index=256)
    assert cor["stride_r"] == 1
    assert cor["stride_c"] == 2
    assert cor["height"] == 75
    assert cor["width"] == 256
    assert cor["pixel_aspect"] == pytest.approx(3.0 / (0.977 * 2.0))
    assert cor["physical_height_mm"] == pytest.approx(75 * 3.0, abs=0.2)
    assert cor["physical_width_mm"] == pytest.approx(512 * 0.977, abs=0.5)
    assert cor["flip_vertical"] is True

    # Schema-contract parity check between demo backend payloads and static UI JS keys
    demo = build_demo_session()
    dose_eval = demo.analytics_payload()["dose_evaluation"]
    assert "dvh_score_gy" in dose_eval
    cluster0 = demo.discovery_payload()["failure_discovery"]["clusters"][0]
    assert "mean_error" in cluster0
    assert "median_error" in cluster0
    entry0 = demo.interventions_payload()["modality_ablation"]["entries"][0]
    assert "delta" in entry0

    html = resources.files("pynumbra.studio").joinpath("_static/index.html").read_text("utf-8")
    assert "PyNumbra Studio" in html
    assert "./assets/" in html
    assert demo.cases["DEMO_01"].image.geometry.shape == (20, 64, 64)


def test_studio_workspace_presets_dicom_upload_and_neural_explorer(tmp_path: Path) -> None:
    """StudioWorkspace supports zero-flag DICOM scan/load, presets, 422 errors, and Explorer."""
    from pynumbra.imaging import SyntheticCTSpec, write_synthetic_ct_series

    ct_dir = tmp_path / "ct_study"
    write_synthetic_ct_series(ct_dir, spec=SyntheticCTSpec(shape=(6, 16, 16)))

    brain = build_brain_multimodal_session()
    assert "BRAIN_01" in brain.cases
    assert brain.cases["BRAIN_01"].image.geometry.shape == (20, 64, 64)

    browse_root = tmp_path / "browse_root"
    sub_session = browse_root / "saved_sub"
    sub_session.mkdir(parents=True)
    (sub_session / "session.json").write_text("{}", encoding="utf-8")
    (browse_root / "note.txt").write_text("x", encoding="utf-8")
    (browse_root / ".hidden").mkdir()

    ws = StudioWorkspace(
        build_demo_session(),
        preset_key="rt_demo",
        dicom_scanner=_scan_dicom_for_studio,
        dicom_loader=_load_dicom_for_studio,
    )
    server = create_studio_server(ws, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"

        code, _, raw = _http_get(f"{base}/api/workspace/status")
        assert code == 200
        status = json.loads(raw.decode("utf-8"))
        assert status["preset_key"] == "rt_demo"
        assert status["can_scan_dicom"] is True
        has_torch = bool(status["has_torch"])

        # Local directory browser route (default cwd, folder with session.json, file->parent, 400)
        code, _, raw = _http_get(f"{base}/api/workspace/browse")
        assert code == 200
        b_cwd = json.loads(raw.decode("utf-8"))
        assert Path(b_cwd["current_path"]).is_dir()
        assert len(b_cwd["bookmarks"]) >= 1

        code, _, raw = _http_get(
            f"{base}/api/workspace/browse?path={urllib.parse.quote(str(browse_root))}"
        )
        assert code == 200
        b_sub = json.loads(raw.decode("utf-8"))
        assert b_sub["n_files_here"] == 1
        assert [e["name"] for e in b_sub["entries"]] == ["saved_sub"]
        assert b_sub["entries"][0]["has_session_json"] is True

        code, _, raw = _http_get(
            f"{base}/api/workspace/browse?path={urllib.parse.quote(str(browse_root / 'note.txt'))}"
        )
        assert code == 200
        assert json.loads(raw.decode("utf-8"))["current_path"] == str(browse_root.resolve())

        code, _, _ = _http_get(
            f"{base}/api/workspace/browse?path={urllib.parse.quote(str(browse_root / 'missing'))}"
        )
        assert code == 400

        # Switch to Brain SRS Recurrence vs. Necrosis preset
        code, _, raw = _http_post(f"{base}/api/workspace/preset", {"preset": "brain_rn_multimodal"})
        assert code == 200
        assert json.loads(raw.decode("utf-8"))["preset_key"] == "brain_rn_multimodal"

        code, _, raw = _http_get(f"{base}/api/overview")
        assert code == 200
        ov_cases = [c["case_id"] for c in json.loads(raw.decode("utf-8"))["cases"]]
        assert "BRAIN_01" in ov_cases

        # Black-box adapter -> occlusion succeeds (200), layer hooks reject (422)
        code, _, raw = _http_post(
            f"{base}/api/workspace/run-model",
            {"model_key": "hu_threshold_blackbox", "case_id": "BRAIN_01"},
        )
        assert code == 200
        assert json.loads(raw.decode("utf-8"))["model_key"] == "hu_threshold_blackbox"

        code, _, raw = _http_post(
            f"{base}/api/explorer/occlude",
            {"case_id": "BRAIN_01", "s": 3, "r": 16, "c": 16, "radius": 3, "fill_value": -1000.0},
        )
        assert code == 200
        occ_payload = json.loads(raw.decode("utf-8"))
        assert "diff_slice" in occ_payload
        assert "baseline_prob_slice" in occ_payload

        code, _, raw = _http_get(f"{base}/api/explorer/layer?case_id=BRAIN_01&layer=enc1&slice=3")
        assert code == 422
        assert "does not support" in json.loads(raw.decode("utf-8"))["error"].lower()

        # Scan & load a local CT folder through Tab 1 HTTP endpoints (no CLI flags)
        code, _, raw = _http_post(
            f"{base}/api/workspace/scan-dicom",
            {"path": str(ct_dir), "recursive": False},
        )
        assert code == 200
        scan = json.loads(raw.decode("utf-8"))
        ct_keys = [s["series_key"] for s in scan["series"] if s["modality"] == "CT"]
        assert len(ct_keys) == 1

        code, _, raw = _http_post(
            f"{base}/api/workspace/load-dicom",
            {
                "path": str(ct_dir),
                "ct_series": ct_keys[0],
                "case_id": "UI_CT_01",
                "recursive": False,
            },
        )
        assert code == 200
        loaded_ov = json.loads(raw.decode("utf-8"))
        assert [c["case_id"] for c in loaded_ov["cases"]] == ["UI_CT_01"]

        # Save & reload Studio session via HTTP POST
        saved_dir = tmp_path / "ui_saved_session"
        code, _, raw = _http_post(f"{base}/api/workspace/save-session", {"path": str(saved_dir)})
        assert code == 200
        assert (saved_dir / "session.json").is_file()

        code, _, raw = _http_post(f"{base}/api/workspace/load-session", {"path": str(saved_dir)})
        assert code == 200
        reloaded_ov = json.loads(raw.decode("utf-8"))
        assert [c["case_id"] for c in reloaded_ov["cases"]] == ["UI_CT_01"]

        # Error checks: unknown preset (400) and unknown POST route (404)
        code, _, _ = _http_post(f"{base}/api/workspace/preset", {"preset": "nonexistent"})
        assert code == 400
        code, _, _ = _http_post(f"{base}/api/workspace/does-not-exist", {})
        assert code == 404

        if has_torch:
            code, _, _ = _http_post(
                f"{base}/api/workspace/preset", {"preset": "brain_rn_multimodal"}
            )
            assert code == 200

            code, _, raw = _http_get(f"{base}/api/explorer/overview?case_id=BRAIN_01")
            assert code == 200
            ex_ov = json.loads(raw.decode("utf-8"))
            assert len(ex_ov["layers"]) >= 3

            code, _, raw = _http_get(
                f"{base}/api/explorer/layer?case_id=BRAIN_01&layer=fusion_conv&slice=6"
            )
            assert code == 200
            layer_data = json.loads(raw.decode("utf-8"))
            assert len(layer_data["channels"]) > 0

            code, _, raw = _http_post(
                f"{base}/api/explorer/ablate-channels",
                {
                    "case_id": "BRAIN_01",
                    "layer_name": "fusion_conv",
                    "channels": [0],
                    "mode": "zero",
                    "slice": 6,
                },
            )
            assert code == 200
            abl_data = json.loads(raw.decode("utf-8"))
            assert "delta_vs_control" in abl_data
            assert "diff_slice" in abl_data

            code, _, raw = _http_post(
                f"{base}/api/explorer/multimodal-probe",
                {
                    "case_id": "BRAIN_01",
                    "active_modalities": {
                        "t1c_mri": True,
                        "flair_mri": True,
                        "rcbv_perfusion": False,
                        "clinical_history": True,
                    },
                },
            )
            assert code == 200
            mm_data = json.loads(raw.decode("utf-8"))
            assert mm_data["branch_norms"]["rcbv_perfusion"] == pytest.approx(0.0)
            assert mm_data["fusion_l2_shift"] > 0.0

            # Occlude multimodal numpy stack, inspect 2D cls_fc layer, then switch back to rt_demo
            code, _, raw = _http_post(
                f"{base}/api/explorer/occlude",
                {
                    "case_id": "BRAIN_01",
                    "s": 6,
                    "r": 16,
                    "c": 16,
                    "radius": 2,
                    "fill_value": 0.0,
                },
            )
            assert code == 200
            assert "diff_slice" in json.loads(raw.decode("utf-8"))

            code, _, raw = _http_get(
                f"{base}/api/explorer/layer?case_id=BRAIN_01&layer=t1c_enc&slice=6"
            )
            assert code == 200
            assert len(json.loads(raw.decode("utf-8"))["channels"]) > 0
            code, _, _ = _http_get(
                f"{base}/api/explorer/layer?case_id=BRAIN_01&layer=t1c_enc&slice=999"
            )
            assert code == 400

            code, _, raw = _http_post(f"{base}/api/workspace/preset", {"preset": "rt_demo"})
            assert code == 200
            assert json.loads(raw.decode("utf-8"))["active_model_key"] == "pytorch_3d_cnn"

            code, _, raw = _http_post(
                f"{base}/api/explorer/ablate-channels",
                {
                    "case_id": "DEMO_01",
                    "layer_name": "stem",
                    "channels": [0],
                    "mode": "mean",
                    "slice": 4,
                },
            )
            assert code == 200
            assert json.loads(raw.decode("utf-8"))["mode"] == "mean"

            # Single-modality model rejects multimodal branch probing with 422
            code, _, _ = _http_post(
                f"{base}/api/explorer/multimodal-probe",
                {"case_id": "DEMO_01", "active_modalities": {"t1c_mri": True}},
            )
            assert code == 422
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_studio_workspace_error_paths_and_crop_handling() -> None:
    """Validate malformed HTTP bodies, missing DICOM callbacks (422), bounds errors, and crop."""
    from pynumbra import SpatialGeometry, SpatialImage, StudioCaseBundle

    big_geom = SpatialGeometry(
        shape=(28, 128, 128),
        affine=np.diag([2.0, 1.0, 1.0, 1.0]),
        coordinate_system="LPS",
    )
    big_vol = SpatialImage(
        array=np.zeros((28, 128, 128), dtype=np.float32),
        geometry=big_geom,
        intensity_unit="HU",
    )
    big_ref = SpatialImage(
        array=np.ones((28, 128, 128), dtype=np.bool_),
        geometry=big_geom,
        intensity_unit="mask",
    )
    sess = StudioSession(
        title="Large CT Crop Session",
        cases={
            "BIG_01": StudioCaseBundle(
                case_id="BIG_01",
                image=big_vol,
                reference_mask=big_ref,
            )
        },
    )
    ws = StudioWorkspace(sess, preset_key="custom")
    server = create_studio_server(ws, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"

        # No injected DICOM scanner/loader -> 422 CapabilityError
        code, _, _ = _http_post(f"{base}/api/workspace/scan-dicom", {"path": "."})
        assert code == 422
        code, _, _ = _http_post(f"{base}/api/workspace/load-dicom", {"path": "."})
        assert code == 422

        # Malformed / non-object JSON bodies -> 400 Bad Request
        code, _, _ = _http_post_raw(f"{base}/api/workspace/preset", b"{not json")
        assert code == 400
        code, _, _ = _http_post_raw(f"{base}/api/workspace/preset", b"[1, 2, 3]")
        assert code == 400

        # Invalid model key, unknown case, bad occlusion radius -> 400 Bad Request
        code, _, _ = _http_post(f"{base}/api/workspace/run-model", {"model_key": "nope"})
        assert code == 400
        code, _, _ = _http_get(f"{base}/api/explorer/overview?case_id=MISSING")
        assert code == 400
        code, _, _ = _http_post(
            f"{base}/api/explorer/occlude",
            {"case_id": "BIG_01", "s": 5, "r": 5, "c": 5, "radius": 99},
        )
        assert code == 400

        # Auto-crop on > _MAX_LIVE_VOXELS triggers was_cropped=True cleanly
        code, _, raw = _http_get(f"{base}/api/explorer/overview?case_id=BIG_01")
        assert code == 200
        ov = json.loads(raw.decode("utf-8"))
        assert ov["was_cropped"] is True
        assert ov["crop_shape"] == [16, 64, 64]

        code, _, raw = _http_post(
            f"{base}/api/explorer/occlude",
            {"case_id": "BIG_01", "s": 5, "r": 5, "c": 5, "radius": 3, "fill_value": -1000.0},
        )
        assert code == 200
        assert json.loads(raw.decode("utf-8"))["center"] == [5, 5, 5]

        # Out-of-bounds crop-space coordinates clamp cleanly to [0, crop_shape[i] - 1]
        code, _, raw = _http_post(
            f"{base}/api/explorer/occlude",
            {"case_id": "BIG_01", "s": 99, "r": 200, "c": -5, "radius": 3, "fill_value": -1000.0},
        )
        assert code == 200
        assert json.loads(raw.decode("utf-8"))["center"] == [15, 63, 0]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_studio_loads_mr_study_and_omits_mismatched_for_rtdose(tmp_path: Path) -> None:
    """Studio loads MR/RTSTRUCT studies cleanly and warns rather than misaligning mismatched FoR."""
    import pydicom
    from pydicom.dataset import FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import UID, ImplicitVRLittleEndian, generate_uid

    from pynumbra.cli.main import _assemble_dicom_studio_session
    from pynumbra.errors import UnsupportedInputError
    from pynumbra.imaging import SyntheticCTSpec, write_synthetic_ct_series

    ct_tmp = tmp_path / "ct_seed"
    write_synthetic_ct_series(ct_tmp, spec=SyntheticCTSpec(shape=(4, 16, 16)))

    mr_dir = tmp_path / "mr_rt_study"
    mr_dir.mkdir()
    mr_series_uid = generate_uid(None)
    for_mr = generate_uid(None)
    sop_uids: list[str] = []
    slice_z: list[float] = []
    for idx, src_path in enumerate(sorted(ct_tmp.glob("*.dcm"))):
        ds = pydicom.dcmread(src_path)
        ds.Modality = "MR"
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
        ds.SeriesInstanceUID = mr_series_uid
        ds.FrameOfReferenceUID = for_mr
        ds.SOPInstanceUID = generate_uid(None)
        ds.file_meta.MediaStorageSOPClassUID = UID("1.2.840.10008.5.1.4.1.1.4")
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        if "RescaleSlope" in ds:
            del ds.RescaleSlope
        if "RescaleIntercept" in ds:
            del ds.RescaleIntercept
        ds.EchoTime = "12.0"
        ds.RepetitionTime = "450.0"
        sop_uids.append(str(ds.SOPInstanceUID))
        slice_z.append(float(ds.ImagePositionPatient[2]))
        ds.save_as(mr_dir / f"mr_{idx:02d}.dcm", enforce_file_format=True)

    # Matching-FoR RTSTRUCT with *Skull first and TV second (ROI heuristic prefers TV)
    rt_ds = pydicom.Dataset()
    rt_ds.file_meta = FileMetaDataset()
    rt_ds.file_meta.MediaStorageSOPClassUID = UID("1.2.840.10008.5.1.4.1.1.481.3")
    rt_ds.file_meta.MediaStorageSOPInstanceUID = generate_uid(None)
    rt_ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
    rt_ds.SOPClassUID = rt_ds.file_meta.MediaStorageSOPClassUID
    rt_ds.SOPInstanceUID = rt_ds.file_meta.MediaStorageSOPInstanceUID
    rt_ds.Modality = "RTSTRUCT"
    rt_ds.SeriesInstanceUID = generate_uid(None)
    rt_ds.StudyInstanceUID = pydicom.dcmread(mr_dir / "mr_00.dcm").StudyInstanceUID
    rt_ds.ReferencedFrameOfReferenceSequence = Sequence()
    fref = pydicom.Dataset()
    fref.FrameOfReferenceUID = for_mr
    rt_ds.ReferencedFrameOfReferenceSequence.append(fref)

    roi_seq = Sequence()
    rc_seq = Sequence()
    for roi_num, name in ((1, "*Skull"), (2, "TV")):
        r_item = pydicom.Dataset()
        r_item.ROINumber = roi_num
        r_item.ROIName = name
        r_item.ReferencedFrameOfReferenceUID = for_mr
        roi_seq.append(r_item)

        rc_item = pydicom.Dataset()
        rc_item.ReferencedROINumber = roi_num
        c_seq = Sequence()
        z0 = slice_z[1]
        contour = pydicom.Dataset()
        contour.ContourGeometricType = "CLOSED_PLANAR"
        contour.NumberOfContourPoints = 4
        contour.ContourData = [4.0, 4.0, z0, 10.0, 4.0, z0, 10.0, 10.0, z0, 4.0, 10.0, z0]
        c_seq.append(contour)
        rc_item.ContourSequence = c_seq
        rc_seq.append(rc_item)
    rt_ds.StructureSetROISequence = roi_seq
    rt_ds.ROIContourSequence = rc_seq
    rt_ds.save_as(mr_dir / "rtstruct.dcm", enforce_file_format=True)

    # Mismatched-FoR RTDOSE -> must be omitted with warning instead of silently misaligning
    dose_ds = pydicom.Dataset()
    dose_ds.file_meta = FileMetaDataset()
    dose_ds.file_meta.MediaStorageSOPClassUID = UID("1.2.840.10008.5.1.4.1.1.481.2")
    dose_ds.file_meta.MediaStorageSOPInstanceUID = generate_uid(None)
    dose_ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
    dose_ds.SOPClassUID = dose_ds.file_meta.MediaStorageSOPClassUID
    dose_ds.SOPInstanceUID = dose_ds.file_meta.MediaStorageSOPInstanceUID
    dose_ds.Modality = "RTDOSE"
    dose_ds.SeriesInstanceUID = generate_uid(None)
    dose_ds.StudyInstanceUID = rt_ds.StudyInstanceUID
    dose_ds.FrameOfReferenceUID = generate_uid(None)
    dose_ds.Rows = 8
    dose_ds.Columns = 8
    dose_ds.NumberOfFrames = 2
    dose_ds.PixelSpacing = [2.0, 2.0]
    dose_ds.ImagePositionPatient = [0.0, 0.0, 0.0]
    dose_ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    dose_ds.GridFrameOffsetVector = [0.0, 2.0]
    dose_ds.BitsAllocated = 16
    dose_ds.BitsStored = 16
    dose_ds.HighBit = 15
    dose_ds.PixelRepresentation = 0
    dose_ds.SamplesPerPixel = 1
    dose_ds.PhotometricInterpretation = "MONOCHROME2"
    dose_ds.DoseUnits = "GY"
    dose_ds.DoseType = "PHYSICAL"
    dose_ds.DoseSummationType = "PLAN"
    dose_ds.DoseGridScaling = 0.01
    dose_ds.PixelData = np.ones((2, 8, 8), dtype=np.uint16).tobytes()
    dose_ds.save_as(mr_dir / "rtdose.dcm", enforce_file_format=True)

    sess = _assemble_dicom_studio_session(mr_dir, case_id="VESTIB_MR_01")
    assert sess.cases["VESTIB_MR_01"].image.intensity_unit == "MR_signal"
    assert sess.cases["VESTIB_MR_01"].modalities_present["mr"] is True
    assert sess.cases["VESTIB_MR_01"].modalities_present["rtdose"] is False
    assert "Omitted RTDOSE" in sess.cases["VESTIB_MR_01"].notes
    assert any(f.code == "rtdose_frame_of_reference_mismatch" for f in sess.manifests[0].findings)

    # RTSTRUCT-only directory raises UnsupportedInputError cleanly
    rt_only = tmp_path / "rt_only"
    rt_only.mkdir()
    rt_ds.save_as(rt_only / "rtstruct.dcm", enforce_file_format=True)
    with pytest.raises(UnsupportedInputError, match="CT, MR, or PT"):
        _assemble_dicom_studio_session(rt_only)


def test_studio_html_contract_and_ui_hardening() -> None:
    """Served Studio v2 SPA shell satisfies offline, MIME, and Milestone 1 hardening checks."""
    # Interactive Milestone 1 UI assertions migrated to studio-ui/src/test/*.test.tsx;
    # M2/M3 view suites will accompany their React implementations on this branch.
    session = build_demo_session()
    server = create_studio_server(session, host="127.0.0.1", port=0)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        code, ctype, raw = _http_get(f"{base}/")
        assert code == 200
        assert "text/html" in ctype
        html = raw.decode("utf-8")
        assert "PyNumbra Studio" in html
        assert "./assets/" in html
        assert "http://" not in html
        assert "https://" not in html
        assert "input_gradients" not in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_studio_session_load_rejects_path_traversal_and_unsafe_paths(tmp_path: Path) -> None:
    """StudioSession.load blocks '..', absolute, symlink-escape, directory, and invalid paths."""
    from pynumbra.errors import ContractViolationError, InputError

    session = build_demo_session()
    valid_dir = tmp_path / "valid_session"
    session_path = session.save(valid_dir)

    # Valid bundle round-trips with allow_pickle=False
    reloaded = StudioSession.load(valid_dir)
    assert reloaded.overview_dict()["n_cases"] == session.overview_dict()["n_cases"]

    outside_npz = tmp_path / "outside.npz"
    np.savez_compressed(outside_npz, image=np.zeros((2, 2, 2), dtype=np.float32))

    # Symlink placed inside session dir pointing outside base_dir
    symlink_path = valid_dir / "cases" / "escape_link.npz"
    symlink_path.symlink_to(outside_npz)

    subdir_target = valid_dir / "cases" / "not_a_file"
    subdir_target.mkdir()

    base_payload = json.loads(session_path.read_text(encoding="utf-8"))

    def _write_tampered(array_file_value: Any, *, omit: bool = False) -> Path:
        tampered = json.loads(json.dumps(base_payload))
        if omit:
            tampered["cases"][0].pop("array_file", None)
        else:
            tampered["cases"][0]["array_file"] = array_file_value
        t_path = valid_dir / "tampered.json"
        t_path.write_text(json.dumps(tampered), encoding="utf-8")
        return t_path

    # Traversal, absolute, symlink escape, missing file, directory target -> InputError
    for bad_path in (
        "../outside.npz",
        "cases/../../outside.npz",
        str(outside_npz.resolve()),
        "cases/escape_link.npz",
        "cases/does_not_exist.npz",
        "cases/not_a_file",
    ):
        t_file = _write_tampered(bad_path)
        with pytest.raises(InputError):
            StudioSession.load(t_file)

    # Missing, empty, whitespace, null-byte, or non-string -> ContractViolationError
    for invalid_value, omit in (
        (None, True),
        ("", False),
        ("   ", False),
        ("cases/a\x00.npz", False),
        (123, False),
    ):
        t_file = _write_tampered(invalid_value, omit=omit)
        with pytest.raises(ContractViolationError):
            StudioSession.load(t_file)


def test_studio_workspace_status_reports_demo_adapter_metadata() -> None:
    """status_dict labels built-in adapters as demo with explicit weights_status metadata."""
    ws = StudioWorkspace(build_demo_session(), preset_key="rt_demo")
    status = ws.status_dict()
    by_key = {m["key"]: m for m in status["available_models"]}
    assert "hu_threshold_blackbox" in by_key
    assert by_key["hu_threshold_blackbox"]["is_demo_adapter"] is True
    assert by_key["hu_threshold_blackbox"]["weights_status"] == "rule_based_demo"

    if status["has_torch"]:
        for key in ("pytorch_3d_cnn", "multimodal_fusion"):
            assert by_key[key]["is_demo_adapter"] is True
            assert by_key[key]["weights_status"] == "synthetic_untrained"


def test_studio_exports_emit_no_host_paths_or_dicom_uids(tmp_path: Path) -> None:
    """full_export_dict, RunManifest, and CaseManifest payloads omit host paths and DICOM UIDs."""
    import pydicom
    from pydicom.uid import generate_uid

    from pynumbra.cli.main import _assemble_dicom_studio_session
    from pynumbra.imaging import SyntheticCTSpec, write_synthetic_ct_series

    ct_dir = tmp_path / "private_patient_dir"
    write_synthetic_ct_series(ct_dir, spec=SyntheticCTSpec(shape=(4, 16, 16)))

    # Inject synthetic sensitive-looking identifiers that must never leak into exported JSON
    study_uid = str(generate_uid(None))
    series_uid = str(generate_uid(None))
    for_uid = str(generate_uid(None))
    for dcm_path in sorted(ct_dir.glob("*.dcm")):
        ds = pydicom.dcmread(dcm_path)
        ds.PatientName = "DOE^SYNTHETIC_SECRET"
        ds.PatientID = "SYNTH_MRN_998877"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = for_uid
        ds.InstitutionName = "EXAMPLE_PRIVATE_HOSPITAL"
        ds.save_as(dcm_path, enforce_file_format=True)

    sess = _assemble_dicom_studio_session(ct_dir, case_id="PRIV_CHECK_01")
    serialized_blobs = [
        json.dumps(sess.full_export_dict(), sort_keys=True),
        json.dumps(sess.manifests_payload(), sort_keys=True),
        json.dumps(sess.case_manifests_payload(), sort_keys=True),
    ]
    forbidden_tokens = (
        str(tmp_path),
        str(ct_dir),
        "private_patient_dir",
        study_uid,
        series_uid,
        for_uid,
        "DOE^SYNTHETIC_SECRET",
        "SYNTH_MRN_998877",
        "EXAMPLE_PRIVATE_HOSPITAL",
    )
    for blob in serialized_blobs:
        for token in forbidden_tokens:
            assert token not in blob, f"Exported Studio payload leaked forbidden token: {token!r}"


def _write_studio_binary_seg_fixture(
    path: Path,
    *,
    for_uid: str,
    study_uid: str,
    shape: tuple[int, int, int],
    origin_xy: tuple[float, float],
    slice_z: list[float],
    pixel_spacing: list[float],
    labels: list[str],
    series_uid: str | None = None,
) -> str:
    """Write a minimal valid uncompressed binary DICOM SEG fixture for Studio tests."""
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import UID, ExplicitVRLittleEndian, generate_uid

    seg_series_uid = series_uid or str(generate_uid(None))
    sop_inst = str(generate_uid(None))
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = UID("1.2.840.10008.5.1.4.1.1.66.4")
    meta.MediaStorageSOPInstanceUID = UID(sop_inst)
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "SEG"
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.66.4"
    ds.SOPInstanceUID = sop_inst
    ds.SeriesInstanceUID = seg_series_uid
    ds.StudyInstanceUID = study_uid
    ds.FrameOfReferenceUID = for_uid
    ds.SegmentationType = "BINARY"
    ds.Rows = shape[1]
    ds.Columns = shape[2]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 8
    ds.BitsStored = 1
    ds.HighBit = 0
    ds.PixelRepresentation = 0

    seg_seq = Sequence()
    pffg = Sequence()
    frames: list[np.ndarray] = []
    for seg_idx, label in enumerate(labels, start=1):
        seg_item = pydicom.Dataset()
        seg_item.SegmentNumber = seg_idx
        seg_item.SegmentLabel = label
        seg_item.SegmentAlgorithmType = "MANUAL"
        seg_seq.append(seg_item)

        mask2d = np.zeros((shape[1], shape[2]), dtype=np.uint8)
        r0 = min(shape[1] - 2, seg_idx * 2)
        c0 = min(shape[2] - 2, seg_idx * 2)
        mask2d[r0 : r0 + 2, c0 : c0 + 2] = 1
        frames.append(mask2d)

        fg = pydicom.Dataset()
        sid = pydicom.Dataset()
        sid.ReferencedSegmentNumber = seg_idx
        fg.SegmentIdentificationSequence = Sequence([sid])
        ppos = pydicom.Dataset()
        z_pos = slice_z[min(seg_idx - 1, len(slice_z) - 1)]
        ppos.ImagePositionPatient = [origin_xy[0], origin_xy[1], z_pos]
        fg.PlanePositionSequence = Sequence([ppos])
        pori = pydicom.Dataset()
        pori.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        fg.PlaneOrientationSequence = Sequence([pori])
        pm = pydicom.Dataset()
        pm.PixelSpacing = list(pixel_spacing)
        fg.PixelMeasuresSequence = Sequence([pm])
        pffg.append(fg)

    ds.SegmentSequence = seg_seq
    ds.PerFrameFunctionalGroupsSequence = pffg
    ds.NumberOfFrames = len(frames)
    ds.PixelData = np.stack(frames, axis=0).tobytes()
    ds.save_as(path, enforce_file_format=True)
    return seg_series_uid


def test_studio_dicom_seg_selection_mismatch_and_http_mask_switching(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end CT + RTSTRUCT + binary SEG discovery, opt-out, ambiguity, FoR, and HTTP masks."""
    import pydicom
    from pydicom.dataset import FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import UID, ImplicitVRLittleEndian, generate_uid

    from pynumbra.cli.main import _assemble_dicom_studio_session
    from pynumbra.imaging import SyntheticCTSpec, discover_dicom_series, write_synthetic_ct_series

    study_dir = tmp_path / "ct_rt_seg_study"
    write_synthetic_ct_series(study_dir, spec=SyntheticCTSpec(shape=(4, 16, 16)))

    ct_files = sorted(study_dir.glob("*.dcm"))
    ct0 = pydicom.dcmread(ct_files[0])
    study_uid = str(ct0.StudyInstanceUID)
    for_uid = str(ct0.FrameOfReferenceUID)
    pixel_spacing = [float(x) for x in ct0.PixelSpacing]
    origin_xy = (float(ct0.ImagePositionPatient[0]), float(ct0.ImagePositionPatient[1]))
    slice_z = sorted(float(pydicom.dcmread(p).ImagePositionPatient[2]) for p in ct_files)

    # RTSTRUCT with Esophagus first and GTV-1 second (heuristic must pick GTV-1)
    rt_ds = pydicom.Dataset()
    rt_ds.file_meta = FileMetaDataset()
    rt_ds.file_meta.MediaStorageSOPClassUID = UID("1.2.840.10008.5.1.4.1.1.481.3")
    rt_ds.file_meta.MediaStorageSOPInstanceUID = generate_uid(None)
    rt_ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
    rt_ds.SOPClassUID = rt_ds.file_meta.MediaStorageSOPClassUID
    rt_ds.SOPInstanceUID = rt_ds.file_meta.MediaStorageSOPInstanceUID
    rt_ds.Modality = "RTSTRUCT"
    rt_ds.SeriesInstanceUID = generate_uid(None)
    rt_ds.StudyInstanceUID = study_uid
    fref = pydicom.Dataset()
    fref.FrameOfReferenceUID = for_uid
    rt_ds.ReferencedFrameOfReferenceSequence = Sequence([fref])
    roi_seq = Sequence()
    rc_seq = Sequence()
    for roi_num, name in ((1, "Esophagus"), (2, "GTV-1")):
        r_item = pydicom.Dataset()
        r_item.ROINumber = roi_num
        r_item.ROIName = name
        r_item.ReferencedFrameOfReferenceUID = for_uid
        roi_seq.append(r_item)
        contour = pydicom.Dataset()
        contour.ContourGeometricType = "CLOSED_PLANAR"
        contour.NumberOfContourPoints = 4
        z0 = slice_z[1]
        contour.ContourData = [4.0, 4.0, z0, 10.0, 4.0, z0, 10.0, 10.0, z0, 4.0, 10.0, z0]
        rc_item = pydicom.Dataset()
        rc_item.ReferencedROINumber = roi_num
        rc_item.ContourSequence = Sequence([contour])
        rc_seq.append(rc_item)
    rt_ds.StructureSetROISequence = roi_seq
    rt_ds.ROIContourSequence = rc_seq
    rt_ds.save_as(study_dir / "rtstruct.dcm", enforce_file_format=True)

    # Matching binary SEG with duplicate labels and overlap with RTSTRUCT ("Esophagus")
    seg_uid_ok = _write_studio_binary_seg_fixture(
        study_dir / "seg_match.dcm",
        for_uid=for_uid,
        study_uid=study_uid,
        shape=(4, 16, 16),
        origin_xy=origin_xy,
        slice_z=slice_z,
        pixel_spacing=pixel_spacing,
        labels=["Esophagus", "Lung", "Lung", "Neoplasm, Primary"],
    )
    disc = discover_dicom_series(study_dir)
    seg_key_ok = disc.find(seg_uid_ok).series_key

    # 1. Auto-select single SEG -> loads CT + RTSTRUCT + SEG, prefers GTV-1, propagates findings
    sess_auto = _assemble_dicom_studio_session(study_dir, case_id="SEG_AUTO")
    b_auto = sess_auto.cases["SEG_AUTO"]
    assert b_auto.modalities_present["seg"] is True
    assert b_auto.reference_mask_key == "GTV-1"
    assert set(b_auto.reference_masks) == {
        "Esophagus",
        "Esophagus_SEG",
        "GTV-1",
        "Lung",
        "Lung_3",
        "Neoplasm, Primary",
    }
    assert any(
        f.code == "dicom_seg_duplicate_labels_disambiguated"
        for f in sess_auto.manifests[0].findings
    )
    assert seg_uid_ok not in json.dumps(sess_auto.full_export_dict())
    assert for_uid not in json.dumps(sess_auto.full_export_dict())

    # 2. Explicit opt-out ("none" and "") skips discovered SEG
    for opt_out in ("none", ""):
        sess_off = _assemble_dicom_studio_session(
            study_dir, seg_series=opt_out, case_id="SEG_OPTOUT"
        )
        assert sess_off.cases["SEG_OPTOUT"].modalities_present["seg"] is False
        assert "Esophagus_SEG" not in sess_off.cases["SEG_OPTOUT"].reference_masks

    # 3. CLI --seg-series export roundtrip
    cli_out = tmp_path / "cli_seg_session"
    rc = main(
        [
            "studio",
            "--dicom-dir",
            str(study_dir),
            "--seg-series",
            seg_key_ok,
            "--case-id",
            "CLI_SEG_01",
            "--export-demo",
            str(cli_out),
        ]
    )
    assert rc == 0
    assert "Exported PyNumbra Studio session" in capsys.readouterr().out
    reloaded = StudioSession.load(cli_out)
    assert reloaded.cases["CLI_SEG_01"].reference_mask_key == "GTV-1"
    assert reloaded.cases["CLI_SEG_01"].modalities_present["seg"] is True

    # 4. Ambiguous multi-SEG (second SEG with mismatched FoR)
    bad_for_uid = str(generate_uid(None))
    seg_uid_bad = _write_studio_binary_seg_fixture(
        study_dir / "seg_mismatch.dcm",
        for_uid=bad_for_uid,
        study_uid=study_uid,
        shape=(4, 16, 16),
        origin_xy=origin_xy,
        slice_z=slice_z,
        pixel_spacing=pixel_spacing,
        labels=["Cord"],
    )
    sess_ambig = _assemble_dicom_studio_session(study_dir, case_id="SEG_AMBIG")
    assert sess_ambig.cases["SEG_AMBIG"].modalities_present["seg"] is False
    assert any(f.code == "seg_series_ambiguous_omitted" for f in sess_ambig.manifests[0].findings)
    assert "Omitted DICOM SEG" in sess_ambig.cases["SEG_AMBIG"].notes

    # 5. Explicit mismatched FoR SEG -> omitted with sanitized warning (no raw UID emitted)
    sess_mis = _assemble_dicom_studio_session(
        study_dir, seg_series=seg_uid_bad, case_id="SEG_MISMATCH"
    )
    assert sess_mis.cases["SEG_MISMATCH"].modalities_present["seg"] is False
    assert any(f.code == "seg_frame_of_reference_mismatch" for f in sess_mis.manifests[0].findings)
    assert bad_for_uid not in sess_mis.cases["SEG_MISMATCH"].notes
    assert bad_for_uid not in json.dumps(sess_mis.manifests_payload())

    # 6. HTTP integration: /api/workspace/load-dicom with seg_series + /slice?mask= + /voxel?mask=
    ws = StudioWorkspace(
        build_demo_session(),
        preset_key="rt_demo",
        dicom_scanner=_scan_dicom_for_studio,
        dicom_loader=_load_dicom_for_studio,
    )
    server = create_studio_server(ws, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"

        # Load with explicit SEG key
        code, _, raw = _http_post(
            f"{base}/api/workspace/load-dicom",
            {
                "path": str(study_dir),
                "seg_series": seg_key_ok,
                "case_id": "HTTP_SEG_01",
                "recursive": False,
            },
        )
        assert code == 200
        case_ov = json.loads(raw.decode("utf-8"))["cases"][0]
        assert case_ov["modalities_present"]["seg"] is True
        assert case_ov["default_reference_mask_key"] == "GTV-1"
        assert "Neoplasm, Primary" in case_ov["available_reference_masks"]

        # Valid mask selection (URL-encoded comma/space) via ?mask= and ?mask_key=
        enc_neo = urllib.parse.quote("Neoplasm, Primary")
        code, _, raw = _http_get(
            f"{base}/api/cases/HTTP_SEG_01/slice?plane=axial&index=3&mask={enc_neo}"
        )
        assert code == 200
        sl = json.loads(raw.decode("utf-8"))
        assert sl["reference_mask_key"] == "Neoplasm, Primary"
        assert np.asarray(sl["reference_mask"]).sum() == 4

        code, _, raw = _http_get(
            f"{base}/api/cases/HTTP_SEG_01/voxel?s=3&r=8&c=8&mask_key={enc_neo}"
        )
        assert code == 200
        vx = json.loads(raw.decode("utf-8"))
        assert vx["reference_mask_key"] == "Neoplasm, Primary"
        assert vx["in_reference_mask"] is True

        # Unknown mask_key -> HTTP 400
        code, _, _ = _http_get(f"{base}/api/cases/HTTP_SEG_01/slice?plane=axial&index=0&mask=NOPE")
        assert code == 400
        code, _, _ = _http_get(f"{base}/api/cases/HTTP_SEG_01/voxel?s=0&r=0&c=0&mask=NOPE")
        assert code == 400

        # Non-string seg_series -> HTTP 400
        code, _, _ = _http_post(
            f"{base}/api/workspace/load-dicom",
            {"path": str(study_dir), "seg_series": 123},
        )
        assert code == 400

        # Explicit "none" opt-out skips loading discovered SEG
        code, _, raw = _http_post(
            f"{base}/api/workspace/load-dicom",
            {
                "path": str(study_dir),
                "seg_series": "none",
                "case_id": "HTTP_NO_SEG",
                "recursive": False,
            },
        )
        assert code == 200
        assert json.loads(raw.decode("utf-8"))["cases"][0]["modalities_present"]["seg"] is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_studio_foreground_extraction_and_adapter_registration_validation() -> None:
    """Validate _extract_foreground_volume and StudioWorkspace registration error paths."""
    from pynumbra import SpatialGeometry, SpatialImage, StudioCaseBundle
    from pynumbra.errors import ContractViolationError, InputError, UnsupportedInputError
    from pynumbra.models import CallableModelAdapter, ModelTask, PredictionBundle
    from pynumbra.studio.workspace import _extract_foreground_volume

    geom = SpatialGeometry(shape=(4, 8, 8), affine=np.eye(4), coordinate_system="LPS")
    img = SpatialImage(
        array=np.zeros((4, 8, 8), dtype=np.float32), geometry=geom, intensity_unit="HU"
    )
    sess = StudioSession(title="Val Sess", cases={"C1": StudioCaseBundle(case_id="C1", image=img)})

    # include_demo_adapters=False with no adapters -> InputError
    with pytest.raises(InputError, match="at least one registered model adapter"):
        StudioWorkspace(sess, include_demo_adapters=False)

    # Unknown default_model_key -> InputError
    with pytest.raises(InputError, match="Unknown default_model_key"):
        StudioWorkspace(sess, default_model_key="nonexistent_key")

    ws = StudioWorkspace(sess, include_demo_adapters=True)
    # Invalid keys, blank weights_status, and non-conforming adapters
    valid_adp = CallableModelAdapter(
        lambda a: (a > 0.0).astype(np.bool_),
        name="custom_mask",
        task=ModelTask.SEGMENTATION,
        output_name="output",
        output_kind="masks",
    )
    with pytest.raises(InputError, match="non-empty string"):
        ws.register_adapter(123, valid_adp)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        ws.register_adapter("bad key!", valid_adp)
    with pytest.raises(ContractViolationError, match="weights_status"):
        ws.register_adapter("good_key", valid_adp, weights_status="   ")
    with pytest.raises(ContractViolationError, match="ModelSpec"):
        ws.register_adapter("no_spec", object())  # type: ignore[arg-type]

    class _NoPredict:
        spec = valid_adp.spec

        def capabilities(self) -> frozenset[Any]:
            return valid_adp.capabilities()

    with pytest.raises(ContractViolationError, match="predict"):
        ws.register_adapter("no_pred", _NoPredict())  # type: ignore[arg-type]

    class _NoCaps:
        spec = valid_adp.spec

        def predict(self, x: Any, **kw: Any) -> Any:
            return x

    with pytest.raises(ContractViolationError, match="capabilities"):
        ws.register_adapter("no_caps", _NoCaps())  # type: ignore[arg-type]

    # CA-005: capabilities() must contain ModelCapability enums matching spec.capabilities
    class _BadCapType:
        spec = valid_adp.spec

        def predict(self, x: Any, **kw: Any) -> Any:
            return x

        def capabilities(self) -> frozenset[Any]:
            return frozenset({"predict"})

    with pytest.raises(ContractViolationError, match="ModelCapability"):
        ws.register_adapter("bad_cap_type", _BadCapType())  # type: ignore[arg-type]

    class _MismatchedCaps:
        spec = valid_adp.spec

        def predict(self, x: Any, **kw: Any) -> Any:
            return x

        def capabilities(self) -> frozenset[Any]:
            from pynumbra.models import ModelCapability

            return frozenset({ModelCapability.PREDICT, ModelCapability.ACTIVATIONS})

    with pytest.raises(ContractViolationError, match=r"does not match spec\.capabilities"):
        ws.register_adapter("mismatch_caps", _MismatchedCaps())  # type: ignore[arg-type]

    # _extract_foreground_volume contract checks
    cont_only = PredictionBundle(
        model_name="m",
        task=ModelTask.REGRESSION,
        continuous_maps={"dose": np.zeros((4, 8, 8), dtype=np.float32)},
    )
    with pytest.raises(UnsupportedInputError, match="no probabilities, masks, or logits"):
        _extract_foreground_volume(cont_only)

    empty_prob = PredictionBundle(
        model_name="m",
        task=ModelTask.SEGMENTATION,
        probabilities={"output": np.zeros((1, 0, 4, 8, 8), dtype=np.float32)},
    )
    with pytest.raises(ContractViolationError, match="must not be empty"):
        _extract_foreground_volume(empty_prob)

    nan_logits = PredictionBundle(
        model_name="m",
        task=ModelTask.SEGMENTATION,
        logits={"output": np.array([[[np.nan]]], dtype=np.float32)},
    )
    with pytest.raises(ContractViolationError, match="non-finite"):
        _extract_foreground_volume(nan_logits)

    bad_rank = PredictionBundle(
        model_name="m",
        task=ModelTask.SEGMENTATION,
        probabilities={"output": np.full((8, 8), 0.5, dtype=np.float32)},
    )
    with pytest.raises(UnsupportedInputError, match="Unsupported output rank"):
        _extract_foreground_volume(bad_rank)

    ambig_4d = PredictionBundle(
        model_name="m",
        task=ModelTask.SEGMENTATION,
        probabilities={"output": np.full((2, 4, 8, 8), 0.5, dtype=np.float32)},
    )
    with pytest.raises(UnsupportedInputError, match="Ambiguous 4D"):
        _extract_foreground_volume(ambig_4d)

    bad_batch = PredictionBundle(
        model_name="m",
        task=ModelTask.SEGMENTATION,
        probabilities={"output": np.full((2, 1, 4, 8, 8), 0.5, dtype=np.float32)},
    )
    with pytest.raises(ContractViolationError, match="Expected batch size 1"):
        _extract_foreground_volume(bad_batch)

    # Single-channel 5D selects class_index=0; 3D mask selects class_index=None
    one_ch = PredictionBundle(
        model_name="m",
        task=ModelTask.SEGMENTATION,
        probabilities={"output": np.full((1, 1, 4, 8, 8), 0.7, dtype=np.float32)},
    )
    name, src, cls_idx, vol = _extract_foreground_volume(one_ch)
    assert (name, src, cls_idx) == ("output", "probabilities", 0)
    assert vol.shape == (4, 8, 8)

    mask_3d = PredictionBundle(
        model_name="m",
        task=ModelTask.SEGMENTATION,
        masks={"pred": np.ones((4, 8, 8), dtype=np.bool_)},
    )
    name_m, src_m, cls_m, vol_m = _extract_foreground_volume(mask_3d)
    assert (name_m, src_m, cls_m) == ("pred", "masks", None)
    assert vol_m.shape == (4, 8, 8)

    # Sigmoid conversion for raw logits
    logits_bundle = PredictionBundle(
        model_name="m",
        task=ModelTask.SEGMENTATION,
        logits={"output": np.zeros((1, 1, 4, 8, 8), dtype=np.float32)},
    )
    name_l, src_l, cls_l, vol_l = _extract_foreground_volume(logits_bundle)
    assert (name_l, src_l, cls_l) == ("output", "logits", 0)
    assert np.allclose(vol_l, 0.5, atol=1e-6)


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="Optional 'torch' extra is not installed.",
)
def test_studio_external_adapters_pytorch_monai_and_live_evaluation(tmp_path: Path) -> None:
    """End-to-end safe PyTorch & MONAI registration, output_name='output', and live evaluation."""
    torch = pytest.importorskip("torch")
    nn = pytest.importorskip("torch.nn")
    f = pytest.importorskip("torch.nn.functional")

    from pynumbra import SpatialGeometry, SpatialImage, StudioCaseBundle
    from pynumbra.artifacts.hashing import sha256_file
    from pynumbra.evaluation.segmentation import evaluate_segmentation
    from pynumbra.models import ModelTask, PyTorchModelAdapter
    from pynumbra.studio.workspace import _UNEVALUATED_ERROR_CODE, _extract_model_crop

    class _TinySeg3D(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Conv3d(1, 4, kernel_size=3, padding=1)
            self.relu = nn.ReLU()
            self.head = nn.Conv3d(4, 1, kernel_size=1)

        def forward(self, x: Any) -> Any:
            return self.head(self.relu(self.stem(x)))

    def _sphere_case(
        cid: str,
        shape: tuple[int, int, int],
        *,
        with_ref: bool = True,
    ) -> StudioCaseBundle:
        geom = SpatialGeometry(
            shape=shape,
            affine=np.diag([2.0, 1.5, 1.5, 1.0]),
            coordinate_system="LPS",
        )
        zz, yy, xx = np.meshgrid(
            np.arange(shape[0], dtype=np.float32),
            np.arange(shape[1], dtype=np.float32),
            np.arange(shape[2], dtype=np.float32),
            indexing="ij",
        )
        c0, c1, c2 = shape[0] / 2.0, shape[1] / 2.0, shape[2] / 2.0
        dist2 = (zz - c0) ** 2 + (yy - c1) ** 2 + (xx - c2) ** 2
        gt = dist2 <= 3.5**2
        arr = np.full(shape, -100.0, dtype=np.float32)
        arr[gt] = 150.0
        img = SpatialImage(array=arr, geometry=geom, intensity_unit="HU")
        ref = SpatialImage(array=gt, geometry=geom, intensity_unit="mask") if with_ref else None
        return StudioCaseBundle(case_id=cid, image=img, reference_mask=ref, subgroup="site_a")

    # Train tiny 3D module on synthetic sphere data and save state_dict safely
    torch.manual_seed(11)
    net = _TinySeg3D()
    train_case = _sphere_case("CASE_FULL", (10, 16, 16), with_ref=True)
    x_tr = torch.from_numpy(
        np.array(train_case.image.array, dtype=np.float32, copy=True)[None, None, ...]
    )
    assert train_case.reference_mask is not None
    y_tr = torch.from_numpy(
        np.array(train_case.reference_mask.array, dtype=np.float32, copy=True)[None, None, ...]
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    for _ in range(25):
        opt.zero_grad()
        loss = f.binary_cross_entropy_with_logits(net(x_tr), y_tr)
        loss.backward()
        opt.step()

    ckpt_path = tmp_path / "private_models" / "tiny_seg_trained.pt"
    ckpt_path.parent.mkdir(parents=True)
    torch.save(net.state_dict(), ckpt_path)
    expected_sha = sha256_file(ckpt_path)

    # Load via safe weights_only=True loader with default output_name="output"
    pt_prob = PyTorchModelAdapter.from_state_dict(
        _TinySeg3D(),
        ckpt_path,
        name="ext_pt_prob",
        task=ModelTask.SEGMENTATION,
        output_name="output",
        output_kind="logits",
        apply_sigmoid=True,
    )
    pt_logits = PyTorchModelAdapter.from_state_dict(
        _TinySeg3D(),
        ckpt_path,
        name="ext_pt_logits",
        task=ModelTask.SEGMENTATION,
        output_name="output",
        output_kind="logits",
    )

    adapters: dict[str, Any] = {
        "pt_trained": pt_prob,
        "pt_raw_logits": pt_logits,
    }

    has_monai = importlib.util.find_spec("monai") is not None
    if has_monai:
        from pynumbra.models import MonaiSlidingWindowAdapter

        monai_net = _TinySeg3D()
        monai_net.load_state_dict(net.state_dict())
        adapters["monai_sw"] = MonaiSlidingWindowAdapter(
            monai_net,
            name="ext_monai_sw",
            roi_size=(8, 16, 16),
            overlap=0.25,
            mode="constant",
            output_name="output",
            output_kind="logits",
            apply_sigmoid=True,
            checkpoint_sha256=expected_sha,
        )

    # Mixed session: full volume, oversized cropped volume, and missing reference_mask
    case_big = _sphere_case("CASE_BIG", (28, 128, 128), with_ref=True)
    case_noref = _sphere_case("CASE_NOREF", (10, 16, 16), with_ref=False)
    sess = StudioSession(
        title="External Adapter Live Eval Session",
        cases={
            "CASE_FULL": train_case,
            "CASE_BIG": case_big,
            "CASE_NOREF": case_noref,
        },
    )
    ws = StudioWorkspace(
        sess,
        preset_key="dicom_study",
        adapters=adapters,
        default_model_key="pt_trained",
        include_demo_adapters=False,
    )

    # Re-registering with explicit custom weights_status sets is_demo_adapter=False
    reg = ws.register_adapter(
        "pt_trained", pt_prob, weights_status="trained_local", set_active=True
    )
    assert reg["is_demo_adapter"] is False
    assert reg["weights_status"] == "trained_local"
    assert reg["checkpoint_sha256"] == expected_sha

    server = create_studio_server(ws, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"

        # 1. Verify /api/workspace/status exposes external metadata without raw paths
        code, _, raw = _http_get(f"{base}/api/workspace/status")
        assert code == 200
        status_json = raw.decode("utf-8")
        assert str(tmp_path) not in status_json
        assert "private_models" not in status_json
        assert "tiny_seg_trained.pt" not in status_json
        st_data = json.loads(status_json)
        by_key = {m["key"]: m for m in st_data["available_models"]}
        assert by_key["pt_trained"]["is_demo_adapter"] is False
        assert by_key["pt_trained"]["weights_status"] == "trained_local"
        assert by_key["pt_trained"]["checkpoint_sha256"] == expected_sha

        # 2. Ensure NO HTTP checkpoint-loading endpoint exists
        code, _, _ = _http_post(f"{base}/api/workspace/load-checkpoint", {"path": str(ckpt_path)})
        assert code == 404

        # 3. Full-volume live evaluation via POST /api/workspace/evaluate (CASE_FULL only)
        code, _, raw = _http_post(
            f"{base}/api/workspace/evaluate",
            {"case_ids": ["CASE_FULL"], "threshold": 0.5},
        )
        assert code == 200
        eval_full = json.loads(raw.decode("utf-8"))
        assert eval_full["evaluation_scope"] == "full_volume"
        assert eval_full["n_evaluated_full"] == 1
        assert eval_full["n_evaluated_cropped"] == 0
        assert eval_full["n_missing_reference"] == 0
        assert eval_full["manifest"]["model"]["checkpoint_sha256"] == expected_sha
        assert str(tmp_path) not in json.dumps(eval_full)
        assert "private_models" not in json.dumps(eval_full)

        # Verify exact Dice parity against direct evaluate_segmentation
        direct_pred = pt_prob.predict(train_case.image).probabilities["output"][0, 0] >= 0.5
        direct_pred_img = SpatialImage(
            array=np.asarray(direct_pred, dtype=np.bool_),
            geometry=train_case.image.geometry,
            intensity_unit="mask",
        )
        direct_seg = evaluate_segmentation(direct_pred_img, train_case.reference_mask)
        eval_case_full = ws.session.cases["CASE_FULL"]
        assert eval_case_full.prediction_mask is not None
        assert eval_case_full.error_map is not None
        assert eval_case_full.metrics["dice"] == pytest.approx(direct_seg.dice)
        assert eval_case_full.metrics["surface_dice"] == pytest.approx(direct_seg.surface_dice)
        assert ws.session.cohort is not None
        assert ws.session.cohort.overall["dice"].mean == pytest.approx(direct_seg.dice)

        # 4. Explorer works cleanly on default output_name="output" (no "seg" KeyError)
        code, _, raw = _http_get(f"{base}/api/explorer/overview?case_id=CASE_FULL")
        assert code == 200
        ex_ov = json.loads(raw.decode("utf-8"))
        assert ex_ov["baseline_mean_prob"] > 0.0
        assert len(ex_ov["layers"]) >= 1

        code, _, raw = _http_get(f"{base}/api/explorer/layer?case_id=CASE_FULL&layer=stem&slice=5")
        assert code == 200
        assert len(json.loads(raw.decode("utf-8"))["channels"]) == 4

        code, _, raw = _http_post(
            f"{base}/api/explorer/ablate-channels",
            {"case_id": "CASE_FULL", "layer_name": "stem", "channels": [0], "mode": "zero"},
        )
        assert code == 200
        assert "delta_vs_control" in json.loads(raw.decode("utf-8"))

        code, _, raw = _http_post(
            f"{base}/api/explorer/occlude",
            {"case_id": "CASE_FULL", "s": 5, "r": 8, "c": 8, "radius": 3, "fill_value": -100.0},
        )
        assert code == 200
        assert "diff_slice" in json.loads(raw.decode("utf-8"))

        # 5. Raw logits adapter (sigmoid conversion path) works end-to-end (CA-003)
        code, _, _ = _http_post(
            f"{base}/api/workspace/run-model",
            {"model_key": "pt_raw_logits", "case_id": "CASE_FULL"},
        )
        assert code == 200
        code, _, raw = _http_post(
            f"{base}/api/explorer/ablate-channels",
            {
                "case_id": "CASE_FULL",
                "layer_name": "stem",
                "channels": [0],
                "mode": "zero",
                "slice": 5,
            },
        )
        assert code == 200
        abl_raw = json.loads(raw.decode("utf-8"))
        assert abl_raw["target_source"] == "logits"
        assert abl_raw["slice_source"] == "probabilities"
        direct_raw_logits = np.asarray(
            pt_logits.predict(train_case.image).logits["output"], dtype=np.float64
        )
        assert abl_raw["baseline_scalar"] == pytest.approx(float(np.mean(direct_raw_logits)))
        expected_slice_prob = 1.0 / (
            1.0 + np.exp(-np.clip(direct_raw_logits[0, 0, 5], -60.0, 60.0))
        )
        assert np.allclose(abl_raw["baseline_prob_slice"], expected_slice_prob, atol=1e-3)
        code, _, raw = _http_post(
            f"{base}/api/workspace/evaluate",
            {"case_ids": ["CASE_FULL"], "threshold": 0.5},
        )
        assert code == 200
        raw_eval_dice = json.loads(raw.decode("utf-8"))["cohort"]["overall"]["dice"]["mean"]
        assert raw_eval_dice == pytest.approx(direct_seg.dice)

        # 6. Mixed honesty evaluation: full_volume + cropped_patch + missing_reference_mask
        code, _, raw = _http_post(f"{base}/api/workspace/evaluate", {})
        assert code == 200
        eval_all = json.loads(raw.decode("utf-8"))
        assert eval_all["evaluation_scope"] == "mixed"
        assert eval_all["n_evaluated_full"] == 1
        assert eval_all["n_evaluated_cropped"] == 1
        assert eval_all["n_missing_reference"] == 1
        assert eval_all["case_scopes"] == {
            "CASE_BIG": "cropped_patch",
            "CASE_FULL": "full_volume",
            "CASE_NOREF": "prediction_only",
        }
        finding_codes = {fd["code"] for fd in eval_all["findings"]}
        assert "evaluation_cropped_patch" in finding_codes
        assert "missing_reference_mask" in finding_codes

        # Cropped exterior voxels are marked 255 (NOT 0=TN!)
        big_bundle = ws.session.cases["CASE_BIG"]
        assert big_bundle.error_map is not None
        crop_img, ref_crop, crop_slices, _mid = _extract_model_crop(case_big)
        assert crop_slices is not None
        assert ref_crop is not None
        err_arr = np.asarray(big_bundle.error_map.array)
        in_crop = np.zeros(err_arr.shape, dtype=bool)
        in_crop[crop_slices[0], crop_slices[1], crop_slices[2]] = True
        assert np.all(err_arr[~in_crop] == _UNEVALUATED_ERROR_CODE)
        assert np.all(err_arr[~in_crop] != 0)
        assert set(np.unique(err_arr[in_crop]).tolist()).issubset({0, 1, 2, 3})

        # Verify cropped metrics strictly match ref_crop vs pred_crop
        pred_big_crop = pt_logits.predict(crop_img).logits["output"][0, 0] >= 0.0
        direct_crop_seg = evaluate_segmentation(
            SpatialImage(array=pred_big_crop, geometry=crop_img.geometry, intensity_unit="mask"),
            SpatialImage(array=ref_crop, geometry=crop_img.geometry, intensity_unit="mask"),
        )
        assert big_bundle.metrics["dice"] == pytest.approx(direct_crop_seg.dice)

        # Save/load preserves unevaluated sentinel 255 cleanly
        save_dir = tmp_path / "eval_session_roundtrip"
        ws.session.save(save_dir)
        reloaded = StudioSession.load(save_dir)
        rel_err = np.asarray(reloaded.cases["CASE_BIG"].error_map.array)  # type: ignore[union-attr]
        assert np.all(rel_err[~in_crop] == _UNEVALUATED_ERROR_CODE)

        # Missing reference mask has NO fabricated metrics and NO error_map
        noref_bundle = ws.session.cases["CASE_NOREF"]
        assert noref_bundle.prediction_mask is not None
        assert noref_bundle.error_map is None
        assert dict(noref_bundle.metrics) == {}

        # Cropped-only evaluation reports evaluation_scope="cropped_patch"
        code, _, raw = _http_post(f"{base}/api/workspace/evaluate", {"case_ids": ["CASE_BIG"]})
        assert code == 200
        assert json.loads(raw.decode("utf-8"))["evaluation_scope"] == "cropped_patch"

        # Missing-reference-only evaluation reports status="empty", scope="none", cohort=None
        code, _, raw = _http_post(f"{base}/api/workspace/evaluate", {"case_ids": ["CASE_NOREF"]})
        assert code == 200
        eval_empty = json.loads(raw.decode("utf-8"))
        assert eval_empty["evaluation_scope"] == "none"
        assert eval_empty["cohort"] is None
        assert eval_empty["manifest"]["status"] == "empty"

        # Invalid evaluate payloads -> HTTP 400
        for bad_body in (
            {"threshold": 1.5},
            {"threshold": "bad"},
            {"case_ids": "CASE_FULL"},
            {"case_ids": ["NO_SUCH_CASE"]},
        ):
            code, _, _ = _http_post(f"{base}/api/workspace/evaluate", bad_body)
            assert code == 400

        # 7. MonaiSlidingWindowAdapter registration, 422 on activations, occlusion & eval
        if has_monai:
            code, _, raw = _http_post(
                f"{base}/api/workspace/run-model",
                {"model_key": "monai_sw", "case_id": "CASE_FULL"},
            )
            assert code == 200
            monai_ov = json.loads(raw.decode("utf-8"))
            assert monai_ov["executed_graph"] is None
            assert monai_ov["layers"] == []
            assert "activations" not in monai_ov["model_spec"]["capabilities"]

            code, _, _ = _http_get(f"{base}/api/explorer/layer?case_id=CASE_FULL&layer=stem")
            assert code == 422
            code, _, _ = _http_post(
                f"{base}/api/explorer/ablate-channels",
                {"case_id": "CASE_FULL", "layer_name": "stem", "channels": [0]},
            )
            assert code == 422

            code, _, raw = _http_post(
                f"{base}/api/explorer/occlude",
                {"case_id": "CASE_FULL", "s": 5, "r": 8, "c": 8, "radius": 3, "fill_value": -100.0},
            )
            assert code == 200
            assert "diff_slice" in json.loads(raw.decode("utf-8"))

            code, _, raw = _http_post(
                f"{base}/api/workspace/evaluate",
                {"case_ids": ["CASE_FULL"], "threshold": 0.5},
            )
            assert code == 200
            monai_eval = json.loads(raw.decode("utf-8"))
            assert monai_eval["manifest"]["model"]["checkpoint_sha256"] == expected_sha
            monai_prob = adapters["monai_sw"].predict(train_case.image).probabilities["output"]
            monai_pred = monai_prob[0, 0] >= 0.5
            monai_direct = evaluate_segmentation(
                SpatialImage(
                    array=np.asarray(monai_pred, dtype=np.bool_),
                    geometry=train_case.image.geometry,
                    intensity_unit="mask",
                ),
                train_case.reference_mask,
            )
            assert monai_eval["cohort"]["overall"]["dice"]["mean"] == pytest.approx(
                monai_direct.dice
            )

        # Determinism check: identical fresh workspace yields identical run_id & cache_key
        ws_a = StudioWorkspace(
            sess, adapters={"pt": pt_prob}, default_model_key="pt", include_demo_adapters=False
        )
        ws_b = StudioWorkspace(
            sess, adapters={"pt": pt_prob}, default_model_key="pt", include_demo_adapters=False
        )
        res_a = ws_a.evaluate_active_model(case_ids=["CASE_FULL"])
        res_b = ws_b.evaluate_active_model(case_ids=["CASE_FULL"])
        assert res_a["manifest"]["run_id"] == res_b["manifest"]["run_id"]
        assert res_a["manifest"]["cache_key"] == res_b["manifest"]["cache_key"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="Optional 'torch' extra is not installed.",
)
def test_studio_4d_channel_less_ablation_rejected_and_patient_clustering_preserved() -> None:
    """CA-001: 4D (1,S,R,C) ablation fails loudly; CA-002: patient_id clustering persists."""
    torch = pytest.importorskip("torch")
    nn = pytest.importorskip("torch.nn")

    from pynumbra import CaseRef, SpatialGeometry, SpatialImage, StudioCaseBundle
    from pynumbra.errors import UnsupportedInputError
    from pynumbra.evaluation.cohort import CaseMetricRecord, aggregate_cohort_metrics
    from pynumbra.models import CallableModelAdapter, ModelTask, PyTorchModelAdapter
    from pynumbra.studio.workspace import _extract_foreground_volume

    # --- CA-001: 4D (1, S, R, C) module where slice 0 differs sharply from slices 1..S-1 ---
    class _Squeeze4DSeg(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv3d(1, 1, kernel_size=1)
            with torch.no_grad():
                self.conv.weight.fill_(1.0)
                if self.conv.bias is not None:
                    self.conv.bias.zero_()

        def forward(self, x: Any) -> Any:
            return self.conv(x).squeeze(1)

    geom = SpatialGeometry(shape=(4, 6, 6), affine=np.eye(4), coordinate_system="LPS")
    arr = np.full((4, 6, 6), 5.0, dtype=np.float32)
    arr[0] = -5.0
    img = SpatialImage(array=arr, geometry=geom, intensity_unit="HU")
    ref = SpatialImage(
        array=np.ones((4, 6, 6), dtype=np.bool_), geometry=geom, intensity_unit="mask"
    )
    sess_4d = StudioSession(
        title="4D Output Probe",
        cases={"C4D": StudioCaseBundle(case_id="C4D", image=img, reference_mask=ref)},
    )
    adp_4d = PyTorchModelAdapter(
        _Squeeze4DSeg(),
        name="squeeze_4d_net",
        task=ModelTask.SEGMENTATION,
        output_name="output",
        output_kind="logits",
        apply_sigmoid=True,
    )
    bundle_4d = adp_4d.predict(img)
    _name, _src, cls_idx, vol_3d = _extract_foreground_volume(bundle_4d)
    assert cls_idx is None
    assert vol_3d.shape == (4, 6, 6)
    assert float(np.mean(vol_3d[0])) < 0.05
    assert float(np.mean(vol_3d[1:])) > 0.95

    ws_4d = StudioWorkspace(
        sess_4d,
        adapters={"sq4d": adp_4d},
        default_model_key="sq4d",
        include_demo_adapters=False,
    )
    with pytest.raises(UnsupportedInputError, match="channel-less 4D"):
        ws_4d.explorer_ablate_channels("C4D", layer_name="conv", channels=[0], slice_index=2)

    server = create_studio_server(ws_4d, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        code, _, raw = _http_post(
            f"http://127.0.0.1:{server.server_port}/api/explorer/ablate-channels",
            {"case_id": "C4D", "layer_name": "conv", "channels": [0], "slice": 2},
        )
        assert code == 400
        assert "channel-less 4d" in json.loads(raw.decode("utf-8"))["error"].lower()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # --- CA-002: patient_id clustering persists across subset & missing-ref evaluations ---
    c1 = StudioCaseBundle(case_id="C1", image=img, reference_mask=ref)
    c2 = StudioCaseBundle(case_id="C2", image=img, reference_mask=ref)
    c3 = StudioCaseBundle(case_id="C3", image=img, reference_mask=None)
    init_cohort = aggregate_cohort_metrics(
        [
            CaseMetricRecord(
                case_ref=CaseRef(case_id="C1"), patient_id="PAT_A", metrics={"dice": 0.8}
            ),
            CaseMetricRecord(
                case_ref=CaseRef(case_id="C2"), patient_id="PAT_A", metrics={"dice": 0.7}
            ),
        ],
        n_bootstrap=50,
        seed=0,
    )
    assert init_cohort.to_dict()["n_included_patients"] == 1
    sess_pat = StudioSession(
        title="Multi-Case Patient Session",
        cases={"C1": c1, "C2": c2, "C3": c3},
        cohort=init_cohort,
    )
    mask_adp = CallableModelAdapter(
        lambda a: (a > 0.0).astype(np.bool_),
        name="thresh_mask",
        task=ModelTask.SEGMENTATION,
        output_name="output",
        output_kind="masks",
    )
    ws_pat = StudioWorkspace(
        sess_pat,
        adapters={"m": mask_adp},
        default_model_key="m",
        include_demo_adapters=False,
    )
    # 1. Missing-reference-only evaluation sets session.cohort=None
    res_c3 = ws_pat.evaluate_active_model(case_ids=["C3"])
    assert res_c3["cohort"] is None
    cohort_after_c3 = ws_pat.session.cohort
    assert cohort_after_c3 is None

    # 2. Full evaluation must STILL cluster C1 & C2 under PAT_A
    res_all = ws_pat.evaluate_active_model()
    assert res_all["cohort"]["n_included_patients"] == 1
    assert res_all["cohort"]["overall"]["dice"]["ci_low"] is None
    cohort_after = ws_pat.session.cohort
    assert cohort_after is not None
    assert {r.patient_id for r in cohort_after.records} == {"PAT_A"}
    assert any(fd.code == "insufficient_patients_for_ci" for fd in cohort_after.findings)

    # 3. Single-case subset evaluation followed by full evaluation also preserves PAT_A
    ws_pat.evaluate_active_model(case_ids=["C1"])
    res_all_2 = ws_pat.evaluate_active_model()
    assert res_all_2["cohort"]["n_included_patients"] == 1
    assert res_all_2["cohort"]["overall"]["dice"]["ci_low"] is None


def test_studio_multicase_dicom_append_clustering_and_roundtrip(tmp_path: Path) -> None:
    """Appending heterogeneous CT+MR DICOM studies preserves DVH uniqueness & patient clustering."""
    import pydicom
    from pydicom.uid import UID, generate_uid

    from fixtures.rt import (
        build_synthetic_rtdose,
        build_synthetic_rtstruct,
        rect_contour_lps,
        save_rt_dataset,
    )
    from pynumbra.errors import ContractViolationError, InputError
    from pynumbra.imaging import (
        SyntheticCTSpec,
        load_ct_series,
        write_synthetic_ct_series,
    )

    def _make_ct_case(folder: Path, shape: tuple[int, int, int], roi: str) -> None:
        write_synthetic_ct_series(folder, spec=SyntheticCTSpec(shape=shape))
        ct = load_ct_series(folder)
        for_uid = ct.image.geometry.frame_of_reference_uid
        assert for_uid is not None
        polys = [
            rect_contour_lps(ct.image.geometry, k, (2.5, 6.5), (2.5, 6.5)) for k in range(1, 3)
        ]
        save_rt_dataset(
            build_synthetic_rtstruct([(1, roi, "OAR", polys)], frame_of_reference_uid=for_uid),
            folder / "rtstruct.dcm",
        )
        save_rt_dataset(
            build_synthetic_rtdose(
                np.full(shape, 40.0, dtype=np.float64),
                pixel_spacing=(ct.image.geometry.spacing[2], ct.image.geometry.spacing[1]),
                slice_spacing=ct.image.geometry.spacing[0],
                origin=(
                    float(ct.image.geometry.origin[0]),
                    float(ct.image.geometry.origin[1]),
                    float(ct.image.geometry.origin[2]),
                ),
                frame_of_reference_uid=for_uid,
            ),
            folder / "rtdose.dcm",
        )

    ct_dir_1 = tmp_path / "ct_case_1"
    _make_ct_case(ct_dir_1, (5, 12, 12), "SpinalCord")

    ct_dir_2 = tmp_path / "ct_case_2"
    _make_ct_case(ct_dir_2, (6, 12, 12), "SpinalCord")

    mr_dir = tmp_path / "mr_case_1"
    _make_ct_case(mr_dir, (4, 16, 14), "SpinalCord")
    mr_uid = generate_uid(None)
    for p in sorted(mr_dir.glob("*.dcm")):
        if p.name in {"rtstruct.dcm", "rtdose.dcm"}:
            continue
        ds = pydicom.dcmread(p)
        ds.Modality = "MR"
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
        ds.file_meta.MediaStorageSOPClassUID = UID("1.2.840.10008.5.1.4.1.1.4")
        ds.SeriesInstanceUID = mr_uid
        if "RescaleSlope" in ds:
            del ds.RescaleSlope
        if "RescaleIntercept" in ds:
            del ds.RescaleIntercept
        ds.EchoTime = "10.0"
        ds.RepetitionTime = "400.0"
        ds.save_as(p, enforce_file_format=True)

    ws = StudioWorkspace(
        build_demo_session(),
        preset_key="rt_demo",
        dicom_scanner=_scan_dicom_for_studio,
        dicom_loader=_load_dicom_for_studio,
        slicer_exporter=_export_case_for_slicer_from_studio,
    )

    # First load (replace)
    ws.load_dicom_directory(
        str(ct_dir_1),
        case_id="CASE_CT_01",
        patient_id="PAT_A",
        recursive=False,
        append=False,
    )
    assert ws.status_dict()["preset_key"] == "dicom_study"
    assert list(ws.session.cases) == ["CASE_CT_01"]

    # Duplicate case_id on append fails loudly
    with pytest.raises(InputError, match="Duplicate case_id"):
        ws.load_dicom_directory(str(ct_dir_2), case_id="CASE_CT_01", append=True, recursive=False)

    # Invalid patient_id fails loudly
    with pytest.raises(ContractViolationError, match="patient_id"):
        ws.load_dicom_directory(
            str(mr_dir),
            case_id="CASE_MR_01",
            patient_id="bad id with spaces",
            append=True,
            recursive=False,
        )

    # Append heterogeneous MR case with overlapping ROI name "SpinalCord"
    ov = ws.load_dicom_directory(
        str(mr_dir),
        case_id="CASE_MR_01",
        patient_id="PAT_B",
        append=True,
        recursive=False,
    )
    assert ov["n_cases"] == 2
    assert set(ws.session.cases) == {"CASE_CT_01", "CASE_MR_01"}
    assert ws.session.cases["CASE_CT_01"].image.geometry.shape == (5, 12, 12)
    assert ws.session.cases["CASE_MR_01"].image.geometry.shape == (4, 16, 14)
    assert ws.session.cases["CASE_CT_01"].modalities_present["ct"] is True
    assert ws.session.cases["CASE_MR_01"].modalities_present["mr"] is True
    assert set(ws.session.dvh_curves) == {"CASE_CT_01:SpinalCord", "CASE_MR_01:SpinalCord"}
    assert len(ws.session.manifests) == 2
    assert len(ws.session.case_manifests) == 2
    assert ws.session.cohort is None
    assert ws.session.executed_graph is None
    assert ws.session.channel_diagnostics is None
    assert ws.session.checkpoint_comparison is None
    assert ws.status_dict()["preset_key"] == "dicom_study"

    # Append second CT under PAT_A to verify patient-clustered cohort bootstrapping
    ws.load_dicom_directory(
        str(ct_dir_2),
        case_id="CASE_CT_02",
        patient_id="PAT_A",
        append=True,
        recursive=False,
    )
    assert len(ws.session.cases) == 3
    assert set(ws.session.dvh_curves) == {
        "CASE_CT_01:SpinalCord",
        "CASE_MR_01:SpinalCord",
        "CASE_CT_02:SpinalCord",
    }

    # Evaluate using hu_threshold_blackbox and confirm 3 cases -> 2 patient clusters
    ws.run_model_on_case("hu_threshold_blackbox", case_id="CASE_CT_01")
    eval_res = ws.evaluate_active_model()
    assert eval_res["cohort"]["n_included_cases"] == 3
    assert eval_res["cohort"]["n_included_patients"] == 2

    # Save and reload heterogeneous session round-trip
    saved_dir = tmp_path / "saved_hetero"
    ws.session.save(saved_dir)
    reloaded = StudioSession.load(saved_dir)
    assert set(reloaded.cases) == {"CASE_CT_01", "CASE_MR_01", "CASE_CT_02"}
    assert reloaded.cases["CASE_CT_01"].image.geometry.shape == (5, 12, 12)
    assert reloaded.cases["CASE_MR_01"].image.geometry.shape == (4, 16, 14)
    assert set(reloaded.analytics_payload()["dvh_curves"]) == {
        "CASE_CT_01:SpinalCord",
        "CASE_MR_01:SpinalCord",
        "CASE_CT_02:SpinalCord",
    }


def test_studio_export_slicer_http_callback_and_privacy(tmp_path: Path) -> None:
    """POST /api/workspace/export-slicer enforces 422 without callback and exports cleanly."""
    pytest.importorskip("nibabel")
    from pynumbra.imaging import load_nifti

    # 1) Without slicer_exporter -> HTTP 422
    ws_no_exp = StudioWorkspace(build_demo_session(), preset_key="rt_demo")
    srv_no_exp = create_studio_server(ws_no_exp, host="127.0.0.1", port=0)
    port_no = int(srv_no_exp.server_address[1])
    t_no = threading.Thread(target=srv_no_exp.serve_forever, daemon=True)
    t_no.start()
    try:
        st, _, raw = _http_get(f"http://127.0.0.1:{port_no}/api/workspace/status")
        assert st == 200
        assert json.loads(raw)["can_export_slicer"] is False

        st_422, _, raw_422 = _http_post(
            f"http://127.0.0.1:{port_no}/api/workspace/export-slicer",
            {"case_id": "DEMO_01", "output_dir": str(tmp_path / "nope"), "overwrite": False},
        )
        assert st_422 == 422
        assert "3D Slicer" in json.loads(raw_422)["error"]

        st_400, _, _ = _http_post(
            f"http://127.0.0.1:{port_no}/api/workspace/export-slicer",
            {"case_id": "MISSING_CASE", "output_dir": str(tmp_path / "nope")},
        )
        assert st_400 == 400
    finally:
        srv_no_exp.shutdown()
        srv_no_exp.server_close()
        t_no.join(timeout=2)

    # 2) With injected slicer_exporter -> HTTP 200 + anatomy, masks, dose, pred, error, manifest
    ws_exp = StudioWorkspace(
        build_demo_session(),
        preset_key="rt_demo",
        slicer_exporter=_export_case_for_slicer_from_studio,
    )
    srv_exp = create_studio_server(ws_exp, host="127.0.0.1", port=0)
    port_exp = int(srv_exp.server_address[1])
    t_exp = threading.Thread(target=srv_exp.serve_forever, daemon=True)
    t_exp.start()
    try:
        st, _, raw = _http_get(f"http://127.0.0.1:{port_exp}/api/workspace/status")
        assert st == 200
        assert json.loads(raw)["can_export_slicer"] is True

        out_dir = tmp_path / "studio_slicer_out"
        st_ok, _, raw_ok = _http_post(
            f"http://127.0.0.1:{port_exp}/api/workspace/export-slicer",
            {"case_id": "DEMO_01", "output_dir": str(out_dir), "overwrite": False},
        )
        assert st_ok == 200
        resp_text = raw_ok.decode("utf-8")
        assert str(tmp_path) not in resp_text
        payload = json.loads(resp_text)
        assert payload["case_id"] == "DEMO_01"
        assert payload["has_dose"] is True
        assert payload["has_prediction_mask"] is True
        assert payload["has_error_map"] is True
        assert "extra:prediction_mask" in payload["files"]
        assert "extra:error_map" in payload["files"]
        assert "manifest" in payload["files"]
        assert all("/" not in n and "\\" not in n for n in payload["files"].values())

        reloaded_pred = load_nifti(
            out_dir / payload["files"]["extra:prediction_mask"], intensity_unit="mask"
        )
        assert reloaded_pred.geometry.shape == ws_exp.session.cases["DEMO_01"].image.geometry.shape
        manifest_text = (out_dir / "case.manifest.json").read_text(encoding="utf-8")
        assert str(tmp_path) not in manifest_text

        # Existing output refused when overwrite=False
        st_dup, _, _ = _http_post(
            f"http://127.0.0.1:{port_exp}/api/workspace/export-slicer",
            {"case_id": "DEMO_01", "output_dir": str(out_dir), "overwrite": False},
        )
        assert st_dup == 400

        # Succeeds with overwrite=True
        st_ow, _, _ = _http_post(
            f"http://127.0.0.1:{port_exp}/api/workspace/export-slicer",
            {"case_id": "DEMO_01", "output_dir": str(out_dir), "overwrite": True},
        )
        assert st_ow == 200
    finally:
        srv_exp.shutdown()
        srv_exp.server_close()
        t_exp.join(timeout=2)


def test_studio_html_append_patient_id_and_slicer_export_controls() -> None:
    """Studio v2 LoadDataModal wires append/patient_id controls and Slicer API stays guarded."""
    loader_src = Path("studio-ui/src/components/LoadDataModal.tsx")
    if loader_src.is_file():
        src = loader_src.read_text(encoding="utf-8")
        assert "Append to active cohort" in src
        assert "dicom-patient-id" in src
        api_src = Path("studio-ui/src/lib/api.ts").read_text(encoding="utf-8")
        assert "/api/workspace/load-dicom" in api_src
    # Confirm backend Slicer export endpoint remains registered and returns 422 without exporter.
    ws = StudioWorkspace(build_demo_session())
    assert ws.status_dict()["can_export_slicer"] is False


def test_studio_export_slicer_preserves_manifest_provenance_live_and_reloaded(
    tmp_path: Path,
) -> None:
    """Studio Slicer export preserves findings, resampled flag, DVHs, and source sha256 (CA-001)."""
    pytest.importorskip("nibabel")
    from fixtures.rt import (
        build_synthetic_rtdose,
        build_synthetic_rtstruct,
        rect_contour_lps,
        save_rt_dataset,
    )
    from pynumbra.imaging import SyntheticCTSpec, load_ct_series, write_synthetic_ct_series

    ds_dir = tmp_path / "ct_resampled_rt_seg"
    write_synthetic_ct_series(
        ds_dir,
        spec=SyntheticCTSpec(
            shape=(8, 16, 16),
            pixel_spacing=(1.0, 1.0),
            slice_spacing=1.0,
            origin=(0.0, 0.0, 0.0),
        ),
    )
    ct = load_ct_series(ds_dir)
    for_uid = ct.image.geometry.frame_of_reference_uid
    assert for_uid is not None

    # Coarser RTDOSE (4x8x8 @ 2mm) forces resampling onto CT grid (8x16x16 @ 1mm)
    save_rt_dataset(
        build_synthetic_rtdose(
            np.full((4, 8, 8), 55.0, dtype=np.float64),
            pixel_spacing=(2.0, 2.0),
            slice_spacing=2.0,
            origin=(0.0, 0.0, 0.0),
            frame_of_reference_uid=for_uid,
        ),
        ds_dir / "rtdose.dcm",
    )
    polys = [rect_contour_lps(ct.image.geometry, k, (2.5, 8.5), (2.5, 8.5)) for k in range(1, 5)]
    save_rt_dataset(
        build_synthetic_rtstruct([(1, "PTV_55", "PTV", polys)], frame_of_reference_uid=for_uid),
        ds_dir / "rtstruct.dcm",
    )
    # Mismatched-FoR SEG triggers seg_frame_of_reference_mismatch warning
    import pydicom

    ct0 = pydicom.dcmread(sorted(ds_dir.glob("*.dcm"))[0])
    _write_studio_binary_seg_fixture(
        ds_dir / "seg_mismatch.dcm",
        for_uid="1.2.3.999999",
        study_uid=str(ct0.StudyInstanceUID),
        shape=(8, 16, 16),
        origin_xy=(0.0, 0.0),
        slice_z=[float(k) for k in range(8)],
        pixel_spacing=[1.0, 1.0],
        labels=["GTV-1"],
    )

    ws_live = StudioWorkspace(
        build_demo_session(),
        preset_key="rt_demo",
        dicom_scanner=_scan_dicom_for_studio,
        dicom_loader=_load_dicom_for_studio,
        slicer_exporter=_export_case_for_slicer_from_studio,
    )
    ws_live.load_dicom_directory(str(ds_dir), case_id="PROV_01", recursive=False)
    expected_sha = ws_live.session.case_manifests_payload()[0]["inputs"]["source_files_sha256"]
    assert expected_sha

    # Export from live session
    live_out = tmp_path / "live_export"
    ws_live.export_case_for_slicer("PROV_01", str(live_out))
    live_manifest = json.loads((live_out / "case.manifest.json").read_text(encoding="utf-8"))
    live_codes = {f["code"] for f in live_manifest["findings"]}
    assert "rtdose_resampled_to_reference_grid" in live_codes
    assert "seg_frame_of_reference_mismatch" in live_codes
    assert live_manifest["outputs"]["dose"]["resampled_to_reference_grid"] is True
    assert live_manifest["inputs"]["source_files_sha256"] == expected_sha
    assert "PTV_55" in live_manifest["outputs"]["dvhs"]
    assert live_manifest["outputs"]["dvhs"]["PTV_55"]["mean_gy"] == pytest.approx(55.0, abs=1e-3)

    # Save & reload via StudioSession.save / load (manifests now live in _cached_sections)
    saved_dir = tmp_path / "saved_prov"
    ws_live.session.save(saved_dir)
    reloaded = StudioSession.load(saved_dir)
    assert reloaded.case_manifests == ()
    assert reloaded.case_manifests_payload()

    ws_reloaded = StudioWorkspace(
        reloaded,
        preset_key="saved_session",
        slicer_exporter=_export_case_for_slicer_from_studio,
    )
    rel_out = tmp_path / "reloaded_export"
    ws_reloaded.export_case_for_slicer("PROV_01", str(rel_out))
    rel_manifest = json.loads((rel_out / "case.manifest.json").read_text(encoding="utf-8"))
    rel_codes = {f["code"] for f in rel_manifest["findings"]}
    assert "rtdose_resampled_to_reference_grid" in rel_codes
    assert "seg_frame_of_reference_mismatch" in rel_codes
    assert rel_manifest["outputs"]["dose"]["resampled_to_reference_grid"] is True
    assert rel_manifest["inputs"]["source_files_sha256"] == expected_sha
    assert rel_manifest["outputs"]["dvhs"] == live_manifest["outputs"]["dvhs"]


def test_studio_append_onto_reloaded_session_and_colon_roi_names(tmp_path: Path) -> None:
    """Reloaded append preserves cached sections (CA-002) and colon ROIs prefix cleanly (CA-003)."""
    pytest.importorskip("nibabel")
    from fixtures.rt import (
        build_synthetic_rtdose,
        build_synthetic_rtstruct,
        rect_contour_lps,
        save_rt_dataset,
    )
    from pynumbra.imaging import SyntheticCTSpec, load_ct_series, write_synthetic_ct_series

    def _make_study(folder: Path, rois: list[str], dose_gy: float) -> None:
        shape = (5, 12, 12)
        write_synthetic_ct_series(folder, spec=SyntheticCTSpec(shape=shape))
        ct = load_ct_series(folder)
        for_uid = ct.image.geometry.frame_of_reference_uid
        assert for_uid is not None
        polys = [
            rect_contour_lps(ct.image.geometry, k, (2.5, 6.5), (2.5, 6.5)) for k in range(1, 3)
        ]
        save_rt_dataset(
            build_synthetic_rtstruct(
                [(idx + 1, name, "PTV", polys) for idx, name in enumerate(rois)],
                frame_of_reference_uid=for_uid,
            ),
            folder / "rtstruct.dcm",
        )
        save_rt_dataset(
            build_synthetic_rtdose(
                np.full(shape, dose_gy, dtype=np.float64),
                pixel_spacing=(ct.image.geometry.spacing[2], ct.image.geometry.spacing[1]),
                slice_spacing=ct.image.geometry.spacing[0],
                origin=(
                    float(ct.image.geometry.origin[0]),
                    float(ct.image.geometry.origin[1]),
                    float(ct.image.geometry.origin[2]),
                ),
                frame_of_reference_uid=for_uid,
            ),
            folder / "rtdose.dcm",
        )

    case1_dir = tmp_path / "case1"
    case2_dir = tmp_path / "case2"
    _make_study(case1_dir, ["PTV:Boost", "CASE_2:PTV"], dose_gy=40.0)
    _make_study(case2_dir, ["PTV", "PTV:Boost"], dose_gy=60.0)

    expected_keys = {
        "CASE_1:PTV:Boost",
        "CASE_1:CASE_2:PTV",
        "CASE_2:PTV",
        "CASE_2:PTV:Boost",
    }

    # 1) Live append: colon-containing ROIs never collide or stay unprefixed
    ws_live = StudioWorkspace(
        build_demo_session(),
        preset_key="rt_demo",
        dicom_scanner=_scan_dicom_for_studio,
        dicom_loader=_load_dicom_for_studio,
        slicer_exporter=_export_case_for_slicer_from_studio,
    )
    ws_live.load_dicom_directory(str(case1_dir), case_id="CASE_1", recursive=False)
    ws_live.load_dicom_directory(str(case2_dir), case_id="CASE_2", append=True, recursive=False)
    live_dvhs = ws_live.session.analytics_payload()["dvh_curves"]
    assert set(live_dvhs) == expected_keys
    assert live_dvhs["CASE_1:CASE_2:PTV"]["mean_gy"] == pytest.approx(40.0, abs=1e-3)
    assert live_dvhs["CASE_2:PTV"]["mean_gy"] == pytest.approx(60.0, abs=1e-3)

    # 2) Save CASE_1 alone, reload, then append CASE_2
    ws_one = StudioWorkspace(
        build_demo_session(),
        preset_key="rt_demo",
        dicom_scanner=_scan_dicom_for_studio,
        dicom_loader=_load_dicom_for_studio,
        slicer_exporter=_export_case_for_slicer_from_studio,
    )
    ws_one.load_dicom_directory(str(case1_dir), case_id="CASE_1", recursive=False)
    c1_sha = ws_one.session.case_manifests_payload()[0]["inputs"]["source_files_sha256"]
    saved_c1 = tmp_path / "saved_c1"
    ws_one.session.save(saved_c1)
    reloaded_c1 = StudioSession.load(saved_c1)
    assert reloaded_c1.manifests == ()
    assert reloaded_c1.case_manifests == ()
    assert reloaded_c1.dvh_curves == {}

    ws_rel = StudioWorkspace(
        reloaded_c1,
        preset_key="saved_session",
        dicom_scanner=_scan_dicom_for_studio,
        dicom_loader=_load_dicom_for_studio,
        slicer_exporter=_export_case_for_slicer_from_studio,
    )
    ov = ws_rel.load_dicom_directory(str(case2_dir), case_id="CASE_2", append=True, recursive=False)
    assert ov["n_cases"] == 2
    assert ov["n_manifests"] == 2
    assert ov["n_case_manifests"] == 2
    rel_dvhs = ws_rel.session.analytics_payload()["dvh_curves"]
    assert set(rel_dvhs) == expected_keys
    assert rel_dvhs["CASE_1:CASE_2:PTV"]["mean_gy"] == pytest.approx(40.0, abs=1e-3)
    assert rel_dvhs["CASE_2:PTV"]["mean_gy"] == pytest.approx(60.0, abs=1e-3)

    # Exporting CASE_1 from the reloaded+appended session still preserves CASE_1 provenance
    c1_out = tmp_path / "c1_after_append_export"
    ws_rel.export_case_for_slicer("CASE_1", str(c1_out))
    c1_manifest = json.loads((c1_out / "case.manifest.json").read_text(encoding="utf-8"))
    assert c1_manifest["inputs"]["source_files_sha256"] == c1_sha
    assert set(c1_manifest["outputs"]["dvhs"]) == {"PTV:Boost", "CASE_2:PTV"}

    # Round-trip save & load of the reloaded+appended session
    saved_both = tmp_path / "saved_both"
    ws_rel.session.save(saved_both)
    reloaded_both = StudioSession.load(saved_both)
    both_ov = reloaded_both.overview_dict()
    assert both_ov["n_cases"] == 2
    assert both_ov["n_manifests"] == 2
    assert both_ov["n_case_manifests"] == 2
    assert set(reloaded_both.analytics_payload()["dvh_curves"]) == expected_keys


def test_brain_fusion_rejects_non_four_channel_and_zero_branch_skips_t1c_enc() -> None:
    """_BrainFusionSegClsNet rejects !=4 channels and avoids t1c_enc when all branches are off."""
    torch = pytest.importorskip("torch")

    from pynumbra.errors import ContractViolationError
    from pynumbra.studio.workspace import _make_torch_brain_fusion_adapter

    adp = _make_torch_brain_fusion_adapter()
    mod = adp.module
    for bad_ch in (1, 2, 3, 5):
        bad_x = torch.zeros((1, bad_ch, 4, 8, 8), dtype=torch.float32)
        with pytest.raises(ContractViolationError, match="4 explicit channels"):
            mod(bad_x)

    # All-False branches must produce zero fusion vector without invoking t1c_enc.
    called_t1c = False

    def _spy_t1c(_m: Any, _inp: Any, _out: Any) -> None:
        nonlocal called_t1c
        called_t1c = True

    handle = mod.t1c_enc.register_forward_hook(_spy_t1c)
    try:
        mod.active_branches = {
            "t1c_mri": False,
            "flair_mri": False,
            "rcbv_perfusion": False,
            "clinical_history": False,
        }
        x4 = torch.ones((1, 4, 4, 8, 8), dtype=torch.float32)
        out = mod(x4)
    finally:
        handle.remove()

    assert called_t1c is False
    assert out.shape == (1, 2, 4, 8, 8)
    assert mod.latest_fusion_vec == [0.0, 0.0, 0.0, 0.0]
    assert all(v == 0.0 for v in mod.latest_branch_norms.values())


def test_studio_multimodal_branch_gating_no_copy_persistence_and_422(tmp_path: Path) -> None:
    """Verify strict zero-copy gating, present-only baseline, toggle persistence, and HTTP 422."""
    pytest.importorskip("torch")
    from pynumbra import SpatialGeometry, SpatialImage, StudioCaseBundle
    from pynumbra.errors import CapabilityError, InputError
    from pynumbra.imaging import SyntheticCTSpec, write_synthetic_ct_series

    brain_sess = build_brain_multimodal_session()
    ws = StudioWorkspace(brain_sess, preset_key="brain_rn_multimodal")
    adapter = ws.active_adapter

    # BRAIN_03 lacks rcbv_perfusion: slot 2 must be all zeros, never a copy of t1c_mri.
    b3 = brain_sess.cases["BRAIN_03"]
    assert b3.modalities_present["rcbv_perfusion"] is False
    model_in_b3, *_ = ws._model_input_with_slices(b3, adapter)
    assert isinstance(model_in_b3, np.ndarray)
    assert model_in_b3.shape[0] == 4
    assert np.all(model_in_b3[2] == 0.0)
    assert not np.array_equal(model_in_b3[2], b3.image.array)
    # Present t1c_mri and flair_mri remain populated.
    assert not np.all(model_in_b3[0] == 0.0)
    assert not np.all(model_in_b3[1] == 0.0)

    ov_b3 = ws.explorer_overview(case_id="BRAIN_03")
    assert ov_b3["compatible_with_case"] is True
    assert ov_b3["branch_present"]["rcbv_perfusion"] is False
    assert ov_b3["branch_provenance"]["rcbv_perfusion"] == "missing"
    assert ov_b3["branch_provenance"]["clinical_history"] == "synthetic_broadcast_tensor"
    assert ov_b3["branch_simulated"]["clinical_history"] is True
    assert ov_b3["active_branches"]["rcbv_perfusion"] is False
    assert ov_b3["branch_norms"]["rcbv_perfusion"] == 0.0

    # BRAIN_03 baseline uses present-only modalities (not all-True).
    probe_same = ws.explorer_multimodal_probe(
        "BRAIN_03",
        active_modalities={
            "t1c_mri": True,
            "flair_mri": True,
            "rcbv_perfusion": False,
            "clinical_history": True,
        },
    )
    assert probe_same["fusion_l2_shift"] == pytest.approx(0.0)
    assert probe_same["seg_prob_delta"] == pytest.approx(0.0)
    assert probe_same["recurrence_prob_delta"] == pytest.approx(0.0)
    assert probe_same["active_branches"]["rcbv_perfusion"] is False
    assert probe_same["branch_norms"]["rcbv_perfusion"] == 0.0

    # Enabling an absent branch or passing unknown/non-bool values fails loudly.
    with pytest.raises(InputError, match="absent modality branch"):
        ws.explorer_multimodal_probe("BRAIN_03", active_modalities={"rcbv_perfusion": True})
    with pytest.raises(InputError, match="Unknown multimodal branch"):
        ws.explorer_multimodal_probe("BRAIN_03", active_modalities={"pet_fdg": True})
    for bad_val in ("false", 1, None):
        with pytest.raises(InputError, match="must be a bool"):
            ws.explorer_multimodal_probe(
                "BRAIN_03",
                active_modalities={"flair_mri": bad_val},  # type: ignore[dict-item]
            )

    # Baseline evaluate_active_model records effective active_modalities in RunManifest.
    eval_base = ws.evaluate_active_model(case_ids=["BRAIN_03"])
    base_params = eval_base["manifest"]["parameters"]
    assert base_params["active_modalities_by_case"]["BRAIN_03"] == {
        "t1c_mri": True,
        "flair_mri": True,
        "rcbv_perfusion": False,
        "clinical_history": True,
    }
    base_short_hash = eval_base["manifest"]["run_id"].rsplit("_", 1)[-1]
    base_digest = eval_base["manifest"]["outputs"]["output_digests"][
        "case:BRAIN_03:prediction_mask"
    ]

    # Toggling flair_mri off persists across overview, layer maps, ablation, occlusion, evaluate.
    probe_off = ws.explorer_multimodal_probe("BRAIN_03", active_modalities={"flair_mri": False})
    assert probe_off["fusion_l2_shift"] > 0.0
    assert probe_off["active_branches"]["flair_mri"] is False
    assert probe_off["branch_norms"]["flair_mri"] == 0.0

    ov_after = ws.explorer_overview(case_id="BRAIN_03")
    assert ov_after["active_branches"]["flair_mri"] is False
    assert ov_after["branch_norms"]["flair_mri"] == 0.0

    ws.explorer_layer_maps("BRAIN_03", "fusion_conv", slice_index=10)
    assert adapter.module.active_branches["flair_mri"] is False  # type: ignore[attr-defined]
    ws.explorer_ablate_channels("BRAIN_03", layer_name="fusion_conv", channels=[0], slice_index=10)
    assert adapter.module.active_branches["flair_mri"] is False  # type: ignore[attr-defined]
    ws.explorer_occlude_region("BRAIN_03", s=10, r=20, c=20, radius=2, fill_value=0.0)
    assert adapter.module.active_branches["flair_mri"] is False  # type: ignore[attr-defined]
    eval_off = ws.evaluate_active_model(case_ids=["BRAIN_03"])
    assert adapter.module.active_branches["flair_mri"] is False  # type: ignore[attr-defined]
    off_params = eval_off["manifest"]["parameters"]
    assert off_params["active_modalities_by_case"]["BRAIN_03"] == {
        "t1c_mri": True,
        "flair_mri": False,
        "rcbv_perfusion": False,
        "clinical_history": True,
    }
    off_short_hash = eval_off["manifest"]["run_id"].rsplit("_", 1)[-1]
    off_digest = eval_off["manifest"]["outputs"]["output_digests"]["case:BRAIN_03:prediction_mask"]
    assert off_short_hash != base_short_hash
    assert off_digest != base_digest
    # Provenance flags stay preserved after explorer_overview and evaluate_active_model.
    assert ws.session.is_synthetic_demo is True
    assert ws.session.interventions_payload()["modality_ablation_meta"]["case_id"] == "BRAIN_01"

    # Switching preset clears persisted per-case branch toggles.
    ws.switch_preset("brain_rn_multimodal")
    ov_reset = ws.explorer_overview(case_id="BRAIN_03")
    assert ov_reset["active_branches"]["flair_mri"] is True
    assert ov_reset["active_branches"]["rcbv_perfusion"] is False

    # MR-only DICOM-style case mirroring DICOM_CASE_01 (no brain branch keys).
    mr_geom = SpatialGeometry(
        shape=(6, 16, 16), affine=np.diag([2.0, 1.0, 1.0, 1.0]), coordinate_system="LPS"
    )
    mr_arr = np.full((6, 16, 16), 120.0, dtype=np.float32)
    mr_case = StudioCaseBundle(
        case_id="DICOM_CASE_01",
        image=SpatialImage(array=mr_arr, geometry=mr_geom, intensity_unit="mr"),
        modalities_present={"mr": True},
    )
    mr_sess = StudioSession(title="MR Only", cases={"DICOM_CASE_01": mr_case})
    assert mr_sess.is_synthetic_demo is False
    ws_mr = StudioWorkspace(
        mr_sess,
        preset_key="dicom_study",
        default_model_key="multimodal_fusion",
        dicom_scanner=_scan_dicom_for_studio,
        dicom_loader=_load_dicom_for_studio,
    )
    mr_in, *_ = ws_mr._model_input_with_slices(mr_case, ws_mr.active_adapter)
    assert isinstance(mr_in, np.ndarray)
    assert mr_in.shape == (4, 6, 16, 16)
    assert np.all(mr_in == 0.0)

    mr_ov = ws_mr.explorer_overview(case_id="DICOM_CASE_01")
    assert mr_ov["compatible_with_case"] is False
    assert all(v is False for v in mr_ov["branch_present"].values())
    assert all(v is False for v in mr_ov["active_branches"].values())
    assert all(v == 0.0 for v in mr_ov["branch_norms"].values())

    with pytest.raises(CapabilityError):
        ws_mr.explorer_multimodal_probe("DICOM_CASE_01", active_modalities={"t1c_mri": False})
    with pytest.raises(CapabilityError):
        ws_mr.evaluate_active_model(case_ids=["DICOM_CASE_01"])

    server = create_studio_server(ws_mr, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        code, _, _ = _http_post(
            f"{base}/api/explorer/multimodal-probe",
            {"case_id": "DICOM_CASE_01", "active_modalities": {"t1c_mri": False}},
        )
        assert code == 422
        code, _, _ = _http_post(
            f"{base}/api/workspace/evaluate",
            {"case_ids": ["DICOM_CASE_01"]},
        )
        assert code == 422
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # Non-append load_dicom_directory clears per-case toggles; CT-only DICOM case is zero-branch.
    ct_dir = tmp_path / "ct_clear_toggles"
    write_synthetic_ct_series(ct_dir, spec=SyntheticCTSpec(shape=(4, 16, 16)))
    ws_with_loader = StudioWorkspace(
        brain_sess,
        preset_key="brain_rn_multimodal",
        dicom_scanner=_scan_dicom_for_studio,
        dicom_loader=_load_dicom_for_studio,
    )
    # HTTP rejects non-boolean active_modalities entries with HTTP 400 (no silent coercion).
    srv_bool = create_studio_server(ws_with_loader, host="127.0.0.1", port=0)
    bool_base = f"http://127.0.0.1:{int(srv_bool.server_address[1])}"
    bool_thread = threading.Thread(target=srv_bool.serve_forever, daemon=True)
    bool_thread.start()
    try:
        for bad_val in ("false", 1, None):
            code, _, _ = _http_post(
                f"{bool_base}/api/explorer/multimodal-probe",
                {"case_id": "BRAIN_03", "active_modalities": {"flair_mri": bad_val}},
            )
            assert code == 400
    finally:
        srv_bool.shutdown()
        srv_bool.server_close()
        bool_thread.join(timeout=2)

    ws_with_loader.explorer_multimodal_probe("BRAIN_03", active_modalities={"flair_mri": False})
    assert "BRAIN_03" in ws_with_loader._active_modalities_by_case
    ov_load = ws_with_loader.load_dicom_directory(str(ct_dir), case_id="CT_NEW_01", recursive=False)
    assert ws_with_loader._active_modalities_by_case == {}
    assert ws_with_loader.session.is_synthetic_demo is False
    # UC-024: loading single-modality CT auto-switches away from incompatible multimodal_fusion.
    assert ws_with_loader.status_dict()["active_model_key"] == "pytorch_3d_cnn"
    assert ov_load["adapter_switch"]["previous_model_key"] == "multimodal_fusion"
    assert ov_load["adapter_switch"]["active_model_key"] == "pytorch_3d_cnn"

    # Explicitly switch back to multimodal_fusion to verify zero-branch guards (UC-022).
    ct_ov = ws_with_loader.run_model_on_case("multimodal_fusion", case_id="CT_NEW_01")
    ct_case = ws_with_loader.session.cases["CT_NEW_01"]
    ct_in, *_ = ws_with_loader._model_input_with_slices(ct_case, ws_with_loader.active_adapter)
    assert isinstance(ct_in, np.ndarray)
    assert ct_in.shape == (4, 4, 16, 16)
    assert np.all(ct_in == 0.0)
    assert ct_ov["compatible_with_case"] is False
    assert ct_ov["cls_probs"] is None
    assert ct_ov["baseline_mean_prob"] is None
    assert ct_ov["baseline_prob_slice"] is None
    assert ct_ov["executed_graph"] is None
    assert ct_ov["layers"] == []
    assert all(v is False for v in ct_ov["branch_present"].values())
    assert all(v is False for v in ct_ov["active_branches"].values())
    assert all(v == 0.0 for v in ct_ov["branch_norms"].values())
    with pytest.raises(CapabilityError):
        ws_with_loader.explorer_layer_maps("CT_NEW_01", "fusion_conv")
    with pytest.raises(CapabilityError):
        ws_with_loader.explorer_ablate_channels("CT_NEW_01", layer_name="fusion_conv", channels=[0])
    with pytest.raises(CapabilityError):
        ws_with_loader.explorer_occlude_region("CT_NEW_01", s=2, r=8, c=8, radius=2, fill_value=0.0)
    with pytest.raises(CapabilityError):
        ws_with_loader.explorer_multimodal_probe("CT_NEW_01", active_modalities={"t1c_mri": False})
    with pytest.raises(CapabilityError):
        ws_with_loader.evaluate_active_model(case_ids=["CT_NEW_01"])


def test_studio_demo_metrics_realistic_provenance_roundtrip_and_ui_contract(
    tmp_path: Path,
) -> None:
    """Demo sessions have realistic imperfect deterministic metrics, provenance, and UI labels."""
    from importlib import resources

    for factory, expected_case in (
        (build_demo_session, "DEMO_01"),
        (build_brain_multimodal_session, "BRAIN_01"),
    ):
        s1 = factory()
        s2 = factory()
        assert s1.is_synthetic_demo is True
        assert s1.overview_dict() == s2.overview_dict()
        assert s1.analytics_payload() == s2.analytics_payload()
        assert s1.interventions_payload() == s2.interventions_payload()

        an = s1.analytics_payload()
        assert an["dose_evaluation"]["global_mae_gy"] > 0.0
        assert an["dose_evaluation"]["dvh_score_gy"] > 0.0
        assert 0.65 <= an["classification"]["auroc"] < 1.0
        assert 0.65 <= an["survival"]["c_index"] < 1.0

        meta = s1.interventions_payload()["modality_ablation_meta"]
        assert meta["scope"] == "single_case"
        assert meta["case_id"] == expected_case
        assert meta["is_heuristic"] is True
        assert meta["is_synthetic_demo"] is True
        assert meta["target_unit"]
        assert meta["baseline_score"] == pytest.approx(
            s1.interventions_payload()["modality_ablation"]["baseline_score"]
        )

        out_dir = tmp_path / f"roundtrip_{expected_case}"
        s1.save(out_dir)
        reloaded = StudioSession.load(out_dir)
        assert reloaded.is_synthetic_demo is True
        assert reloaded.overview_dict() == s1.overview_dict()
        assert reloaded.interventions_payload() == s1.interventions_payload()

        # Legacy session.json without provenance fields defaults is_synthetic_demo=False.
        legacy_path = out_dir / "session.json"
        raw = json.loads(legacy_path.read_text(encoding="utf-8"))
        raw.pop("is_synthetic_demo", None)
        raw.pop("modality_ablation_meta", None)
        if isinstance(raw.get("interventions"), dict):
            raw["interventions"].pop("modality_ablation_meta", None)
        legacy_json = out_dir / "legacy_session.json"
        legacy_json.write_text(json.dumps(raw), encoding="utf-8")
        legacy = StudioSession.load(legacy_json)
        assert legacy.is_synthetic_demo is False
        assert legacy.overview_dict()["is_synthetic_demo"] is False
        assert legacy.interventions_payload()["modality_ablation_meta"] is None

        # Non-boolean is_synthetic_demo in session.json raises ContractViolationError.
        from pynumbra.errors import ContractViolationError

        for bad_flag in ("true", 1, None):
            bad_raw = dict(raw)
            bad_raw["is_synthetic_demo"] = bad_flag
            bad_json = out_dir / "bad_flag_session.json"
            bad_json.write_text(json.dumps(bad_raw), encoding="utf-8")
            with pytest.raises(ContractViolationError, match="is_synthetic_demo"):
                StudioSession.load(bad_json)

    # modality_ablation_meta alone must not set has_interventions=True.
    from pynumbra import SpatialGeometry, SpatialImage, StudioCaseBundle

    empty_case = StudioCaseBundle(
        case_id="META_ONLY",
        image=SpatialImage(
            array=np.zeros((2, 4, 4), dtype=np.float32),
            geometry=SpatialGeometry(shape=(2, 4, 4), affine=np.eye(4), coordinate_system="LPS"),
            intensity_unit="HU",
        ),
    )
    meta_only_sess = StudioSession(
        title="Meta Only",
        cases={"META_ONLY": empty_case},
        modality_ablation_meta={"case_id": "META_ONLY", "scope": "single_case"},
    )
    assert meta_only_sess.overview_dict()["has_interventions"] is False

    html = (
        resources.files("pynumbra.studio")
        .joinpath("_static/index.html")
        .read_text(encoding="utf-8")
    )
    assert "PyNumbra Studio" in html
    assert "./assets/" in html


def test_studio_tab5_analytics_curves_roundtrip_workspace_and_ui_contract(
    tmp_path: Path,
) -> None:
    """Tab 5 diagnostic/prognostic curves persist, survive workspace ops, and match UI keys."""
    from pynumbra import SpatialGeometry, SpatialImage, StudioCaseBundle

    expected_keys = (
        "classification_curves",
        "classification_ci",
        "kaplan_meier",
        "competing_risks",
        "decision_curve",
    )

    for label, builder in (
        ("rt_demo", build_demo_session),
        ("brain_rn_multimodal", build_brain_multimodal_session),
    ):
        sess = builder()
        assert sess.is_synthetic_demo is True
        an = sess.analytics_payload()
        for key in expected_keys:
            assert an[key] is not None, f"{label} missing analytics[{key!r}]"
        # Strict RFC 8259 JSON (no NaN/Infinity anywhere in analytics payload)
        json.dumps(an, allow_nan=False)

        assert an["classification_curves"]["roc_thresholds"][0] is None
        assert len(an["classification_curves"]["fpr"]) >= 2
        assert len(an["classification_curves"]["precision"]) >= 2
        assert an["classification_ci"]["auroc_ci_low"] is not None
        assert an["kaplan_meier"]["time_unit"] == "months"
        assert len(an["kaplan_meier"]["at_risk_table"]) >= 2
        assert an["competing_risks"]["n_competing_events"] > 0
        assert any(
            f["code"] == "naive_km_competing_risk_upward_bias"
            for f in an["competing_risks"]["findings"]
        )
        assert len(an["decision_curve"]["thresholds"]) >= 5

        out_dir = tmp_path / label
        sess.save(out_dir)
        reloaded = StudioSession.load(out_dir)
        assert reloaded.overview_dict() == sess.overview_dict()
        assert reloaded.analytics_payload() == an

        # Legacy session compatibility (missing all 5 curve fields & is_synthetic_demo)
        legacy_raw = json.loads((out_dir / "session.json").read_text(encoding="utf-8"))
        legacy_raw.pop("is_synthetic_demo", None)
        for key in expected_keys:
            legacy_raw["analytics"].pop(key, None)
        legacy_json = out_dir / "legacy_session.json"
        legacy_json.write_text(json.dumps(legacy_raw), encoding="utf-8")
        legacy = StudioSession.load(legacy_json)
        assert legacy.is_synthetic_demo is False
        legacy_an = legacy.analytics_payload()
        for key in expected_keys:
            assert legacy_an[key] is None

        # StudioWorkspace._replace_session_analysis & evaluate_active_model preserve all 5 fields
        # on both live and reloaded sessions.
        for src_name, src_sess in (("live", sess), ("reloaded", reloaded)):
            ws = StudioWorkspace(src_sess, preset_key=label)
            ws._replace_session_analysis(  # pyright: ignore[reportPrivateUsage]
                case_id=next(iter(sorted(src_sess.cases))),
                model_spec=src_sess.model_spec,
                executed_graph=src_sess.executed_graph,
                ch_diag=src_sess.channel_diagnostics,
            )
            after_replace = ws.session.analytics_payload()
            for key in expected_keys:
                assert after_replace[key] == an[key], (
                    f"{label}/{src_name} _replace_session_analysis dropped {key!r}"
                )
            ws.evaluate_active_model()
            after_eval = ws.session.analytics_payload()
            for key in expected_keys:
                assert after_eval[key] == an[key], (
                    f"{label}/{src_name} evaluate_active_model dropped {key!r}"
                )

    # Session without classification_ci leaves CI honestly absent (None)
    tiny_case = StudioCaseBundle(
        case_id="NO_CI_01",
        image=SpatialImage(
            array=np.zeros((2, 4, 4), dtype=np.float32),
            geometry=SpatialGeometry(shape=(2, 4, 4), affine=np.eye(4), coordinate_system="LPS"),
            intensity_unit="HU",
        ),
    )
    no_ci_sess = StudioSession(title="No CI", cases={"NO_CI_01": tiny_case})
    assert no_ci_sess.analytics_payload()["classification_ci"] is None

    # Live HTTP /api/analytics returns all 5 curve payloads
    demo = build_demo_session()
    server = create_studio_server(demo, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        st, _, raw = _http_get(f"http://127.0.0.1:{server.server_port}/api/analytics")
        assert st == 200
        http_an = json.loads(raw.decode("utf-8"))
        for key in expected_keys:
            assert http_an[key] is not None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # Backend analytics contracts (DVH target selection, KM at-risk reconciliation)
    # Legacy inline-HTML/SVG scrapes removed after Studio v2 React migration (M2 adds chart tests).
    from pynumbra.studio.session import _select_dvh_reference_roi, _summarize_km_at_risk

    rt_an = build_demo_session().analytics_payload()
    br_an = build_brain_multimodal_session().analytics_payload()
    assert rt_an["dvh_reference_roi"] == "PTV"
    assert br_an["dvh_reference_roi"] == "SRS_Target"
    assert _select_dvh_reference_roi(["OAR_SpinalCord", "Brainstem_OAR"]) is None
    assert _select_dvh_reference_roi(["DEMO_01:OAR_Cord", "DEMO_01:PTV"]) == "DEMO_01:PTV"
    assert _select_dvh_reference_roi(["PTV_54", "PTV_60"]) is None
    assert _select_dvh_reference_roi(["PTV_OAR_avoid"]) is None

    # CA-002: KM at-risk summary reconciles exact events & censorings (exact & binned)
    rt_ar = rt_an["kaplan_meier_at_risk_summary"]
    assert len(rt_ar) == len(rt_an["kaplan_meier"]["at_risk_table"]) == 11
    assert all(not r["is_binned"] for r in rt_ar)
    assert sum(r["n_events"] for r in rt_ar) == rt_an["kaplan_meier"]["n_events"] == 5
    assert sum(r["n_censored"] for r in rt_ar) == rt_an["kaplan_meier"]["n_censored"] == 5

    from pynumbra import compute_kaplan_meier

    big_km = compute_kaplan_meier(
        list(range(1, 37)),
        [1 if i % 2 == 0 else 0 for i in range(36)],
    ).to_dict()
    big_summary = _summarize_km_at_risk(big_km)
    assert big_summary is not None
    assert len(big_summary) == 12
    assert all(r["is_binned"] for r in big_summary)
    assert sum(r["n_events"] for r in big_summary) == 18
    assert sum(r["n_censored"] for r in big_summary) == 18


def test_studio_findings_banners_treat_critical_as_banner() -> None:
    """Backend preserves all finding severities; React FindingsDrawer test covers rendering."""
    from pynumbra.core.findings import Finding

    severities = ("info", "warning", "error", "critical")
    serialized = [
        Finding(code=f"code_{s}", severity=s, message=f"msg {s}").to_dict() for s in severities
    ]
    assert [f["severity"] for f in serialized] == list(severities)
    drawer_path = Path("studio-ui/src/components/FindingsDrawer.tsx")
    if drawer_path.is_file():
        src = drawer_path.read_text(encoding="utf-8")
        for sev in severities:
            assert f'"{sev}"' in src


def test_studio_session_tabular_only_roundtrip_and_empty_rejection(tmp_path: Path) -> None:
    from pynumbra.errors import ContractViolationError, InputError

    # Both cases and tabular_cohort empty still fails loudly with InputError
    with pytest.raises(InputError, match="at least one StudioCaseBundle"):
        StudioSession(title="Empty", cases={})
    with pytest.raises(InputError, match="at least one StudioCaseBundle"):
        StudioSession(title="Empty Tab", cases={}, tabular_cohort={})
    with pytest.raises(ContractViolationError, match="mapping or None"):
        StudioSession(title="Bad Tab", cases={}, tabular_cohort="bad")  # type: ignore[arg-type]

    # Tabular-only session persists cleanly with ZERO .npz files
    tab_payload = {
        "format": "csv",
        "cohort_name": "synth_tab",
        "n_samples": 3,
        "n_patients": 3,
        "n_features_total": 2,
        "has_survival": False,
        "time_unit": None,
        "n_events": None,
        "n_censored": None,
        "has_labels": False,
        "has_scores": False,
        "source_sha256": "a" * 64,
        "modalities": [
            {
                "modality": "tabular",
                "n_samples": 3,
                "n_features": 2,
                "overall_missing_fraction": 0.0,
                "n_lineage_steps": 1,
                "lineage": [],
                "features": [],
            }
        ],
        "subgroup_column": None,
        "subgroup_counts": {},
        "subgroup_distributions": {},
        "rows_truncated": False,
        "n_rows_shown": 0,
        "rows": [],
        "lineage": [],
    }
    sess = StudioSession(
        title="Tabular Only",
        cases={},
        tabular_cohort=tab_payload,
        is_synthetic_demo=False,
    )
    out_dir = tmp_path / "tab_session"
    sess.save(out_dir)
    assert list(out_dir.rglob("*.npz")) == []
    assert not (out_dir / "cases").exists()

    reloaded = StudioSession.load(out_dir)
    assert reloaded.cases == {}
    assert reloaded.tabular_payload() == tab_payload
    assert reloaded.overview_dict() == sess.overview_dict()
    assert reloaded.overview_dict()["has_tabular"] is True
    assert reloaded.overview_dict()["n_cases"] == 0
    assert reloaded.overview_dict()["n_tabular_samples"] == 3
    assert reloaded.full_export_dict()["tabular_cohort"] == tab_payload

    # Legacy session JSON without 'tabular_cohort' loads cleanly with None
    demo = build_demo_session()
    legacy_dir = tmp_path / "legacy_sess"
    demo.save(legacy_dir)
    raw = json.loads((legacy_dir / "session.json").read_text(encoding="utf-8"))
    raw.pop("tabular_cohort", None)
    (legacy_dir / "session.json").write_text(json.dumps(raw), encoding="utf-8")
    legacy_reloaded = StudioSession.load(legacy_dir)
    assert legacy_reloaded.tabular_payload() is None
    assert legacy_reloaded.overview_dict()["has_tabular"] is False

    # _replace_session_analysis preserves tabular_cohort
    ws = StudioWorkspace(sess)
    ws._replace_session_analysis(  # pyright: ignore[reportPrivateUsage]
        case_id="NONE",
        model_spec=None,
        executed_graph=None,
        ch_diag=None,
    )
    assert ws.session.tabular_payload() == tab_payload


def test_studio_tabular_hnsc_tcga_cli_http_privacy_and_422_guards(tmp_path: Path) -> None:
    from pynumbra.cli.main import _load_tabular_for_studio, main
    from pynumbra.errors import CapabilityError

    patient_ids = [f"TCGA-XX-{i:04d}" for i in range(1, 13)]
    raw_unique_keys = [f"hnsc_tcga:{pid}" for pid in patient_ids]
    sequenced_ids = patient_ids[:8]
    clinical_rows: list[dict[str, Any]] = []
    stages = ("Stage II", "Stage III", "Stage IV")
    for idx, pid in enumerate(patient_ids):
        ukey = raw_unique_keys[idx]
        clinical_rows.append(
            {
                "patientId": pid,
                "uniquePatientKey": ukey,
                "clinicalAttributeId": "OS_MONTHS",
                "value": str(4.0 + idx * 3.0),
            }
        )
        clinical_rows.append(
            {
                "patientId": pid,
                "uniquePatientKey": ukey,
                "clinicalAttributeId": "OS_STATUS",
                "value": "1:DECEASED" if idx < 6 else "0:LIVING",
            }
        )
        if idx < 10:
            clinical_rows.append(
                {
                    "patientId": pid,
                    "uniquePatientKey": ukey,
                    "clinicalAttributeId": "DFS_MONTHS",
                    "value": str(3.0 + idx * 2.5),
                }
            )
            clinical_rows.append(
                {
                    "patientId": pid,
                    "uniquePatientKey": ukey,
                    "clinicalAttributeId": "DFS_STATUS",
                    "value": "1:Recurred/Progressed" if idx < 4 else "0:DiseaseFree",
                }
            )
        clinical_rows.append(
            {
                "patientId": pid,
                "uniquePatientKey": ukey,
                "clinicalAttributeId": "CLINICAL_STAGE",
                "value": stages[idx % len(stages)],
            }
        )
        clinical_rows.append(
            {
                "patientId": pid,
                "uniquePatientKey": ukey,
                "clinicalAttributeId": "SEX",
                "value": "Male" if idx % 2 == 0 else "Female",
            }
        )
        if idx < 6:
            clinical_rows.append(
                {
                    "patientId": pid,
                    "uniquePatientKey": ukey,
                    "clinicalAttributeId": "HPV_STATUS_P16",
                    "value": "Positive" if idx % 2 == 0 else "Negative",
                }
            )
        if idx < 8:
            clinical_rows.append(
                {
                    "patientId": pid,
                    "uniquePatientKey": ukey,
                    "clinicalAttributeId": "SMOKING_PACK_YEARS",
                    "value": str(10.0 + idx * 5.0),
                }
            )

    mutations_rows: list[dict[str, Any]] = [
        {"patientId": pid, "gene": {"hugoGeneSymbol": "TP53"}} for pid in sequenced_ids[:4]
    ] + [{"patientId": pid, "gene": {"hugoGeneSymbol": "PIK3CA"}} for pid in sequenced_ids[:2]]
    mrna_rows: list[dict[str, Any]] = [
        {"patientId": pid, "hugoGeneSymbol": "EGFR", "value": float(idx) * 0.5 - 1.0}
        for idx, pid in enumerate(sequenced_ids)
    ]

    hnsc_path = tmp_path / "hnsc_tcga_synth.json"
    hnsc_path.write_text(
        json.dumps(
            {
                "study_id": "hnsc_tcga",
                "patient_ids": patient_ids,
                "sample_by_patient": {pid: f"{pid}-01" for pid in sequenced_ids},
                "clinical": clinical_rows,
                "mutations": mutations_rows,
                "mrna_zscores": mrna_rows,
            }
        ),
        encoding="utf-8",
    )

    # 1. CLI --cbioportal --export-demo path
    export_dir = tmp_path / "hnsc_cli_export"
    rc = main(["studio", "--cbioportal", str(hnsc_path), "--export-demo", str(export_dir)])
    assert rc == 0
    assert list(export_dir.rglob("*.npz")) == []
    cli_sess = StudioSession.load(export_dir)
    assert cli_sess.cases == {}
    assert cli_sess.is_synthetic_demo is False
    ov = cli_sess.overview_dict()
    assert ov["n_cases"] == 0
    assert ov["has_tabular"] is True
    assert ov["n_tabular_samples"] == 12

    # Verify exact clinical/mutation/transcriptomic missingness and survival counts
    tab = cli_sess.tabular_payload()
    assert tab is not None
    assert tab["cohort_name"] == "hnsc_tcga"
    assert tab["n_samples"] == 12
    assert tab["n_patients"] == 12
    assert tab["n_events"] == 6
    assert tab["n_censored"] == 6
    assert tab["has_labels"] is False
    assert tab["has_scores"] is False

    mod_by_name = {m["modality"]: m for m in tab["modalities"]}
    clin_feats = {f["name"]: f for f in mod_by_name["clinical"]["features"]}
    rna_feats = {f["name"]: f for f in mod_by_name["transcriptomics"]["features"]}
    assert clin_feats["HPV_STATUS_P16"]["missing_fraction"] == pytest.approx(6 / 12, abs=1e-4)
    assert clin_feats["SMOKING_PACK_YEARS"]["missing_fraction"] == pytest.approx(4 / 12, abs=1e-4)
    assert rna_feats["EGFR"]["missing_fraction"] == pytest.approx(4 / 12, abs=1e-4)
    assert mod_by_name["mutations"]["overall_missing_fraction"] == pytest.approx(4 / 12, abs=1e-4)

    # Real KM + OS/DFS endpoints + stratified KM; NO fabricated risk scores / C-index / ROC / DCA
    an = cli_sess.analytics_payload()
    assert an["kaplan_meier"] is not None
    assert an["kaplan_meier"]["n_samples"] == 12
    assert an["kaplan_meier"]["n_events"] == 6
    assert an["kaplan_meier"]["time_unit"] == "months"
    assert "OS" in an["survival_endpoints"]
    assert "DFS" in an["survival_endpoints"]
    assert an["survival_endpoints"]["DFS"]["n_samples"] == 10
    assert an["survival_endpoints"]["DFS"]["n_events"] == 4
    assert an["survival_endpoints"]["DFS"]["n_censored"] == 6
    assert "CLINICAL_STAGE" in an["stratified_km"]
    assert "TP53_MUT" in an["stratified_km"]
    assert an["survival"] is None
    assert an["classification"] is None
    assert an["classification_curves"] is None
    assert an["decision_curve"] is None

    # Privacy checks across every serialized payload
    host_dir = str(hnsc_path.resolve().parent)
    for label, payload in (
        ("overview", ov),
        ("tabular", tab),
        ("analytics", an),
        ("manifests", cli_sess.manifests_payload()),
        ("full_export", cli_sess.full_export_dict()),
    ):
        blob = json.dumps(payload, sort_keys=True)
        assert "TCGA-" not in blob, f"Raw TCGA barcode leaked in {label}!"
        assert host_dir not in blob, f"Host directory leaked in {label}!"
        assert str(hnsc_path.resolve()) not in blob, f"Host file path leaked in {label}!"
        for ukey in raw_unique_keys:
            assert ukey not in blob, f"Raw uniquePatientKey leaked in {label}!"

    # CA-003: cohort audit populates from full pseudonymous rows with bounded metadata,
    # while Track B stays null with explicit skip findings when site_col/scores are absent.
    audit = tab["cohort_audit"]
    assert audit["n_rows"] == 12
    assert audit["n_unique_patients"] == 12
    assert audit["sites"] == ["__unspecified__"]
    assert len(audit["metadata_columns"]) <= 25
    assert "EGFR" not in audit["metadata_columns"]
    assert "TP53" not in audit["metadata_columns"]
    assert "CD274" not in audit["metadata_columns"]
    assert tab["cohort_audit_meta"]["metadata_columns_truncated"] is False
    assert an["site_survival"] is None
    assert an["survival_dca"] is None
    assert an["survival_recalibration"] is None
    skip_codes = {f["code"] for f in tab["findings"]}
    assert "site_survival_skipped_no_site_col" in skip_codes
    assert "survival_dca_skipped_missing_scores" in skip_codes
    assert "survival_recalibration_skipped_no_site_col" in skip_codes
    saved_text = (export_dir / "session.json").read_text(encoding="utf-8")
    saved_obj = json.loads(saved_text)
    assert saved_obj["schema_version"] == "2.0"
    assert saved_obj["analytics"]["site_survival"] is None
    assert saved_obj["analytics"]["survival_dca"] is None
    assert saved_obj["analytics"]["survival_recalibration"] is None
    assert saved_obj["tabular_cohort"]["cohort_audit"]["n_rows"] == 12
    assert host_dir not in saved_text
    for raw_key in raw_unique_keys:
        assert raw_key not in saved_text

    # RunManifest records SHA-256 without host paths
    manifests = cli_sess.manifests_payload()
    assert len(manifests) == 1
    assert manifests[0]["workflow"] == "studio.tabular_load"
    assert len(manifests[0]["input_digests"]["source_file_sha256"]) == 64

    # 2. HTTP workspace without tabular_loader returns HTTP 422
    ws_no_tab = StudioWorkspace(build_demo_session())
    with pytest.raises(CapabilityError, match="Tabular/multi-omic cohort loading unavailable"):
        ws_no_tab.load_tabular_cohort(str(hnsc_path))
    srv_no_tab = create_studio_server(ws_no_tab, host="127.0.0.1", port=0)
    port0 = int(srv_no_tab.server_address[1])
    t0 = threading.Thread(target=srv_no_tab.serve_forever, daemon=True)
    t0.start()
    try:
        st, _ct, raw_b = _http_post(
            f"http://127.0.0.1:{port0}/api/workspace/load-tabular",
            {"path": str(hnsc_path)},
        )
        assert st == 422
        assert "Tabular/multi-omic cohort loading unavailable" in json.loads(raw_b)["error"]
    finally:
        srv_no_tab.shutdown()
        srv_no_tab.server_close()
        t0.join(timeout=2.0)

    # 3. HTTP workspace WITH tabular_loader loads synthetic cohort & enforces 422 on imaging routes
    ws = StudioWorkspace(build_demo_session(), tabular_loader=_load_tabular_for_studio)
    status_info = ws.status_dict()
    assert status_info["can_load_tabular"] is True
    assert isinstance(status_info["local_tabular_hints"], list)
    local_hnsc = Path("data/public_validation/cbioportal_hnsc_tcga/hnsc_tcga_sample.json")
    if local_hnsc.is_file():
        assert any(h.endswith("hnsc_tcga_sample.json") for h in status_info["local_tabular_hints"])

    srv = create_studio_server(ws, host="127.0.0.1", port=0)
    port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # Strict validation rejects bad field types with HTTP 400
        for bad_payload in (
            {"path": 123},
            {"path": ""},
            {"path": str(hnsc_path), "format": 99},
            {"path": str(hnsc_path), "time_col": 12},
            {"path": str(hnsc_path), "time_unit": False},
        ):
            st_bad, _ct, _rb = _http_post(f"{base}/api/workspace/load-tabular", bad_payload)
            assert st_bad == 400

        st_load, _ct, load_rb = _http_post(
            f"{base}/api/workspace/load-tabular",
            {"path": str(hnsc_path), "format": "cbioportal"},
        )
        load_ov = json.loads(load_rb)
        assert st_load == 200
        assert load_ov["n_cases"] == 0
        assert load_ov["n_tabular_samples"] == 12
        assert load_ov["is_synthetic_demo"] is False

        st_tab, _ct, tab_rb = _http_get(f"{base}/api/tabular")
        http_tab = json.loads(tab_rb)
        assert st_tab == 200
        assert http_tab["n_samples"] == 12
        assert http_tab["n_events"] == 6
        assert "TCGA-" not in json.dumps(http_tab)
        assert http_tab["cohort_audit"]["n_rows"] == 12
        assert len(http_tab["cohort_audit"]["metadata_columns"]) <= 25
        st_an, _ct, an_rb = _http_get(f"{base}/api/analytics")
        http_an = json.loads(an_rb)
        assert st_an == 200
        assert http_an["site_survival"] is None
        assert http_an["survival_dca"] is None
        assert http_an["survival_recalibration"] is None
        tab_text = tab_rb.decode("utf-8")
        an_text = an_rb.decode("utf-8")
        assert host_dir not in tab_text
        assert host_dir not in an_text
        for raw_key in raw_unique_keys:
            assert raw_key not in tab_text
            assert raw_key not in an_text

        # Imaging-only routes return explicit HTTP 422 (never IndexError / 500)
        for route in ("/api/explorer/overview", "/api/explorer/layer?layer=relu"):
            st_exp, _ct, _rb = _http_get(f"{base}{route}")
            assert st_exp == 422, f"Expected 422 for {route}, got {st_exp}"

        for route, body in (
            ("/api/explorer/ablate-channels", {"layer_name": "relu", "channels": [0]}),
            ("/api/explorer/occlude", {"s": 0, "r": 0, "c": 0, "radius": 2}),
            ("/api/explorer/multimodal-probe", {"active_modalities": {"t1c_mri": True}}),
            ("/api/workspace/evaluate", {}),
            ("/api/workspace/export-slicer", {"case_id": "CASE_0000", "output_dir": str(tmp_path)}),
        ):
            st_img, _ct, err_rb = _http_post(f"{base}{route}", body)
            assert st_img == 422, f"Expected 422 for {route}, got {st_img}: {err_rb!r}"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def test_studio_tabular_csv_cli_curves_subgroup_missingness_and_ui_contract(
    tmp_path: Path,
) -> None:
    from pynumbra.cli.main import main

    csv_path = tmp_path / "prognostic_cohort.csv"
    csv_path.write_text(
        "\n".join(
            [
                "patient_id,age,marker_all_nan,marker_b,os_time,os_event,label,score,cohort_arm",
                "SECRET_MRN_1,60,,1.0,5.0,1,1,0.90,arm_a",
                "SECRET_MRN_2,65,NA,2.0,10.0,1,1,0.75,arm_a",
                "SECRET_MRN_3,70,null,,15.0,0,0,0.40,",
                "SECRET_MRN_4,55,,4.0,20.0,0,0,0.15,arm_b",
                "SECRET_MRN_5,62,NA,5.0,8.0,1,1,0.82,arm_b",
                "SECRET_MRN_6,58,,6.0,25.0,0,0,0.20,arm_a",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    export_dir = tmp_path / "csv_export"
    rc = main(
        [
            "studio",
            "--cohort-csv",
            str(csv_path),
            "--time-col",
            "os_time",
            "--event-col",
            "os_event",
            "--label-col",
            "label",
            "--score-col",
            "score",
            "--subgroup-col",
            "cohort_arm",
            "--patient-col",
            "patient_id",
            "--time-unit",
            "days",
            "--export-demo",
            str(export_dir),
        ]
    )
    assert rc == 0
    sess = StudioSession.load(export_dir)
    assert sess.is_synthetic_demo is False
    tab = sess.tabular_payload()
    assert tab is not None
    assert tab["subgroup_counts"] == {"MISSING": 1, "arm_a": 3, "arm_b": 2}
    feats = {f["name"]: f for f in tab["modalities"][0]["features"]}
    # All-NaN feature emits None stats for strict RFC 8259 JSON
    assert feats["marker_all_nan"]["missing_fraction"] == pytest.approx(1.0)
    assert feats["marker_all_nan"]["mean"] is None
    assert feats["marker_b"]["missing_fraction"] == pytest.approx(1 / 6, abs=1e-4)
    assert feats["marker_b"]["mean"] == pytest.approx(3.6, abs=1e-4)

    an = sess.analytics_payload()
    assert an["kaplan_meier"]["time_unit"] == "days"
    assert an["survival"]["c_index"] == pytest.approx(1.0)
    assert an["classification"]["auroc"] == pytest.approx(1.0)
    assert an["classification_curves"] is not None
    assert an["decision_curve"] is not None

    # Zero raw MRN or host path leakage
    blob = json.dumps(sess.full_export_dict(), sort_keys=True)
    assert "SECRET_MRN_" not in blob
    assert str(tmp_path) not in blob

    # Legacy inline-HTML CSV checks migrated to studio-ui/src/test/LoadDataModal.test.tsx &
    # tests/integration/test_studio_m1_static_and_csv.py.
    from importlib import resources

    html = (
        resources.files("pynumbra.studio")
        .joinpath("_static/index.html")
        .read_text(encoding="utf-8")
    )
    assert "./assets/" in html

    # Verify out-of-[0, 1] raw risk scores still compute Harrell C & AUROC without DCA crash
    raw_csv = tmp_path / "raw_scores.csv"
    raw_csv.write_text(
        "f1,os_time,os_event,label,risk_score\n"
        "1.0,4.0,1,1,2.4\n"
        "2.0,9.0,1,1,1.7\n"
        "3.0,14.0,0,0,-0.6\n"
        "4.0,22.0,0,0,-1.8\n",
        encoding="utf-8",
    )
    raw_export = tmp_path / "raw_scores_export"
    rc_raw = main(
        [
            "studio",
            "--cohort-csv",
            str(raw_csv),
            "--time-col",
            "os_time",
            "--event-col",
            "os_event",
            "--label-col",
            "label",
            "--score-col",
            "risk_score",
            "--export-demo",
            str(raw_export),
        ]
    )
    assert rc_raw == 0
    raw_sess = StudioSession.load(raw_export)
    raw_an = raw_sess.analytics_payload()
    assert raw_an["survival"]["c_index"] == pytest.approx(1.0)
    assert raw_an["classification"]["auroc"] == pytest.approx(1.0)
    assert raw_an["decision_curve"] is None
    raw_codes = {f["code"] for f in raw_sess.manifests_payload()[0]["findings"]}
    assert "dca_skipped_scores_out_of_unit_interval" in raw_codes


def _write_track_b_csv(
    path: Path,
    *,
    with_site: bool,
    in_unit: bool,
    extra_features: int = 0,
) -> None:
    """Write a deterministic 16-row, two-site cohort CSV for Track A/B tests."""
    times = [2.0, 4.0, 6.0, 8.0, 15.0, 18.0, 22.0, 26.0]
    scores_unit = [0.92, 0.85, 0.78, 0.70, 0.35, 0.28, 0.18, 0.10]
    scores_raw = [2.4, 1.7, 1.2, 0.8, -0.6, -0.9, -1.4, -1.8]
    header = ["patient_id"]
    if with_site:
        header.append("site_id")
    header += ["age", "marker_a"]
    header += [f"f_{i:02d}" for i in range(extra_features)]
    header += ["fu_time", "event", "label", "risk_score"]
    lines = [",".join(header)]
    score_values = scores_unit if in_unit else scores_raw
    for site_i, site in enumerate(("site_a", "site_b")):
        for row_i in range(8):
            row = [f"RAW_ID_{site_i}_{row_i}"]
            if with_site:
                row.append(site)
            row.append(str(45 + site_i * 5 + row_i))
            row.append("" if (site_i == 0 and row_i == 3) else f"{row_i}.5")
            row.extend(f"{j}.0" for j in range(extra_features))
            row.extend(
                [
                    str(times[row_i]),
                    "1" if row_i < 4 else "0",
                    "1" if row_i < 4 else "0",
                    str(score_values[row_i]),
                ]
            )
            lines.append(",".join(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_studio_track_a_b_csv_site_col_horizon_roundtrip_and_legacy_reload(
    tmp_path: Path,
) -> None:
    """Track A/B CSV surfacing: site_col, horizon, LSO gating, legacy reload, preservation."""
    from pynumbra import SpatialGeometry, SpatialImage, StudioCaseBundle
    from pynumbra.cli.main import _load_tabular_for_studio

    csv_path = tmp_path / "track_b_sites.csv"
    _write_track_b_csv(csv_path, with_site=True, in_unit=True)
    export_dir = tmp_path / "track_b_export"
    rc = main(
        [
            "studio",
            "--cohort-csv",
            str(csv_path),
            "--time-col",
            "fu_time",
            "--event-col",
            "event",
            "--label-col",
            "label",
            "--score-col",
            "risk_score",
            "--site-col",
            "site_id",
            "--patient-col",
            "patient_id",
            "--survival-horizon",
            "12",
            "--export-demo",
            str(export_dir),
        ]
    )
    assert rc == 0
    assert list(export_dir.rglob("*.npz")) == []
    sess = StudioSession.load(export_dir)
    tab = sess.tabular_payload()
    an = sess.analytics_payload()
    assert tab is not None
    assert tab["survival_horizon"] == pytest.approx(12.0)
    assert tab["horizon_source"] == "explicit"

    audit = tab["cohort_audit"]
    assert audit["n_rows"] == 16
    assert audit["n_unique_cases"] == 16
    assert audit["n_unique_patients"] == 16
    assert audit["sites"] == ["site_a", "site_b"]
    assert audit["cross_site_patient_ids"] == []
    assert audit["placeholder_row_count"] == 0
    assert audit["metadata_columns"] == ["age", "marker_a"]
    assert tab["cohort_audit_meta"]["metadata_columns_truncated"] is False

    ss = an["site_survival"]
    assert ss is not None
    assert ss["n_sites"] == 2
    assert ss["horizon_time"] == pytest.approx(12.0)
    assert ss["horizon_source"] == "explicit"
    assert ss["n_bootstrap"] == 100
    assert ss["seed"] == 0
    assert ss["predicted_survival_source"] == "lso_recalibrated_out_of_sample"
    assert [s["site_id"] for s in ss["site_summaries"]] == ["site_a", "site_b"]
    assert ss["pooled_c_index"] is not None
    assert ss["pooled_oe_ratio"] is not None

    dca = an["survival_dca"]
    assert dca is not None
    assert dca["horizon_source"] == "explicit"
    assert dca["risk_source"] == "score_col_probability"
    assert "observed_event_probability" in dca
    assert "prevalence" not in dca
    assert len(dca["thresholds"]) == 19

    recal = an["survival_recalibration"]
    assert recal is not None
    assert recal["evaluation_mode"] == "leave_site_out_oof"
    assert recal["method"] == "slope_intercept"
    assert recal["horizon_time"] == pytest.approx(12.0)
    assert recal["horizon_source"] == "explicit"
    assert [f["held_out_site"] for f in recal["folds"]] == ["site_a", "site_b"]
    for fold in recal["folds"]:
        assert fold["held_out_site"] not in fold["train_sites"]
        assert fold["n_test"] == 8
        assert fold["recalibrator"]["method"] == "slope_intercept"
        assert fold["calibration"]["n_samples"] == 8
    assert recal["raw_calibration"] is not None
    assert recal["recalibrated_calibration"]["n_samples"] == 16

    export_blob = json.dumps(sess.full_export_dict(), sort_keys=True, allow_nan=False)
    assert "RAW_ID_" not in export_blob
    assert str(tmp_path) not in export_blob
    session_obj = json.loads((export_dir / "session.json").read_text(encoding="utf-8"))
    assert session_obj["schema_version"] == "2.0"
    manifest_outputs = sess.manifests_payload()[0]["outputs"]
    assert manifest_outputs["has_cohort_audit"] is True
    assert manifest_outputs["has_site_survival"] is True
    assert manifest_outputs["has_survival_dca"] is True
    assert manifest_outputs["has_survival_recalibration"] is True

    reloaded = StudioSession.load(export_dir)
    assert reloaded.tabular_payload() == tab
    assert reloaded.analytics_payload() == an
    assert reloaded.full_export_dict() == sess.full_export_dict()
    assert reloaded.overview_dict() == sess.overview_dict()

    # Legacy v2.0 session JSON missing all new optional keys loads with None.
    legacy_raw = json.loads((export_dir / "session.json").read_text(encoding="utf-8"))
    for key in ("site_survival", "survival_dca", "survival_recalibration"):
        legacy_raw["analytics"].pop(key, None)
    legacy_raw["tabular_cohort"].pop("cohort_audit", None)
    legacy_raw["tabular_cohort"].pop("cohort_audit_meta", None)
    legacy_raw["tabular_cohort"].pop("survival_horizon", None)
    legacy_raw["tabular_cohort"].pop("horizon_source", None)
    legacy_path = export_dir / "legacy_v20.json"
    legacy_path.write_text(json.dumps(legacy_raw), encoding="utf-8")
    legacy = StudioSession.load(legacy_path)
    legacy_an = legacy.analytics_payload()
    for key in ("site_survival", "survival_dca", "survival_recalibration"):
        assert legacy_an[key] is None
    legacy_tab = legacy.tabular_payload()
    assert legacy_tab is not None
    assert "cohort_audit" not in legacy_tab
    assert legacy.full_export_dict()["schema_version"] == "2.0"

    # Workspace preservation across _replace_session_analysis and evaluate_active_model.
    ws = StudioWorkspace(sess)
    ws._replace_session_analysis(  # pyright: ignore[reportPrivateUsage]
        case_id="NONE",
        model_spec=None,
        executed_graph=None,
        ch_diag=None,
    )
    after_replace = ws.session.analytics_payload()
    for key in ("site_survival", "survival_dca", "survival_recalibration"):
        assert after_replace[key] == an[key]
    assert ws.session.tabular_payload() == tab

    tiny_case = StudioCaseBundle(
        case_id="EVAL_01",
        image=SpatialImage(
            array=np.zeros((2, 4, 4), dtype=np.float32),
            geometry=SpatialGeometry(shape=(2, 4, 4), affine=np.eye(4), coordinate_system="LPS"),
            intensity_unit="HU",
        ),
    )
    hybrid = StudioSession(
        title="Tabular Plus Imaging",
        cases={"EVAL_01": tiny_case},
        tabular_cohort=tab,
        site_survival=an["site_survival"],
        survival_dca=an["survival_dca"],
        survival_recalibration=an["survival_recalibration"],
    )
    ws_eval = StudioWorkspace(hybrid)
    ws_eval.evaluate_active_model()
    after_eval = ws_eval.session.analytics_payload()
    for key in ("site_survival", "survival_dca", "survival_recalibration"):
        assert after_eval[key] == an[key]
    assert ws_eval.session.tabular_payload() == tab

    # Out-of-unit scores + site_col: LSO recalibrated event risk feeds survival DCA.
    raw_path = tmp_path / "track_b_raw.csv"
    _write_track_b_csv(raw_path, with_site=True, in_unit=False)
    raw_sess = _load_tabular_for_studio(
        str(raw_path),
        fmt="csv",
        time_col="fu_time",
        event_col="event",
        label_col="label",
        score_col="risk_score",
        site_col="site_id",
        patient_col="patient_id",
    )
    raw_tab = raw_sess.tabular_payload()
    raw_an = raw_sess.analytics_payload()
    assert raw_tab is not None
    assert raw_tab["horizon_source"] == "median_followup_default"
    assert raw_tab["survival_horizon"] == pytest.approx(11.5)
    assert raw_an["site_survival"] is not None
    assert raw_an["site_survival"]["horizon_source"] == "median_followup_default"
    assert raw_an["survival_dca"] is not None
    assert raw_an["survival_dca"]["risk_source"] == "lso_recalibrated_event_risk"
    assert raw_an["survival_dca"]["horizon_source"] == "median_followup_default"
    assert raw_an["survival_recalibration"] is not None
    assert raw_an["survival_recalibration"]["raw_calibration"] is None
    assert raw_an["survival_recalibration"]["horizon_source"] == "median_followup_default"
    json.dumps(raw_sess.full_export_dict(), allow_nan=False)

    # CSV without site_col and with out-of-unit scores -> audit populated, Track B skipped.
    plain_path = tmp_path / "track_b_plain.csv"
    _write_track_b_csv(plain_path, with_site=False, in_unit=False)
    plain = _load_tabular_for_studio(
        str(plain_path),
        fmt="csv",
        time_col="fu_time",
        event_col="event",
        label_col="label",
        score_col="risk_score",
        patient_col="patient_id",
    )
    plain_tab = plain.tabular_payload()
    plain_an = plain.analytics_payload()
    assert plain_tab is not None
    assert plain_tab["cohort_audit"]["n_rows"] == 16
    assert plain_tab["cohort_audit"]["sites"] == ["__unspecified__"]
    assert plain_an["site_survival"] is None
    assert plain_an["survival_dca"] is None
    assert plain_an["survival_recalibration"] is None
    plain_codes = {f["code"] for f in plain_tab["findings"]}
    assert "site_survival_skipped_no_site_col" in plain_codes
    assert "survival_dca_skipped_scores_out_of_unit_interval" in plain_codes
    assert "survival_recalibration_skipped_no_site_col" in plain_codes
    assert "RAW_ID_" not in json.dumps(plain.full_export_dict(), sort_keys=True)

    # CA-003: more than 25 sorted feature columns are capped deterministically.
    wide_path = tmp_path / "wide_features.csv"
    _write_track_b_csv(wide_path, with_site=False, in_unit=False, extra_features=30)
    wide = _load_tabular_for_studio(
        str(wide_path),
        fmt="csv",
        time_col="fu_time",
        event_col="event",
        label_col="label",
        score_col="risk_score",
        patient_col="patient_id",
    )
    wide_tab = wide.tabular_payload()
    assert wide_tab is not None
    expected_cols = sorted(["age", "marker_a", *[f"f_{i:02d}" for i in range(30)]])[:25]
    assert wide_tab["cohort_audit"]["metadata_columns"] == expected_cols
    assert wide_tab["cohort_audit_meta"]["n_metadata_columns_total"] == 32
    assert wide_tab["cohort_audit_meta"]["n_metadata_columns_included"] == 25
    assert wide_tab["cohort_audit_meta"]["metadata_columns_truncated"] is True
    assert "cohort_audit_metadata_truncated" in {f["code"] for f in wide_tab["findings"]}


def test_studio_track_a_b_http_validation_and_load(tmp_path: Path) -> None:
    """HTTP load-tabular validates site_col/survival_horizon and surfaces Track A/B payloads."""
    from pynumbra.cli.main import _load_tabular_for_studio

    csv_path = tmp_path / "http_sites.csv"
    _write_track_b_csv(csv_path, with_site=True, in_unit=True)
    initial = _load_tabular_for_studio(
        str(csv_path),
        fmt="csv",
        time_col="fu_time",
        event_col="event",
        label_col="label",
        score_col="risk_score",
        site_col="site_id",
        patient_col="patient_id",
        survival_horizon=12.0,
    )
    ws = StudioWorkspace(initial, tabular_loader=_load_tabular_for_studio)
    srv = create_studio_server(ws, host="127.0.0.1", port=0)
    port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        bad_payloads: list[dict[str, Any]] = [
            {
                "path": str(csv_path),
                "format": "csv",
                "time_col": "fu_time",
                "event_col": "event",
                "site_col": "missing_site",
            },
            {
                "path": str(csv_path),
                "format": "csv",
                "time_col": "fu_time",
                "event_col": "event",
                "survival_horizon": 0,
            },
            {
                "path": str(csv_path),
                "format": "csv",
                "time_col": "fu_time",
                "event_col": "event",
                "survival_horizon": -3.5,
            },
            {
                "path": str(csv_path),
                "format": "csv",
                "time_col": "fu_time",
                "event_col": "event",
                "survival_horizon": float("nan"),
            },
            {
                "path": str(csv_path),
                "format": "csv",
                "time_col": "fu_time",
                "event_col": "event",
                "survival_horizon": float("inf"),
            },
            {
                "path": str(csv_path),
                "format": "csv",
                "time_col": "fu_time",
                "event_col": "event",
                "survival_horizon": "12",
            },
            {
                "path": str(csv_path),
                "format": "csv",
                "time_col": "fu_time",
                "event_col": "event",
                "survival_horizon": True,
            },
            {"path": str(csv_path), "format": "csv", "site_col": 42},
        ]
        for bad_payload in bad_payloads:
            st_bad, _ct, _rb = _http_post(f"{base}/api/workspace/load-tabular", bad_payload)
            assert st_bad == 400, f"Expected HTTP 400 for {bad_payload!r}, got {st_bad}"

        st_load, _ct, load_rb = _http_post(
            f"{base}/api/workspace/load-tabular",
            {
                "path": str(csv_path),
                "format": "csv",
                "time_col": "fu_time",
                "event_col": "event",
                "label_col": "label",
                "score_col": "risk_score",
                "site_col": "site_id",
                "patient_col": "patient_id",
                "survival_horizon": 12.0,
            },
        )
        assert st_load == 200, load_rb.decode("utf-8")[:300]

        st_tab, _ct, tab_rb = _http_get(f"{base}/api/tabular")
        http_tab = json.loads(tab_rb)
        assert st_tab == 200
        assert http_tab["cohort_audit"]["sites"] == ["site_a", "site_b"]
        assert http_tab["survival_horizon"] == pytest.approx(12.0)
        assert http_tab["horizon_source"] == "explicit"

        st_an, _ct, an_rb = _http_get(f"{base}/api/analytics")
        http_an = json.loads(an_rb)
        assert st_an == 200
        assert http_an["site_survival"] is not None
        assert http_an["survival_dca"] is not None
        assert http_an["survival_recalibration"] is not None

        st_exp, _ct, exp_rb = _http_get(f"{base}/api/export/session.json")
        export_obj = json.loads(exp_rb)
        assert st_exp == 200
        assert export_obj["schema_version"] == "2.0"
        assert export_obj["analytics"]["survival_recalibration"]["evaluation_mode"] == (
            "leave_site_out_oof"
        )
        export_text = exp_rb.decode("utf-8")
        assert "RAW_ID_" not in export_text
        assert str(tmp_path) not in export_text
        json.loads(
            export_text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value))
        )
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def test_studio_track_a_b_site_edge_cases_emit_skip_findings(tmp_path: Path) -> None:
    """Missing site tokens, single-site cohorts, and cross-site patients skip with findings."""
    from pynumbra.cli.main import _load_tabular_for_studio

    base_csv = tmp_path / "base.csv"
    _write_track_b_csv(base_csv, with_site=True, in_unit=True)
    base_text = base_csv.read_text(encoding="utf-8")

    def _load(path: Path) -> StudioSession:
        return _load_tabular_for_studio(
            str(path),
            fmt="csv",
            time_col="fu_time",
            event_col="event",
            label_col="label",
            score_col="risk_score",
            site_col="site_id",
            patient_col="patient_id",
            survival_horizon=12.0,
        )

    missing_path = tmp_path / "missing_site_value.csv"
    missing_text = base_text.replace("RAW_ID_0_0,site_a,", "RAW_ID_0_0,,", 1)
    assert missing_text != base_text
    missing_path.write_text(missing_text, encoding="utf-8")
    missing = _load(missing_path)
    missing_an = missing.analytics_payload()
    assert missing_an["site_survival"] is None
    assert missing_an["survival_recalibration"] is None
    assert missing_an["survival_dca"] is not None
    missing_tab = missing.tabular_payload()
    assert missing_tab is not None
    missing_codes = {f["code"] for f in missing_tab["findings"]}
    assert "site_survival_skipped_missing_site_values" in missing_codes
    assert "survival_recalibration_skipped_missing_site_values" in missing_codes

    single_path = tmp_path / "single_site.csv"
    single_path.write_text(base_text.replace(",site_b,", ",site_a,"), encoding="utf-8")
    single = _load(single_path)
    single_an = single.analytics_payload()
    assert single_an["site_survival"] is None
    assert single_an["survival_recalibration"] is None
    assert single_an["survival_dca"] is not None
    single_tab = single.tabular_payload()
    assert single_tab is not None
    single_codes = {f["code"] for f in single_tab["findings"]}
    assert "site_survival_skipped_insufficient_sites" in single_codes
    assert "survival_recalibration_skipped_insufficient_sites" in single_codes

    leaked_path = tmp_path / "cross_site_patient.csv"
    leaked_path.write_text(base_text.replace("RAW_ID_1_", "RAW_ID_0_"), encoding="utf-8")
    leaked = _load(leaked_path)
    leaked_an = leaked.analytics_payload()
    assert leaked_an["survival_recalibration"] is None
    assert leaked_an["survival_dca"] is not None
    leaked_tab = leaked.tabular_payload()
    assert leaked_tab is not None
    leaked_codes = {f["code"] for f in leaked_tab["findings"]}
    assert "survival_recalibration_skipped_patient_site_leakage" in leaked_codes
    assert leaked_tab["cohort_audit"]["cross_site_patient_ids"]


def test_studio_track_a_b_tab4_tab5_renderers_and_node_probes() -> None:
    """Backend Track A/B payload schema & API client wiring remain intact in Studio v2."""
    # Legacy monolith inline-JS Node probes removed after Studio v2 React migration;
    # M2 will add Vitest component tests for Cohort Integrity and Survival/Analytics views.
    api_path = Path("studio-ui/src/lib/api.ts")
    if api_path.is_file():
        api_src = api_path.read_text(encoding="utf-8")
        assert "/api/workspace/inspect-csv" in api_src
        assert "/api/workspace/load-tabular" in api_src
        assert "/api/analytics" in api_src
        assert "/api/cohort" in api_src

    demo = build_demo_session()
    an = demo.analytics_payload()
    for key in ("site_survival", "survival_dca", "survival_recalibration"):
        assert key in an


def test_studio_browse_include_files_filters_tabular_extensions(tmp_path: Path) -> None:
    """``GET /api/workspace/browse?include_files=1`` lists only visible .csv/.json files."""
    (tmp_path / "cohort.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "study.json").write_text("{}", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    (tmp_path / ".hidden.csv").write_text("x\n1\n", encoding="utf-8")
    (tmp_path / "subdir").mkdir()

    ws = StudioWorkspace(build_demo_session())
    server = create_studio_server(ws, port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Default omits files key
        url_default = (
            f"http://127.0.0.1:{port}/api/workspace/browse?path={urllib.parse.quote(str(tmp_path))}"
        )
        with urllib.request.urlopen(url_default, timeout=5) as resp:
            payload_default = json.loads(resp.read().decode("utf-8"))
        assert "files" not in payload_default
        assert [e["name"] for e in payload_default["entries"]] == ["subdir"]

        # include_files=1 returns only non-hidden .csv and .json files
        url_files = f"{url_default}&include_files=1"
        with urllib.request.urlopen(url_files, timeout=5) as resp:
            payload_files = json.loads(resp.read().decode("utf-8"))
        names = [f["name"] for f in payload_files["files"]]
        assert names == ["cohort.csv", "study.json"]
        assert {f["ext"] for f in payload_files["files"]} == {"csv", "json"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_generate_multisite_cohort_csv_example_exercises_inspect_and_track_ab(
    tmp_path: Path,
) -> None:
    """Synthetic multi-site CSV recipe passes inspect_csv_header and Track A/B loading."""
    import importlib.util

    from pynumbra.cli.main import _assemble_tabular_studio_session
    from pynumbra.studio.workspace import inspect_csv_header

    script_path = (
        Path(__file__).resolve().parents[2] / "examples" / "generate_multisite_cohort_csv.py"
    )
    spec = importlib.util.spec_from_file_location("gen_multisite", script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_csv = tmp_path / "multisite.csv"
    mod.generate_multisite_cohort_csv(out_csv, n_samples=90, seed=42)
    inspected = inspect_csv_header(str(out_csv))
    assert inspected["headers"] == [
        "patient_id",
        "site",
        "stage",
        "os_months",
        "os_event",
        "label",
        "score",
        "age_years",
        "tumor_volume_cc",
    ]
    mapping = inspected["suggested_mapping"]
    assert mapping["patient_col"] == "patient_id"
    assert mapping["site_col"] == "site"
    assert mapping["time_col"] == "os_months"
    assert mapping["event_col"] == "os_event"
    assert mapping["label_col"] == "label"
    assert mapping["score_col"] == "score"
    assert mapping["subgroup_col"] == "stage"

    session = _assemble_tabular_studio_session(
        out_csv,
        fmt="csv",
        patient_col="patient_id",
        site_col="site",
        subgroup_col="stage",
        time_col="os_months",
        event_col="os_event",
        label_col="label",
        score_col="score",
        time_unit="months",
        survival_horizon=24.0,
    )
    tab = session.tabular_payload()
    assert tab is not None
    assert tab["cohort_audit"]["sites"] == ["site_a", "site_b", "site_c"]
    an = session.analytics_payload()
    assert an["site_survival"] is not None
    assert an["survival_dca"] is not None
    assert an["survival_recalibration"] is not None


def _write_patient_ct_with_optional_rtstruct(
    target_dir: Path,
    *,
    patient_id: str,
    patient_name: str,
    uid_seed: int,
    n_slices: int = 5,
    include_rtstruct: bool = False,
    study_uid_override: str | None = None,
    for_uid_override: str | None = None,
    orphan_rtstruct_only: bool = False,
) -> dict[str, str]:
    """Write a small synthetic patient study with fake PHI tags for privacy testing."""
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import UID, ExplicitVRLittleEndian, generate_uid

    from pynumbra.imaging.rt import RTSTRUCT_SOP_CLASS_UID
    from pynumbra.imaging.synthetic import SyntheticCTSpec, build_synthetic_ct_datasets

    target_dir.mkdir(parents=True, exist_ok=True)
    spec = SyntheticCTSpec(shape=(n_slices, 16, 16), uid_seed=uid_seed)
    study_uid = study_uid_override or generate_uid(
        entropy_srcs=["multi-case-test", str(uid_seed), "study"]
    )
    for_uid = for_uid_override or generate_uid(
        entropy_srcs=["multi-case-test", str(uid_seed), "for"]
    )
    ct_series_uid = ""
    if not orphan_rtstruct_only:
        datasets = build_synthetic_ct_datasets(spec)
        ct_series_uid = str(datasets[0].SeriesInstanceUID)
        for idx, ds in enumerate(datasets):
            ds.PatientID = patient_id
            ds.PatientName = patient_name
            ds.StudyInstanceUID = UID(study_uid)
            ds.FrameOfReferenceUID = UID(for_uid)
            ds.save_as(target_dir / f"ct_{idx:03d}.dcm", enforce_file_format=True)

    rt_series_uid = ""
    if include_rtstruct or orphan_rtstruct_only:
        sop_uid = generate_uid(entropy_srcs=["multi-case-test", str(uid_seed), "rt_sop"])
        rt_series_uid = str(generate_uid(entropy_srcs=["multi-case-test", str(uid_seed), "rt_ser"]))
        fm = FileMetaDataset()
        fm.MediaStorageSOPClassUID = UID(RTSTRUCT_SOP_CLASS_UID)
        fm.MediaStorageSOPInstanceUID = UID(sop_uid)
        fm.TransferSyntaxUID = ExplicitVRLittleEndian
        fm.ImplementationClassUID = UID(generate_uid(entropy_srcs=["pynumbra-test-impl"]))

        rt = Dataset()
        rt.file_meta = fm
        rt.SOPClassUID = UID(RTSTRUCT_SOP_CLASS_UID)
        rt.SOPInstanceUID = UID(sop_uid)
        rt.StudyInstanceUID = UID(study_uid)
        rt.SeriesInstanceUID = UID(rt_series_uid)
        rt.FrameOfReferenceUID = UID(for_uid)
        rt.Modality = "RTSTRUCT"
        rt.PatientID = patient_id
        rt.PatientName = patient_name
        rt.StructureSetLabel = "TEST_SS"

        roi = Dataset()
        roi.ROINumber = 1
        roi.ROIName = f"GTV_{uid_seed}"
        roi.ReferencedFrameOfReferenceUID = UID(for_uid)
        rt.StructureSetROISequence = Sequence([roi])

        contour = Dataset()
        contour.ContourGeometricType = "CLOSED_PLANAR"
        contour.NumberOfContourPoints = 4
        contour.ContourData = [
            -18.0,
            -13.0,
            -27.5,
            -14.0,
            -13.0,
            -27.5,
            -14.0,
            -9.0,
            -27.5,
            -18.0,
            -9.0,
            -27.5,
        ]
        rc = Dataset()
        rc.ReferencedROINumber = 1
        rc.ContourSequence = Sequence([contour])
        rt.ROIContourSequence = Sequence([rc])
        rt.save_as(target_dir / "rtstruct.dcm", enforce_file_format=True)

    _ = pydicom
    return {
        "study_uid": str(study_uid),
        "for_uid": str(for_uid),
        "ct_series_uid": ct_series_uid,
        "rt_series_uid": rt_series_uid,
    }


def test_studio_multicase_dicom_grouping_privacy_and_isolation(tmp_path: Path) -> None:
    """Multi-patient scan groups without PHI/hashes/paths and prevents cross-pairing."""
    import hashlib

    root = tmp_path / "private_hospital_export"
    # Patient A: 2 studies (CT + RTSTRUCT in study 1, CT only in study 2) -> same PAT_XXX cluster!
    study_a1 = _write_patient_ct_with_optional_rtstruct(
        root / "pat_a_study1",
        patient_id="123456",
        patient_name="DOE^SECRET_ALICE",
        uid_seed=101,
        n_slices=5,
        include_rtstruct=True,
    )
    study_a2 = _write_patient_ct_with_optional_rtstruct(
        root / "pat_a_study2",
        patient_id="123456",
        patient_name="DOE^SECRET_ALICE",
        uid_seed=102,
        n_slices=6,
        include_rtstruct=False,
    )
    # Patient B: CT only
    study_b1 = _write_patient_ct_with_optional_rtstruct(
        root / "pat_b_study1",
        patient_id="SECRET_MRN_99999",
        patient_name="SMITH^CONFIDENTIAL_BOB",
        uid_seed=201,
        n_slices=4,
        include_rtstruct=False,
    )
    # Orphan RTSTRUCT-only study -> non-loadable
    study_orphan = _write_patient_ct_with_optional_rtstruct(
        root / "orphan_rt",
        patient_id="SECRET_MRN_77777",
        patient_name="ORPHAN^NO_CT",
        uid_seed=301,
        orphan_rtstruct_only=True,
    )

    ws = StudioWorkspace(
        build_demo_session(),
        preset_key="rt_demo",
        dicom_scanner=_scan_dicom_for_studio,
        dicom_loader=_load_dicom_for_studio,
    )
    server = create_studio_server(ws, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        code, _, raw = _http_post(
            f"{base}/api/workspace/scan-dicom",
            {"path": str(root), "recursive": True},
        )
        assert code == 200
        raw_text = raw.decode("utf-8")
        scan = json.loads(raw_text)

        # Backward compatibility: top-level series list still present
        assert len(scan["series"]) == 5
        assert scan["n_cases"] == 4
        assert scan["n_loadable_cases"] == 3
        assert scan["directory_name"] == "private_hospital_export"
        assert "directory" not in scan
        assert scan["max_batch_cases"] == 20
        assert "memory_note" in scan

        # Zero PHI, zero unsalted MRN/UID hashes, zero UIDs, zero full host path leaks (CA-005)
        for forbidden in (
            "123456",
            hashlib.sha256(b"123456").hexdigest()[:12],
            hashlib.sha256(b"SECRET_MRN_99999").hexdigest()[:12],
            "patient_key",
            "study_key",
            "frame_of_reference_key",
            "SECRET_MRN_99999",
            "SECRET_MRN_77777",
            "DOE^SECRET_ALICE",
            "SMITH^CONFIDENTIAL_BOB",
            "ORPHAN^NO_CT",
            str(root),
            str(tmp_path),
            study_a1["study_uid"],
            study_a1["ct_series_uid"],
            study_a1["rt_series_uid"],
            study_a2["study_uid"],
            study_b1["study_uid"],
            study_orphan["study_uid"],
        ):
            assert forbidden not in raw_text, f"Leaked sensitive value {forbidden!r}"

        # Deterministic case IDs on repeated scan
        code2, _, raw2 = _http_post(
            f"{base}/api/workspace/scan-dicom",
            {"path": str(root), "recursive": True},
        )
        assert code2 == 200
        assert json.loads(raw2.decode("utf-8"))["cases"] == scan["cases"]

        cases_by_slices = {
            c["primary_slices"]: c for c in scan["cases"] if c["primary_slices"] is not None
        }
        c_a1 = cases_by_slices[5]
        c_a2 = cases_by_slices[6]
        c_b1 = cases_by_slices[4]
        orphans = [c for c in scan["cases"] if not c["loadable"]]
        assert len(orphans) == 1
        assert "RTSTRUCT" in orphans[0]["modalities"]
        assert orphans[0]["unloaded_reason"] is not None

        # Same patient's two studies share anonymized PAT_XXX cluster ID
        assert c_a1["patient_id"] == c_a2["patient_id"]
        assert c_a1["patient_id"] != c_b1["patient_id"]
        assert c_a1["recommended_series"]["rtstruct_series"] is not None
        assert c_b1["recommended_series"]["rtstruct_series"] is None
        assert any("FoR matched" in h for h in c_a1["pairing_hints"])

        # Loading Patient B with ct_series ONLY must NOT cross-pair Patient A's RTSTRUCT!
        code, _, raw = _http_post(
            f"{base}/api/workspace/load-dicom",
            {
                "path": str(root),
                "ct_series": c_b1["recommended_series"]["ct_series"],
                "case_id": "CUSTOM_B01",
                "patient_id": c_b1["patient_id"],
                "recursive": True,
                "append": False,
            },
        )
        assert code == 200
        ov_b = json.loads(raw.decode("utf-8"))
        assert ov_b["n_cases"] == 1
        assert ov_b["cases"][0]["case_id"] == "CUSTOM_B01"
        assert ov_b["cases"][0]["modalities_present"]["rtstruct"] is False

        # Append Patient A study 1 (has RTSTRUCT)
        code, _, raw = _http_post(
            f"{base}/api/workspace/load-dicom",
            {
                "path": str(root),
                "ct_series": c_a1["recommended_series"]["ct_series"],
                "rtstruct_series": c_a1["recommended_series"]["rtstruct_series"],
                "case_id": c_a1["case_id"],
                "patient_id": c_a1["patient_id"],
                "recursive": True,
                "append": True,
            },
        )
        assert code == 200
        ov_2 = json.loads(raw.decode("utf-8"))
        assert ov_2["n_cases"] == 2
        assert {c["case_id"] for c in ov_2["cases"]} == {"CUSTOM_B01", c_a1["case_id"]}

        # Append Patient A study 2 (same patient_id as c_a1 -> repeat patient cluster!)
        code, _, raw = _http_post(
            f"{base}/api/workspace/load-dicom",
            {
                "path": str(root),
                "ct_series": c_a2["recommended_series"]["ct_series"],
                "rtstruct_series": "none",
                "case_id": c_a2["case_id"],
                "patient_id": c_a2["patient_id"],
                "recursive": True,
                "append": True,
            },
        )
        assert code == 200
        assert json.loads(raw.decode("utf-8"))["n_cases"] == 3

        # /api/imaging-audit runs backend audit_cohort_integrity across all 3 loaded cases
        code, _, raw = _http_get(f"{base}/api/imaging-audit")
        assert code == 200
        audit = json.loads(raw.decode("utf-8"))
        assert audit["n_unique_cases"] == 3
        assert audit["n_unique_patients"] == 2
        assert len(audit["repeat_patient_clusters"]) == 1
        assert audit["repeat_patient_clusters"][0]["patient_id"] == c_a1["patient_id"]
        assert audit["repeat_patient_clusters"][0]["case_count"] == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_studio_load_dicom_batch_partial_failure_cap_and_capability(tmp_path: Path) -> None:
    """Batch DICOM loader isolates per-case failures, enforces caps, and protects session state."""
    root = tmp_path / "batch_root"
    _write_patient_ct_with_optional_rtstruct(
        root / "p1", patient_id="RAW_P1", patient_name="NAME_1", uid_seed=1, n_slices=4
    )
    _write_patient_ct_with_optional_rtstruct(
        root / "p2", patient_id="RAW_P2", patient_name="NAME_2", uid_seed=2, n_slices=5
    )

    from pynumbra.errors import CapabilityError

    ws_no_loader = StudioWorkspace(build_demo_session(), preset_key="rt_demo")
    with pytest.raises(CapabilityError):
        ws_no_loader.load_dicom_batch(str(root), [{"case_id": "CASE_001"}])

    ws = StudioWorkspace(
        build_demo_session(),
        preset_key="rt_demo",
        dicom_scanner=_scan_dicom_for_studio,
        dicom_loader=_load_dicom_for_studio,
    )
    server = create_studio_server(ws, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        code, _, raw = _http_post(
            f"{base}/api/workspace/scan-dicom", {"path": str(root), "recursive": True}
        )
        assert code == 200
        groups = json.loads(raw.decode("utf-8"))["cases"]
        assert len(groups) == 2

        # Batch with 1 valid, 1 nonexistent series, 1 duplicate, 1 invalid ID, 1 valid
        code, _, raw = _http_post(
            f"{base}/api/workspace/load-dicom-batch",
            {
                "path": str(root),
                "recursive": True,
                "append": False,
                "cases": [
                    {
                        "case_id": groups[0]["case_id"],
                        "patient_id": groups[0]["patient_id"],
                        "ct_series": groups[0]["recommended_series"]["ct_series"],
                        "rtstruct_series": "none",
                        "rtdose_series": "none",
                        "seg_series": "none",
                    },
                    {
                        "case_id": "BAD_SERIES_01",
                        "ct_series": "deadbeef1234",
                    },
                    {
                        "case_id": groups[0]["case_id"],
                        "ct_series": groups[0]["recommended_series"]["ct_series"],
                    },
                    {
                        "case_id": "bad id with spaces",
                        "ct_series": groups[1]["recommended_series"]["ct_series"],
                    },
                    {
                        "case_id": groups[1]["case_id"],
                        "patient_id": groups[1]["patient_id"],
                        "ct_series": groups[1]["recommended_series"]["ct_series"],
                        "rtstruct_series": "none",
                        "rtdose_series": "none",
                        "seg_series": "none",
                    },
                ],
            },
        )
        assert code == 200
        res_text = raw.decode("utf-8")
        res = json.loads(res_text)
        assert res["n_requested"] == 5
        assert res["n_loaded"] == 2
        assert res["n_skipped"] == 3
        assert set(res["loaded_case_ids"]) == {groups[0]["case_id"], groups[1]["case_id"]}
        assert res["overview"]["n_cases"] == 2
        assert str(root) not in res_text
        assert "RAW_P1" not in res_text
        assert "RAW_P2" not in res_text
        skip_ids = {s["case_id"] for s in res["skipped"]}
        assert "BAD_SERIES_01" in skip_ids
        assert groups[0]["case_id"] in skip_ids

        # All-fail batch returns 400 and preserves the 2 previously loaded cases untouched
        code, _, raw = _http_post(
            f"{base}/api/workspace/load-dicom-batch",
            {
                "path": str(root),
                "recursive": True,
                "append": False,
                "cases": [{"case_id": "FAIL_ONLY", "ct_series": "000000abcdef"}],
            },
        )
        assert code == 400
        assert len(ws.session.cases) == 2

        # Safety cap enforcement skips excess cases cleanly
        code, _, raw = _http_post(
            f"{base}/api/workspace/load-dicom-batch",
            {
                "path": str(root),
                "recursive": True,
                "append": False,
                "max_cases": 1,
                "cases": [
                    {
                        "case_id": g["case_id"],
                        "patient_id": g["patient_id"],
                        "ct_series": g["recommended_series"]["ct_series"],
                        "rtstruct_series": "none",
                        "rtdose_series": "none",
                        "seg_series": "none",
                    }
                    for g in groups
                ],
            },
        )
        assert code == 200
        capped = json.loads(raw.decode("utf-8"))
        assert capped["n_loaded"] == 1
        assert capped["n_skipped"] == 1
        assert capped["batch_cap_applied"] is True
        assert capped["skipped"][0]["error_code"] == "batch_cap_exceeded"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_studio_cross_folder_append_prevents_pat_cluster_collision_and_sanitizes_errors(
    tmp_path: Path,
) -> None:
    """Cross-folder append remaps colliding PAT_NNN IDs (CA-003) and redacts subpaths (CA-007)."""
    from pynumbra.cli.main import _load_and_align_dicom_case

    folder_a = tmp_path / "folder_a"
    folder_b = tmp_path / "folder_b"
    _write_patient_ct_with_optional_rtstruct(
        folder_a / "pat_x",
        patient_id="PATIENT_X_RAW",
        patient_name="X^ALPHA",
        uid_seed=401,
        n_slices=4,
    )
    _write_patient_ct_with_optional_rtstruct(
        folder_b / "pat_y_s1",
        patient_id="PATIENT_Y_RAW",
        patient_name="Y^BETA",
        uid_seed=501,
        n_slices=5,
    )
    _write_patient_ct_with_optional_rtstruct(
        folder_b / "pat_y_s2",
        patient_id="PATIENT_Y_RAW",
        patient_name="Y^BETA",
        uid_seed=502,
        n_slices=6,
    )

    ws = StudioWorkspace(
        build_demo_session(),
        preset_key="rt_demo",
        dicom_scanner=_scan_dicom_for_studio,
        dicom_loader=_load_dicom_for_studio,
    )
    server = create_studio_server(ws, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # Folder A assigns CASE_001 / PAT_001 to Patient X
        _, _, raw_a = _http_post(
            f"{base}/api/workspace/scan-dicom", {"path": str(folder_a), "recursive": True}
        )
        grp_a = json.loads(raw_a.decode("utf-8"))["cases"][0]
        assert grp_a["case_id"] == "CASE_001"
        assert grp_a["patient_id"] == "PAT_001"

        code, _, _ = _http_post(
            f"{base}/api/workspace/load-dicom",
            {
                "path": str(folder_a),
                "ct_series": grp_a["recommended_series"]["ct_series"],
                "case_id": grp_a["case_id"],
                "patient_id": grp_a["patient_id"],
                "recursive": True,
                "append": False,
            },
        )
        assert code == 200

        # Folder B assigns CASE_001/PAT_001 and CASE_002/PAT_001 to Patient Y
        _, _, raw_b = _http_post(
            f"{base}/api/workspace/scan-dicom", {"path": str(folder_b), "recursive": True}
        )
        groups_b = json.loads(raw_b.decode("utf-8"))["cases"]
        assert len(groups_b) == 2
        assert {g["patient_id"] for g in groups_b} == {"PAT_001"}

        # Append Folder B study 2 (auto PAT_001 must remap -> PAT_002!)
        code, _, _ = _http_post(
            f"{base}/api/workspace/load-dicom",
            {
                "path": str(folder_b),
                "ct_series": groups_b[1]["recommended_series"]["ct_series"],
                "case_id": groups_b[1]["case_id"],
                "patient_id": groups_b[1]["patient_id"],
                "recursive": True,
                "append": True,
            },
        )
        assert code == 200

        code, _, raw_aud2 = _http_get(f"{base}/api/imaging-audit")
        assert code == 200
        aud2 = json.loads(raw_aud2.decode("utf-8"))
        assert aud2["n_unique_cases"] == 2
        assert aud2["n_unique_patients"] == 2
        # n_reference_masks missingness matches has_reference_mask (CA-008)
        assert (
            aud2["overall_missingness"]["n_reference_masks"]
            == (aud2["overall_missingness"]["has_reference_mask"])
        )

        # Append Folder B study 1 renamed to SITE_B_01 -> must cluster with study 2 under PAT_002!
        code, _, _ = _http_post(
            f"{base}/api/workspace/load-dicom",
            {
                "path": str(folder_b),
                "ct_series": groups_b[0]["recommended_series"]["ct_series"],
                "case_id": "SITE_B_01",
                "patient_id": groups_b[0]["patient_id"],
                "recursive": True,
                "append": True,
            },
        )
        assert code == 200
        code, _, raw_aud3 = _http_get(f"{base}/api/imaging-audit")
        assert code == 200
        aud3 = json.loads(raw_aud3.decode("utf-8"))
        assert aud3["n_unique_cases"] == 3
        assert aud3["n_unique_patients"] == 2
        assert len(aud3["repeat_patient_clusters"]) == 1
        assert aud3["repeat_patient_clusters"][0]["patient_id"] == "PAT_002"
        assert set(aud3["repeat_patient_clusters"][0]["case_ids"]) == {"CASE_002", "SITE_B_01"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # CA-007 & CA-009: _sanitize_batch_error strips relative subpaths, spaces, and *.dcm filenames
    sanitized = StudioWorkspace._sanitize_batch_error(
        f"Failed reading {folder_a}/pat_x/secret_slice_001.dcm and other/foo_02.DCM",
        str(folder_a),
    )
    assert str(folder_a) not in sanitized
    assert "pat_x" not in sanitized
    assert "secret_slice_001.dcm" not in sanitized
    assert "foo_02.DCM" not in sanitized
    assert "<dicom_dir>" in sanitized
    assert "<dicom_file>" in sanitized

    sanitized_spaces = StudioWorkspace._sanitize_batch_error(
        f"Failed reading {folder_a}/DOE ALICE/slice 1.dcm and '/other/path/MR BOB/img 2.dcm'",
        str(folder_a),
    )
    assert str(folder_a) not in sanitized_spaces
    assert "DOE ALICE" not in sanitized_spaces
    assert "slice 1.dcm" not in sanitized_spaces
    assert "MR BOB" not in sanitized_spaces
    assert "img 2.dcm" not in sanitized_spaces
    assert "<dicom_dir>/<dicom_file>" in sanitized_spaces

    # CA-009: quoted relative subpaths with spaces and no root prefix (single/double, .dcm/.DCM)
    sanitized_rel_single = StudioWorkspace._sanitize_batch_error(
        "Failed reading 'DOE ALICE/slice 1.dcm' during decode",
        str(folder_a),
    )
    assert sanitized_rel_single == "Failed reading '<dicom_file>' during decode"

    sanitized_rel_double = StudioWorkspace._sanitize_batch_error(
        'Failed reading "MR BOB/img 2.DCM" during decode',
        str(folder_a),
    )
    assert sanitized_rel_double == 'Failed reading "<dicom_file>" during decode'

    sanitized_multi_quote = StudioWorkspace._sanitize_batch_error(
        f"Mismatch between '{folder_a}/PAT ONE/a 1.dcm', 'DOE ALICE/slice 1.dcm', "
        'and "MR BOB/img 2.DCM" (code 42)',
        str(folder_a),
    )
    assert sanitized_multi_quote == (
        "Mismatch between '<dicom_dir>/<dicom_file>', '<dicom_file>', "
        'and "<dicom_file>" (code 42)'
    )
    for leaked in (str(folder_a), "PAT ONE", "DOE ALICE", "MR BOB", ".dcm", ".DCM"):
        assert leaked not in sanitized_multi_quote

    # CA-006: default load without ct_series prefers FoR-matched RTSTRUCT inside the same study
    for_dir = tmp_path / "for_match_test"
    ids_ok = _write_patient_ct_with_optional_rtstruct(
        for_dir,
        patient_id="FOR_PAT",
        patient_name="FOR^TEST",
        uid_seed=601,
        n_slices=4,
        include_rtstruct=True,
    )
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import UID, ExplicitVRLittleEndian, generate_uid

    from pynumbra.imaging.rt import RTSTRUCT_SOP_CLASS_UID

    wrong_for = generate_uid(entropy_srcs=["wrong-for-uid"])
    wrong_sop = generate_uid(entropy_srcs=["wrong-rt-sop"])
    wrong_ser = generate_uid(entropy_srcs=["wrong-rt-ser"])
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = UID(RTSTRUCT_SOP_CLASS_UID)
    fm.MediaStorageSOPInstanceUID = UID(wrong_sop)
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    fm.ImplementationClassUID = UID(generate_uid(entropy_srcs=["pynumbra-test-impl"]))
    rt_bad = Dataset()
    rt_bad.file_meta = fm
    rt_bad.SOPClassUID = UID(RTSTRUCT_SOP_CLASS_UID)
    rt_bad.SOPInstanceUID = UID(wrong_sop)
    rt_bad.StudyInstanceUID = UID(ids_ok["study_uid"])
    rt_bad.SeriesInstanceUID = UID(wrong_ser)
    rt_bad.FrameOfReferenceUID = UID(wrong_for)
    rt_bad.Modality = "RTSTRUCT"
    rt_bad.PatientID = "FOR_PAT"
    rt_bad.PatientName = "FOR^TEST"
    roi = Dataset()
    roi.ROINumber = 1
    roi.ROIName = "WRONG_FOR_ROI"
    roi.ReferencedFrameOfReferenceUID = UID(wrong_for)
    rt_bad.StructureSetROISequence = Sequence([roi])
    rt_bad.ROIContourSequence = Sequence([])
    rt_bad.save_as(for_dir / "rtstruct_wrong_for.dcm", enforce_file_format=True)
    _ = pydicom

    loaded = _load_and_align_dicom_case(for_dir, case_id="FOR_CASE_01", recursive=False)
    assert loaded.rtstruct is not None
    assert loaded.rtstruct.structure_names == ("GTV_601",)


def test_studio_cross_folder_append_two_patient_folder_b_single_and_batch(
    tmp_path: Path,
) -> None:
    """Folder B PAT_001->PAT_002 remap must not absorb Folder B raw PAT_002 (CA-003)."""
    folder_a = tmp_path / "site_a"
    folder_b = tmp_path / "site_b"
    _write_patient_ct_with_optional_rtstruct(
        folder_a / "pat_x",
        patient_id="SITE_A_PAT_X",
        patient_name="X^ALPHA",
        uid_seed=701,
        n_slices=4,
    )
    _write_patient_ct_with_optional_rtstruct(
        folder_b / "pat_y_s1",
        patient_id="SITE_B_PAT_Y",
        patient_name="Y^BETA",
        uid_seed=801,
        n_slices=4,
    )
    _write_patient_ct_with_optional_rtstruct(
        folder_b / "pat_y_s2",
        patient_id="SITE_B_PAT_Y",
        patient_name="Y^BETA",
        uid_seed=802,
        n_slices=5,
    )
    _write_patient_ct_with_optional_rtstruct(
        folder_b / "pat_z_s1",
        patient_id="SITE_B_PAT_Z",
        patient_name="Z^GAMMA",
        uid_seed=901,
        n_slices=6,
    )

    ws = StudioWorkspace(
        build_demo_session(),
        preset_key="rt_demo",
        dicom_scanner=_scan_dicom_for_studio,
        dicom_loader=_load_dicom_for_studio,
    )
    server = create_studio_server(ws, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        _, _, raw_a = _http_post(
            f"{base}/api/workspace/scan-dicom", {"path": str(folder_a), "recursive": True}
        )
        grp_a = json.loads(raw_a.decode("utf-8"))["cases"][0]
        assert grp_a["patient_id"] == "PAT_001"

        _, _, raw_b = _http_post(
            f"{base}/api/workspace/scan-dicom", {"path": str(folder_b), "recursive": True}
        )
        groups_b = json.loads(raw_b.decode("utf-8"))["cases"]
        assert len(groups_b) == 3

        by_raw_pid: dict[str, list[dict[str, Any]]] = {}
        for g in groups_b:
            by_raw_pid.setdefault(g["patient_id"], []).append(g)
        assert set(by_raw_pid) == {"PAT_001", "PAT_002"}
        # Identify which PAT_XXX belongs to Patient Y (2 studies) vs Patient Z (1 study)
        y_pid = next(pid for pid, gs in by_raw_pid.items() if len(gs) == 2)
        z_pid = next(pid for pid, gs in by_raw_pid.items() if len(gs) == 1)
        y_s1, y_s2 = by_raw_pid[y_pid]
        z_s1 = by_raw_pid[z_pid][0]

        # Path 1: Single-case sequential append
        code, _, _ = _http_post(
            f"{base}/api/workspace/load-dicom",
            {
                "path": str(folder_a),
                "ct_series": grp_a["recommended_series"]["ct_series"],
                "case_id": "A_X1",
                "patient_id": grp_a["patient_id"],
                "recursive": True,
                "append": False,
            },
        )
        assert code == 200

        # Append Patient Y study 1 first (remaps raw y_pid), then Patient Z (must not collide)
        code, _, _ = _http_post(
            f"{base}/api/workspace/load-dicom",
            {
                "path": str(folder_b),
                "ct_series": y_s1["recommended_series"]["ct_series"],
                "case_id": "B_Y1",
                "patient_id": y_s1["patient_id"],
                "recursive": True,
                "append": True,
            },
        )
        assert code == 200
        code, _, _ = _http_post(
            f"{base}/api/workspace/load-dicom",
            {
                "path": str(folder_b),
                "ct_series": z_s1["recommended_series"]["ct_series"],
                "case_id": "B_Z1",
                "patient_id": z_s1["patient_id"],
                "recursive": True,
                "append": True,
            },
        )
        assert code == 200
        code, _, raw_aud = _http_get(f"{base}/api/imaging-audit")
        assert code == 200
        aud = json.loads(raw_aud.decode("utf-8"))
        assert aud["n_unique_cases"] == 3
        assert aud["n_unique_patients"] == 3
        assert aud["repeat_patient_clusters"] == []

        # Appending Patient Y study 2 must still cluster with B_Y1 (and NOT B_Z1!)
        code, _, _ = _http_post(
            f"{base}/api/workspace/load-dicom",
            {
                "path": str(folder_b),
                "ct_series": y_s2["recommended_series"]["ct_series"],
                "case_id": "B_Y2",
                "patient_id": y_s2["patient_id"],
                "recursive": True,
                "append": True,
            },
        )
        assert code == 200
        code, _, raw_aud2 = _http_get(f"{base}/api/imaging-audit")
        assert code == 200
        aud2 = json.loads(raw_aud2.decode("utf-8"))
        assert aud2["n_unique_cases"] == 4
        assert aud2["n_unique_patients"] == 3
        assert len(aud2["repeat_patient_clusters"]) == 1
        assert set(aud2["repeat_patient_clusters"][0]["case_ids"]) == {"B_Y1", "B_Y2"}

        # Path 2: Also verify batch append=True after Folder A replace load
        code, _, _ = _http_post(
            f"{base}/api/workspace/load-dicom",
            {
                "path": str(folder_a),
                "ct_series": grp_a["recommended_series"]["ct_series"],
                "case_id": "A_X1",
                "patient_id": grp_a["patient_id"],
                "recursive": True,
                "append": False,
            },
        )
        assert code == 200
        code, _, raw_batch = _http_post(
            f"{base}/api/workspace/load-dicom-batch",
            {
                "path": str(folder_b),
                "recursive": True,
                "append": True,
                "cases": [
                    {
                        "case_id": "B_Y1",
                        "patient_id": y_s1["patient_id"],
                        "ct_series": y_s1["recommended_series"]["ct_series"],
                        "rtstruct_series": "none",
                        "rtdose_series": "none",
                        "seg_series": "none",
                    },
                    {
                        "case_id": "B_Z1",
                        "patient_id": z_s1["patient_id"],
                        "ct_series": z_s1["recommended_series"]["ct_series"],
                        "rtstruct_series": "none",
                        "rtdose_series": "none",
                        "seg_series": "none",
                    },
                    {
                        "case_id": "B_Y2",
                        "patient_id": y_s2["patient_id"],
                        "ct_series": y_s2["recommended_series"]["ct_series"],
                        "rtstruct_series": "none",
                        "rtdose_series": "none",
                        "seg_series": "none",
                    },
                ],
            },
        )
        assert code == 200
        assert json.loads(raw_batch.decode("utf-8"))["n_loaded"] == 3
        code, _, raw_aud3 = _http_get(f"{base}/api/imaging-audit")
        assert code == 200
        aud3 = json.loads(raw_aud3.decode("utf-8"))
        assert aud3["n_unique_cases"] == 4
        assert aud3["n_unique_patients"] == 3
        assert len(aud3["repeat_patient_clusters"]) == 1
        assert set(aud3["repeat_patient_clusters"][0]["case_ids"]) == {"B_Y1", "B_Y2"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
