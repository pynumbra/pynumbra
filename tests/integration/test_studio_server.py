# SPDX-License-Identifier: Apache-2.0
"""Integration tests for PyNumbra Studio session serialization, HTTP routes, and CLI."""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pynumbra import StudioSession, build_demo_session, create_studio_server
from pynumbra.cli.main import main


def _http_get(url: str) -> tuple[int, str, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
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
    for bad_key in ("dvh_error_score_gy", "mean_error_score", "score_delta"):
        assert bad_key not in html
