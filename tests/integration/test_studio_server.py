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
    assert overview["n_cases"] == 4
    cohort = session.cohort_payload()
    assert cohort is not None
    assert cohort["n_included_cases"] == 4
    assert len(session.manifests_payload()) == 1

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
    assert reloaded.manifests_payload() == session.manifests_payload()

    orig_slice = session.slice_payload("DEMO_01", plane="axial", index=4)
    load_slice = reloaded.slice_payload("DEMO_01", plane="axial", index=4)
    assert orig_slice["height"] == load_slice["height"]
    assert orig_slice["width"] == load_slice["width"]
    assert np.allclose(orig_slice["image"], load_slice["image"])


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
            "/api/manifests",
        ):
            st, ct, body = _http_get(f"{base}{route}")
            assert st == 200
            assert "application/json" in ct
            json.loads(body.decode("utf-8"))

        for plane in ("axial", "coronal", "sagittal"):
            st, _, body = _http_get(f"{base}/api/cases/DEMO_01/slice?plane={plane}&index=4")
            assert st == 200
            payload: dict[str, Any] = json.loads(body.decode("utf-8"))
            assert payload["plane"] == plane
            assert payload["index"] == 4
            assert payload["height"] > 0
            assert payload["width"] > 0

        st_missing, _, _ = _http_get(f"{base}/api/cases/UNKNOWN_CASE/slice?plane=axial&index=0")
        assert st_missing == 404

        st_bad_plane, _, _ = _http_get(f"{base}/api/cases/DEMO_01/slice?plane=oblique&index=0")
        assert st_bad_plane == 400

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
    assert len(reloaded.cases) == 4
