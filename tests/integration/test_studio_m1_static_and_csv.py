# SPDX-License-Identifier: Apache-2.0
"""Milestone 1 tests for Studio static asset serving, inspect-csv, and active-model state."""

from __future__ import annotations

import http.client
import json
import re
import threading
from importlib import resources
from pathlib import Path
from typing import Any

import pytest

from pynumbra.errors import InputError
from pynumbra.studio.server import (
    _STATIC_MIME_TYPES,
    _validate_asset_rel_path,
    create_studio_server,
)
from pynumbra.studio.session import StudioSession, build_demo_session
from pynumbra.studio.workspace import (
    StudioWorkspace,
    _suggest_csv_mapping,
    inspect_csv_header,
)


def _raw_http_get(port: int, raw_target: str) -> tuple[int, dict[str, str], bytes]:
    """Send an unnormalized HTTP GET path so traversal payloads reach the server verbatim."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("GET", raw_target, skip_accept_encoding=True)
        conn.endheaders()
        resp = conn.getresponse()
        body = resp.read()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, body
    finally:
        conn.close()


def _post_json(port: int, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    raw = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(
            "POST",
            path,
            body=raw,
            headers={"Content-Type": "application/json", "Content-Length": str(len(raw))},
        )
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        return resp.status, data
    finally:
        conn.close()


def _make_tabular_session() -> StudioSession:
    return StudioSession(
        title="Tabular Only Test",
        cases={},
        tabular_cohort={
            "format": "csv",
            "cohort_name": "tab_test",
            "n_samples": 4,
            "n_patients": 4,
            "n_features_total": 3,
            "modalities": [{"name": "clinical", "n_features": 3, "n_samples": 4}],
        },
        is_synthetic_demo=False,
    )


def test_studio_static_assets_mime_types_and_no_external_cdn() -> None:
    """Built static assets serve with accurate MIME types, nosniff, and zero external URLs."""
    server = create_studio_server(build_demo_session(), host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, headers, html_bytes = _raw_http_get(port, "/")
        assert status == 200
        assert headers["content-type"] == "text/html; charset=utf-8"
        assert headers.get("x-content-options") is None
        assert headers.get("x-content-type-options") == "nosniff"
        html = html_bytes.decode("utf-8")
        assert "http://" not in html
        assert "https://" not in html
        assert "fonts.googleapis.com" not in html

        # Fetch every ./assets/* reference emitted by Vite
        refs = re.findall(r'(?:src|href)="\./(assets/[^"]+)"', html)
        assert any(r.endswith(".js") for r in refs), f"No JS bundle ref in {refs!r}"
        assert any(r.endswith(".css") for r in refs), f"No CSS bundle ref in {refs!r}"
        for rel in refs:
            st, hdrs, body = _raw_http_get(port, f"/{rel}")
            assert st == 200, f"Failed to fetch /{rel}: HTTP {st}"
            assert hdrs.get("x-content-type-options") == "nosniff"
            assert len(body) > 0
            if rel.endswith(".js"):
                assert hdrs["content-type"] == "application/javascript; charset=utf-8"
            elif rel.endswith(".css"):
                assert hdrs["content-type"] == "text/css; charset=utf-8"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # Confirm explicit MIME map covers required binary/font/image asset types
    assert _STATIC_MIME_TYPES[".js"].startswith("application/javascript")
    assert _STATIC_MIME_TYPES[".css"].startswith("text/css")
    assert _STATIC_MIME_TYPES[".svg"] == "image/svg+xml"
    assert _STATIC_MIME_TYPES[".woff2"] == "font/woff2"
    assert _STATIC_MIME_TYPES[".png"] == "image/png"


def test_studio_static_asset_path_traversal_rejected() -> None:
    """Path traversal, encoded escapes, absolute paths, and missing assets fail safely."""
    for bad in (
        "/assets/../server.py",
        "/assets/../../pyproject.toml",
        "/assets/%2e%2e/server.py",
        "/assets/sub%2f..%2fserver.py",
        "/assets/foo%5cbar.js",
        "/assets/foo%00bar.js",
        "/assets//etc/passwd",
        "/assets/",
        "/assets",
    ):
        with pytest.raises(InputError):
            _validate_asset_rel_path(bad)

    server = create_studio_server(build_demo_session(), host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for bad_target in (
            "/assets/../server.py",
            "/assets/%2e%2e/server.py",
            "/assets/foo%5cbar.js",
            "/assets/foo%00.js",
            "/assets//index.html",
            "/assets/",
            "/assets",
        ):
            st, _, _ = _raw_http_get(port, bad_target)
            assert st == 400, f"Expected 400 for {bad_target!r}, got {st}"

        st_missing, _, _ = _raw_http_get(port, "/assets/does-not-exist.js")
        assert st_missing == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_inspect_csv_header_mapping_caps_and_errors(tmp_path: Path) -> None:
    """inspect_csv_header detects columns, caps rows/bytes, handles BOM, and rejects bad paths."""
    csv_file = tmp_path / "cohort.csv"
    lines = ["Subject_ID,OS_Months,OS_Event,Target_Label,Risk_Score,Hospital_Site,Stage,Extra"]
    for i in range(1, 10):
        lines.append(f"P{i:03d},{i * 3.5},{i % 2},{i % 2},{0.1 * i:.2f},SITE_{i % 2},II,val_{i}")
    csv_file.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")

    res = inspect_csv_header(str(csv_file))
    assert res["headers"] == [
        "Subject_ID",
        "OS_Months",
        "OS_Event",
        "Target_Label",
        "Risk_Score",
        "Hospital_Site",
        "Stage",
        "Extra",
    ]
    assert len(res["preview_rows"]) == 5
    assert res["preview_rows"][0][0] == "P001"
    assert res["row_count_capped"] is True
    assert res["suggested_mapping"] == {
        "patient_col": "Subject_ID",
        "time_col": "OS_Months",
        "event_col": "OS_Event",
        "label_col": "Target_Label",
        "score_col": "Risk_Score",
        "site_col": "Hospital_Site",
        "subgroup_col": "Stage",
    }
    # Privacy: never leak host path in response
    assert str(tmp_path) not in json.dumps(res)

    # Small CSV (<= 5 rows) is not capped
    small_csv = tmp_path / "small.csv"
    small_csv.write_text("patient_id,age\nP1,60\nP2,70\n", encoding="utf-8")
    small_res = inspect_csv_header(str(small_csv))
    assert len(small_res["preview_rows"]) == 2
    assert small_res["row_count_capped"] is False

    # CA-004: 5-row CSV with trailing blank line returns row_count_capped=False
    five_blank_csv = tmp_path / "five_blank.csv"
    five_blank_lines = ["patient_id,age", *[f"P{i},{50 + i}" for i in range(5)], "", ""]
    five_blank_csv.write_text("\n".join(five_blank_lines) + "\n", encoding="utf-8")
    five_blank_res = inspect_csv_header(str(five_blank_csv))
    assert len(five_blank_res["preview_rows"]) == 5
    assert five_blank_res["row_count_capped"] is False

    # Byte-capped large CSV returns quickly with capped=True and <=5 preview rows
    large_csv = tmp_path / "large.csv"
    with large_csv.open("w", encoding="utf-8") as fh:
        fh.write("patient_id,os_time,os_event,notes\n")
        for i in range(1500):
            fh.write(f"P{i:04d},{i + 1},{i % 2},{'x' * 80}\n")
    large_res = inspect_csv_header(str(large_csv))
    assert len(large_res["preview_rows"]) == 5
    assert large_res["row_count_capped"] is True
    assert large_res["suggested_mapping"]["time_col"] == "os_time"

    # Header exceeding byte cap fails loudly
    huge_header = tmp_path / "huge_header.csv"
    huge_header.write_text(",".join(f"col_{i}" for i in range(25000)) + "\n", encoding="utf-8")
    with pytest.raises(InputError, match="byte inspection limit"):
        inspect_csv_header(str(huge_header))

    # HTTP endpoint checks
    server = create_studio_server(build_demo_session(), host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        st_ok, body_ok = _post_json(port, "/api/workspace/inspect-csv", {"path": str(csv_file)})
        assert st_ok == 200
        assert body_ok["headers"] == res["headers"]
        assert len(body_ok["preview_rows"]) == 5
        assert str(tmp_path) not in json.dumps(body_ok)

        non_csv = tmp_path / "notes.txt"
        non_csv.write_text("a,b\n1,2\n", encoding="utf-8")
        empty_csv = tmp_path / "empty.csv"
        empty_csv.write_text("", encoding="utf-8")
        bad_utf8 = tmp_path / "bad.csv"
        bad_utf8.write_bytes(b"\xff\xfe\x00\x01")

        for bad_payload in (
            {"path": ""},
            {"path": 123},
            {"path": str(tmp_path / "missing.csv")},
            {"path": str(tmp_path)},
            {"path": str(non_csv)},
            {"path": str(empty_csv)},
            {"path": str(bad_utf8)},
            {"path": f"{csv_file}\x00.csv"},
        ):
            st_bad, err_body = _post_json(port, "/api/workspace/inspect-csv", bad_payload)
            assert st_bad == 400, f"Expected 400 for {bad_payload!r}, got {st_bad}"
            assert "error" in err_body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_context_aware_active_model_state_for_tabular_only_session(tmp_path: Path) -> None:
    """Tabular-only sessions never report an incompatible 3D imaging model as active."""
    tab_sess = _make_tabular_session()

    def _fake_tab_loader(path: str, **_kwargs: Any) -> StudioSession:
        _ = path
        return tab_sess

    ws = StudioWorkspace(
        build_demo_session(),
        preset_key="rt_demo",
        tabular_loader=_fake_tab_loader,
    )
    assert ws.status_dict()["active_model_compatible"] is True
    assert ws.status_dict()["session_mode"] == "imaging"
    assert ws.session.overview_dict()["has_imaging"] is True

    # Transition to tabular-only session
    ov = ws.load_tabular_cohort(str(tmp_path / "cohort.csv"), fmt="csv")
    assert ov["session_mode"] == "tabular"
    assert ov["has_imaging"] is False
    assert ov["model_spec"] is None

    st = ws.status_dict()
    assert st["session_mode"] == "tabular"
    assert st["has_imaging"] is False
    assert st["active_model_key"] is None
    assert st["active_model_compatible"] is False
    assert all(m["compatible_with_session"] is False for m in st["available_models"])

    # Switching back to synthetic imaging preset restores compatible active model
    st_rt = ws.switch_preset("rt_demo")
    assert st_rt["session_mode"] == "imaging"
    assert st_rt["has_imaging"] is True
    assert st_rt["active_model_compatible"] is True
    assert st_rt["active_model_key"] is not None


def test_studio_design_system_tokens_and_packaged_html() -> None:
    """Source CSS declares explicit color-scheme and stepped dark tokens; static html is clean."""
    css_path = Path("studio-ui/src/index.css")
    if css_path.is_file():
        css = css_path.read_text(encoding="utf-8")
        assert "color-scheme: dark;" in css
        assert "color-scheme: light;" in css
        assert "#0b0d12" in css.lower()
        assert "#121620" in css.lower()
        assert "#1a2030" in css.lower()
        assert "tabular-nums" in css

    html = (
        resources.files("pynumbra.studio")
        .joinpath("_static/index.html")
        .read_text(encoding="utf-8")
    )
    assert "PyNumbra Studio" in html
    assert "./assets/" in html


def test_suggest_csv_mapping_precedence_and_oncology_headers() -> None:
    """CA-001: global exact-match pass avoids stealing clinical_*/risk_group headers."""
    m1 = _suggest_csv_mapping(
        ["patient_id", "os_months", "os_event", "clinical_stage", "risk_group"]
    )
    assert m1["patient_col"] == "patient_id"
    assert m1["time_col"] == "os_months"
    assert m1["event_col"] == "os_event"
    assert m1["subgroup_col"] == "risk_group"
    assert m1["site_col"] is None
    assert m1["score_col"] is None

    m2 = _suggest_csv_mapping(["patient_id", "os_months", "os_event", "clinical_stage", "hospital"])
    assert m2["site_col"] == "hospital"
    assert m2["subgroup_col"] == "clinical_stage"

    m3 = _suggest_csv_mapping(["patient_id", "os_months", "os_event", "clinical_t", "hpv_status"])
    assert m3["site_col"] is None
    assert m3["event_col"] == "os_event"
    assert m3["subgroup_col"] == "hpv_status"

    m4 = _suggest_csv_mapping(
        [
            "patient_id",
            "os_months",
            "os_event",
            "risk_category",
            "risk_level",
            "risk_stratum",
            "clinic_id",
        ]
    )
    assert m4["score_col"] is None
    assert m4["site_col"] == "clinic_id"
    assert m4["subgroup_col"] == "risk_category"

    m5 = _suggest_csv_mapping(["patient_id", "os_months", "os_event", "risk_score"])
    assert m5["score_col"] == "risk_score"
