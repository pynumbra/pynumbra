# SPDX-License-Identifier: Apache-2.0
"""Regression tests for PyNumbra Studio backend security, validation, and lifecycle fixes."""

from __future__ import annotations

import errno
import http.client
import json
import os
import threading
import tracemalloc
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from pynumbra.artifacts.run_manifest import build_run_manifest
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.image import SpatialImage
from pynumbra.errors import (
    CapabilityError,
    ContractViolationError,
    InputError,
    UnsupportedInputError,
)
from pynumbra.models.callable import CallableModelAdapter
from pynumbra.models.contracts import ModelCapability, ModelSpec, ModelTask, PredictionBundle
from pynumbra.studio import StudioCaseBundle, StudioOverlay, StudioSession, StudioWorkspace
from pynumbra.studio.server import create_studio_server
from pynumbra.studio.workspace import MAX_DICOM_BATCH_CASES


def _simple_image(
    shape: tuple[int, int, int] = (4, 8, 8),
    *,
    fill: float = 10.0,
    axes: tuple[str, str, str] = ("slice", "row", "column"),
    unit: str = "HU",
) -> SpatialImage:
    geom = SpatialGeometry(
        shape=shape,
        affine=np.diag([2.0, 1.5, 1.5, 1.0]),
        axes=axes,
        coordinate_system="LPS",
    )
    return SpatialImage(
        array=np.full(shape, fill, dtype=np.float32), geometry=geom, intensity_unit=unit
    )


def _simple_mask(
    shape: tuple[int, int, int] = (4, 8, 8),
    *,
    axes: tuple[str, str, str] = ("slice", "row", "column"),
    value: bool = False,
    sl: tuple[slice, slice, slice] | None = None,
) -> SpatialImage:
    geom = SpatialGeometry(
        shape=shape,
        affine=np.diag([2.0, 1.5, 1.5, 1.0]),
        axes=axes,
        coordinate_system="LPS",
    )
    arr = np.full(shape, value, dtype=np.bool_)
    if sl is not None:
        arr[sl] = True
    return SpatialImage(array=arr, geometry=geom, intensity_unit="mask")


def _single_case_session(
    case_id: str = "CASE_01",
    *,
    patient_id: str | None = None,
    split: str | None = None,
    rtplan_summary: dict[str, Any] | None = None,
    axes: tuple[str, str, str] = ("slice", "row", "column"),
    manifests: tuple[Any, ...] = (),
    cached_sections: dict[str, Any] | None = None,
) -> StudioSession:
    img = _simple_image(axes=axes, fill=100.0)
    mask = _simple_mask(axes=axes, sl=(slice(1, 3), slice(2, 6), slice(2, 6)))
    bundle = StudioCaseBundle(
        case_id=case_id,
        image=img,
        reference_mask=mask,
        patient_id=patient_id,
        split=split,
        rtplan_summary=rtplan_summary,
    )
    return StudioSession(
        title="Security Test Session",
        cases={case_id: bundle},
        manifests=manifests,
        _cached_sections=cached_sections or {},
    )


def _http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.putrequest(method, path, skip_host=True)
        hdrs = dict(headers or {})
        if "Host" not in hdrs:
            hdrs["Host"] = f"{host}:{port}"
        if body is not None and "Content-Length" not in hdrs:
            hdrs["Content-Length"] = str(len(body))
        for k, v in hdrs.items():
            conn.putheader(k, v)
        conn.endheaders(body)
        resp = conn.getresponse()
        resp_body = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, resp_body
    finally:
        conn.close()


def _assert_security_headers(headers: dict[str, str]) -> None:
    assert headers.get("x-content-type-options") == "nosniff"
    assert headers.get("x-frame-options") == "DENY"
    csp = headers.get("content-security-policy", "")
    assert "default-src 'self'" in csp
    assert "script-src 'self'" in csp
    assert "object-src 'none'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "http://" not in csp
    assert "https://" not in csp


def test_aud16_loopback_bind_enforcement() -> None:
    """create_studio_server rejects non-loopback hosts and serves IPv4/IPv6 loopback."""
    sess = _single_case_session()
    for bad_host in (
        "0.0.0.0",
        "",
        "   ",
        "::",
        "192.168.1.10",
        "example.com",
        " 127.0.0.1",
        "::ffff:127.0.0.1",
        "::1%lo0",
    ):
        with pytest.raises(InputError):
            create_studio_server(sess, host=bad_host, port=0)

    for good_host in ("127.0.0.1", "localhost"):
        srv = create_studio_server(sess, host=good_host, port=0)
        srv.server_close()

    # IPv6 loopback bind and live GET /api/health with Host: [::1]:<port>
    try:
        ipv6_srv = create_studio_server(sess, host="::1", port=0)
    except OSError as exc:
        pytest.skip(f"OS does not support IPv6 loopback binding: {exc}")
    ipv6_port = int(ipv6_srv.server_address[1])
    thread = threading.Thread(target=ipv6_srv.serve_forever, daemon=True)
    thread.start()
    try:
        st, headers, body = _http_request(
            "::1",
            ipv6_port,
            "GET",
            "/api/health",
            headers={"Host": f"[::1]:{ipv6_port}"},
        )
        assert st == 200
        assert json.loads(body.decode("utf-8"))["status"] == "ok"
        _assert_security_headers(headers)
    finally:
        ipv6_srv.shutdown()
        ipv6_srv.server_close()


def test_aud01_aud40_csrf_dns_rebinding_content_type_and_headers() -> None:
    """Studio HTTP handler enforces Host/Origin/Sec-Fetch-Site/Content-Type and emits headers."""
    sess = _single_case_session()
    srv = create_studio_server(sess, host="127.0.0.1", port=0)
    port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        # Allowed GETs emit security headers on HTML, static asset bytes, and JSON
        st_html, h_html, html_body = _http_request("127.0.0.1", port, "GET", "/")
        assert st_html == 200
        _assert_security_headers(h_html)

        # Extract one built asset URL from index.html to test _send_bytes security headers
        html_text = html_body.decode("utf-8")
        marker = 'src="./assets/'
        assert marker in html_text
        asset_name = html_text.split(marker, 1)[1].split('"', 1)[0]
        st_asset, h_asset, _ = _http_request("127.0.0.1", port, "GET", f"/assets/{asset_name}")
        assert st_asset == 200
        _assert_security_headers(h_asset)

        st_json, h_json, _ = _http_request("127.0.0.1", port, "GET", "/api/health")
        assert st_json == 200
        _assert_security_headers(h_json)

        # Allowed localhost alias Host header
        st_lh, h_lh, _ = _http_request(
            "127.0.0.1", port, "GET", "/api/health", headers={"Host": f"localhost:{port}"}
        )
        assert st_lh == 200
        _assert_security_headers(h_lh)

        # DNS rebinding / wrong Host / wrong port rejected with 403
        for bad_host in (f"evil.example:{port}", f"127.0.0.1:{port + 1}", "127.0.0.1"):
            st, h, _ = _http_request(
                "127.0.0.1", port, "GET", "/api/health", headers={"Host": bad_host}
            )
            assert st == 403, f"expected 403 for Host={bad_host!r}, got {st}"
            _assert_security_headers(h)

        # Missing Host header rejected with 403
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("GET", "/api/health", skip_host=True)
            conn.endheaders()
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 403
        finally:
            conn.close()

        valid_body = json.dumps({"preset": "rt_demo"}).encode("utf-8")

        # Cross-origin Origin (including 'null' and https) rejected with 403
        for bad_origin in (
            "http://evil.example",
            "null",
            f"https://127.0.0.1:{port}",
            f"http://127.0.0.1:{port + 1}",
        ):
            st, h, _ = _http_request(
                "127.0.0.1",
                port,
                "POST",
                "/api/workspace/preset",
                body=valid_body,
                headers={"Content-Type": "application/json", "Origin": bad_origin},
            )
            assert st == 403, f"expected 403 for Origin={bad_origin!r}, got {st}"
            _assert_security_headers(h)

        # Sec-Fetch-Site: cross-site rejected with 403
        st_sfs, h_sfs, _ = _http_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/workspace/preset",
            body=valid_body,
            headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
        )
        assert st_sfs == 403
        _assert_security_headers(h_sfs)

        # Missing or non-JSON Content-Type on POST rejected with 415
        for bad_headers in (
            {},
            {"Content-Type": "text/plain"},
            {"Content-Type": "application/x-www-form-urlencoded"},
        ):
            st, h, _ = _http_request(
                "127.0.0.1",
                port,
                "POST",
                "/api/workspace/preset",
                body=valid_body,
                headers=bad_headers,
            )
            assert st == 415, f"expected 415 for headers={bad_headers!r}, got {st}"
            _assert_security_headers(h)

        # Valid same-origin POST with charset parameter succeeds
        st_ok, h_ok, _ = _http_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/workspace/preset",
            body=valid_body,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Origin": f"http://127.0.0.1:{port}",
                "Sec-Fetch-Site": "same-origin",
            },
        )
        assert st_ok == 200
        _assert_security_headers(h_ok)
    finally:
        srv.shutdown()
        srv.server_close()


def test_aud17_session_path_validation_no_path_leak_and_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """save-session/load-session reject invalid paths, hide raw host paths, and handle OSError."""
    cwd_dir = tmp_path / "clean_cwd"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    ws = StudioWorkspace(_single_case_session())
    srv = create_studio_server(ws, host="127.0.0.1", port=0)
    port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        for route in ("/api/workspace/save-session", "/api/workspace/load-session"):
            for payload in (
                {"path": {}},
                {"path": ""},
                {"path": "   "},
                {"path": None},
                {},
                {"path": "bad\x00path"},
            ):
                st, _, raw = _http_request(
                    "127.0.0.1",
                    port,
                    "POST",
                    route,
                    body=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                assert st == 400, f"expected 400 for {route} payload={payload!r}, got {st}"
                assert "error" in json.loads(raw.decode("utf-8"))
        # Zero files or directories created in CWD (e.g., no "{}" folder)
        assert list(cwd_dir.iterdir()) == []

        # Direct workspace calls also reject invalid paths
        for bad_path in ("", "   ", "foo\x00bar"):
            with pytest.raises(InputError):
                ws.save_session_directory(bad_path)
            with pytest.raises(InputError):
                ws.load_session_directory(bad_path)

        # Valid save omits raw absolute host path while returning folder basename
        secret_dir = tmp_path / "secret_parent" / "my_saved_bundle"
        st, _, raw = _http_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/workspace/save-session",
            body=json.dumps({"path": str(secret_dir)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200
        body_str = raw.decode("utf-8")
        assert str(tmp_path) not in body_str
        assert str(secret_dir) not in body_str
        assert json.loads(body_str) == {"saved_path": "my_saved_bundle"}
        assert (secret_dir / "session.json").is_file()

        # PermissionError -> 403 path-free
        def _raise_perm(_path: str) -> str:
            raise PermissionError(errno.EACCES, "denied", str(secret_dir))

        monkeypatch.setattr(ws, "save_session_directory", _raise_perm)
        st_perm, _, raw_perm = _http_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/workspace/save-session",
            body=json.dumps({"path": str(secret_dir)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_perm == 403
        assert str(secret_dir) not in raw_perm.decode("utf-8")

        # FileNotFoundError -> 400 path-free
        def _raise_fnf(_path: str) -> dict[str, Any]:
            raise FileNotFoundError(errno.ENOENT, "missing", str(secret_dir))

        monkeypatch.setattr(ws, "load_session_directory", _raise_fnf)
        st_fnf, _, raw_fnf = _http_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/workspace/load-session",
            body=json.dumps({"path": str(secret_dir)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_fnf == 400
        assert str(secret_dir) not in raw_fnf.decode("utf-8")

        # Generic OSError -> 400 path-free
        def _raise_os(_path: str) -> dict[str, Any]:
            raise OSError(errno.EIO, f"I/O failure at {secret_dir}", str(secret_dir))

        monkeypatch.setattr(ws, "load_session_directory", _raise_os)
        st_os, _, raw_os = _http_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/workspace/load-session",
            body=json.dumps({"path": str(secret_dir)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_os == 400
        assert str(secret_dir) not in raw_os.decode("utf-8")
        assert str(tmp_path) not in raw_os.decode("utf-8")

        # InputError embedding raw absolute path is sanitized on session endpoints
        def _raise_input(_path: str) -> dict[str, Any]:
            raise InputError(f"Bad session under {secret_dir}/sub/file.npz")

        monkeypatch.setattr(ws, "load_session_directory", _raise_input)
        st_inp, _, raw_inp = _http_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/workspace/load-session",
            body=json.dumps({"path": str(secret_dir)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_inp == 400
        assert str(tmp_path) not in raw_inp.decode("utf-8")
    finally:
        srv.shutdown()
        srv.server_close()


def test_ca002_load_session_redacts_space_bearing_absolute_array_paths(tmp_path: Path) -> None:
    """Crafted session.json space-bearing POSIX/Windows array_file values never leak tokens."""
    ws = StudioWorkspace(_single_case_session())
    srv = create_studio_server(ws, host="127.0.0.1", port=0)
    port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        cases = (
            (
                "posix_spaces",
                lambda _d: "/Volumes/PHI Drive/Patient X/secret.npz",
                ("Volumes", "PHI", "Drive", "Patient", "X", "secret.npz"),
            ),
            (
                "win_spaces",
                lambda _d: r"C:\PHI Drive\Patient X\secret.npz",
                ("PHI", "Drive", "Patient", "X", "secret.npz"),
            ),
            (
                "win_apostrophe",
                lambda _d: r"C:\PHI Drive\Patient O'Brien\secret.npz",
                ("PHI", "Drive", "Patient", "O'Brien", "secret.npz"),
            ),
            (
                "rooted_posix_spaces",
                lambda d: str(d / "Patient X" / "secret.npz"),
                ("Patient", "X", "secret.npz"),
            ),
            (
                "rooted_posix_apostrophe",
                lambda d: str(d / "Patient O'Brien" / "secret.npz"),
                ("Patient", "O'Brien", "secret.npz"),
            ),
        )
        for name, bad_array_file_fn, forbidden_tokens in cases:
            crafted_dir = tmp_path / name
            crafted_dir.mkdir()
            bad_array_file = bad_array_file_fn(crafted_dir)
            crafted = {
                "schema": "pynumbra.studio_session",
                "schema_version": "2.0",
                "title": "Crafted",
                "cases": [
                    {
                        "case_id": "CASE_01",
                        "shape": [4, 8, 8],
                        "affine": np.diag([2.0, 1.5, 1.5, 1.0]).tolist(),
                        "coordinate_system": "LPS",
                        "intensity_unit": "HU",
                        "array_file": bad_array_file,
                    }
                ],
            }
            (crafted_dir / "session.json").write_text(json.dumps(crafted), encoding="utf-8")
            st, _, raw = _http_request(
                "127.0.0.1",
                port,
                "POST",
                "/api/workspace/load-session",
                body=json.dumps({"path": str(crafted_dir)}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert st == 400, f"expected 400 for {name}, got {st}"
            err_text = json.loads(raw.decode("utf-8"))["error"]
            for token in forbidden_tokens:
                assert token not in err_text, (
                    f"leaked token {token!r} in error {err_text!r} for {name}"
                )
    finally:
        srv.shutdown()
        srv.server_close()


def test_aud02_patient_id_persists_across_save_load_and_evaluation(tmp_path: Path) -> None:
    """patient_id clustering round-trips cleanly across save/load, audits, and bootstrap CIs."""
    # Invalid patient_id fails loudly
    with pytest.raises(ContractViolationError, match="patient_id"):
        StudioCaseBundle(case_id="BAD_PID", image=_simple_image(), patient_id="bad id spaces")

    c1 = StudioCaseBundle(
        case_id="C1",
        image=_simple_image(fill=100.0),
        reference_mask=_simple_mask(sl=(slice(0, 3), slice(1, 7), slice(1, 7))),
        patient_id="SUBJ_REPEAT",
    )
    c2 = StudioCaseBundle(
        case_id="C2",
        image=_simple_image(fill=100.0),
        reference_mask=_simple_mask(sl=(slice(0, 2), slice(1, 5), slice(1, 5))),
        patient_id="SUBJ_REPEAT",
    )
    c3 = StudioCaseBundle(
        case_id="C3",
        image=_simple_image(fill=100.0),
        reference_mask=_simple_mask(sl=(slice(1, 4), slice(2, 6), slice(2, 6))),
        patient_id="SUBJ_SINGLE",
    )
    sess = StudioSession(title="Patient Cluster Test", cases={"C1": c1, "C2": c2, "C3": c3})
    adp = CallableModelAdapter(
        lambda a: (a > 60.0).astype(np.bool_),
        name="thresh_adp",
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        output_kind="masks",
    )
    ws_before = StudioWorkspace(sess, adapters={"t": adp}, include_demo_adapters=False)
    audit_before = ws_before.imaging_cohort_audit()
    assert audit_before is not None
    assert len(audit_before["repeat_patient_clusters"]) == 1
    assert audit_before["repeat_patient_clusters"][0]["patient_id"] == "SUBJ_REPEAT"

    save_dir = tmp_path / "cluster_sess"
    ws_before.save_session_directory(str(save_dir))

    # Reload into a brand-new workspace and verify repeat-patient audit & CIs match
    ws_after = StudioWorkspace(
        _single_case_session("TMP_CASE"), adapters={"t": adp}, include_demo_adapters=False
    )
    ws_after.load_session_directory(str(save_dir))
    assert ws_after.session.cases["C1"].patient_id == "SUBJ_REPEAT"
    assert ws_after.session.cases["C2"].patient_id == "SUBJ_REPEAT"
    assert ws_after.session.cases["C3"].patient_id == "SUBJ_SINGLE"

    audit_after = ws_after.imaging_cohort_audit()
    assert audit_after == audit_before

    eval_before = ws_before.evaluate_active_model()
    eval_after = ws_after.evaluate_active_model()
    assert eval_before["cohort"]["n_included_patients"] == 2
    assert eval_after["cohort"]["n_included_patients"] == 2
    assert eval_after["cohort"]["overall"]["dice"] == eval_before["cohort"]["overall"]["dice"]

    # Legacy session.json without patient_id defaults to None
    raw = json.loads((save_dir / "session.json").read_text(encoding="utf-8"))
    for entry in raw["cases"]:
        entry.pop("patient_id", None)
    (save_dir / "session.json").write_text(json.dumps(raw), encoding="utf-8")
    legacy = StudioSession.load(save_dir)
    assert legacy.cases["C1"].patient_id is None

    # Invalid patient_id in JSON fails loudly
    raw["cases"][0]["patient_id"] = "invalid id!"
    (save_dir / "session.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ContractViolationError, match="patient_id"):
        StudioSession.load(save_dir)

    raw["cases"][0]["patient_id"] = 12345
    (save_dir / "session.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ContractViolationError, match="patient_id"):
        StudioSession.load(save_dir)


def test_aud18_schema_validation_axes_roundtrip_and_atomic_npz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load validates schema/version, restores geometry.axes, and save writes .npz atomically."""
    custom_axes = ("axial", "ap", "rl")
    sess = _single_case_session(axes=custom_axes)
    sess_dir = tmp_path / "axes_sess"
    sess.save(sess_dir)

    reloaded = StudioSession.load(sess_dir)
    assert reloaded.cases["CASE_01"].image.geometry.axes == custom_axes

    # Legacy v1.0 without axes defaults to ("slice", "row", "column")
    raw = json.loads((sess_dir / "session.json").read_text(encoding="utf-8"))
    raw["schema_version"] = "1.0"
    raw["cases"][0].pop("axes", None)
    (sess_dir / "session.json").write_text(json.dumps(raw), encoding="utf-8")
    v1_loaded = StudioSession.load(sess_dir)
    assert v1_loaded.cases["CASE_01"].image.geometry.axes == ("slice", "row", "column")

    # Invalid axes rejected
    raw["cases"][0]["axes"] = ["only_two", "axes"]
    (sess_dir / "session.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ContractViolationError, match="axes"):
        StudioSession.load(sess_dir)

    # Restore valid case entry and test schema/version rejection
    sess.save(sess_dir)
    base_raw = json.loads((sess_dir / "session.json").read_text(encoding="utf-8"))

    (sess_dir / "session.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ContractViolationError, match="object"):
        StudioSession.load(sess_dir)

    bad_schema = dict(base_raw)
    bad_schema["schema"] = "wrong.schema"
    (sess_dir / "session.json").write_text(json.dumps(bad_schema), encoding="utf-8")
    with pytest.raises(ContractViolationError, match="schema"):
        StudioSession.load(sess_dir)

    bad_ver = dict(base_raw)
    bad_ver["schema_version"] = "9.9"
    (sess_dir / "session.json").write_text(json.dumps(bad_ver), encoding="utf-8")
    with pytest.raises(UnsupportedInputError, match="schema_version"):
        StudioSession.load(sess_dir)

    # Atomic .npz write: simulated os.replace failure leaves original file intact & zero .tmp
    sess.save(sess_dir)
    orig_npz = (sess_dir / "cases" / "CASE_01.npz").read_bytes()
    real_replace = os.replace

    def _fail_npz_replace(src: Any, dst: Any) -> None:
        if str(dst).endswith(".npz"):
            raise OSError("simulated crash before replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_npz_replace)
    with pytest.raises(OSError, match="simulated crash"):
        sess.save(sess_dir)
    assert (sess_dir / "cases" / "CASE_01.npz").read_bytes() == orig_npz
    assert [p.name for p in (sess_dir / "cases").iterdir()] == ["CASE_01.npz"]


def test_aud19_reloaded_evaluate_preserves_provenance_and_manifest_sequence(tmp_path: Path) -> None:
    """evaluate_active_model on reloaded session preserves rtplan_summary, split, and manifests."""
    prior_manifest = build_run_manifest(
        run_id="studio_eval_01_deadbeef",
        workflow="studio.evaluate_cohort",
        status="completed",
        seed=0,
        model={"name": "prior_model"},
        parameters={},
        input_digests={},
        outputs={},
        findings=(),
    )
    plan = {"plan_label": "PLAN_A", "fractions": 5, "total_dose_gy": 50.0}
    sess = _single_case_session(
        case_id="P1",
        patient_id="PAT_01",
        split="val",
        rtplan_summary=plan,
        manifests=(prior_manifest,),
    )
    save_dir = tmp_path / "prov_sess"
    sess.save(save_dir)
    reloaded = StudioSession.load(save_dir)
    assert reloaded.manifests == ()
    assert len(reloaded.manifests_payload()) == 1

    adp = CallableModelAdapter(
        lambda a: (a > 50.0).astype(np.bool_),
        name="seg_adp",
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        output_kind="masks",
    )
    ws = StudioWorkspace(reloaded, adapters={"s": adp}, include_demo_adapters=False)
    res1 = ws.evaluate_active_model()
    assert res1["manifest"]["run_id"].startswith("studio_eval_02_")
    assert len(ws.session.manifests_payload()) == 2
    assert ws.session.manifests_payload()[0]["run_id"] == "studio_eval_01_deadbeef"
    assert ws.session.cases["P1"].rtplan_summary == plan
    assert ws.session.cases["P1"].split == "val"
    assert ws.session.cases["P1"].patient_id == "PAT_01"

    res2 = ws.evaluate_active_model()
    assert res2["manifest"]["run_id"].startswith("studio_eval_03_")
    assert len(ws.session.manifests_payload()) == 3


def test_aud20_mpr_scroll_warm_cache_memory_budget() -> None:
    """Warm-cache 256^3 float32 overlay slice tick allocates < 5 MiB peak memory."""
    shape = (256, 256, 256)
    geom = SpatialGeometry(
        shape=shape,
        affine=np.diag([2.0, 1.0, 1.0, 1.0]),
        coordinate_system="LPS",
    )
    img = SpatialImage(array=np.zeros(shape, dtype=np.float32), geometry=geom, intensity_unit="HU")
    ov_arr = np.zeros(shape, dtype=np.float32)
    ov_arr[128, 128, 128] = 42.5
    ov_arr[10, 10, 10] = -3.0
    ov = StudioOverlay(
        label="Large Overlay",
        image=SpatialImage(array=ov_arr, geometry=geom, intensity_unit="score"),
    )
    sess = StudioSession(
        title="Large Scroll Test",
        cases={"LARGE_01": StudioCaseBundle(case_id="LARGE_01", image=img, overlays={"ov": ov})},
    )

    # Verify native-dtype to_meta_dict avoids float64 upcast (float64 copy would be 128 MiB)
    tracemalloc.start()
    meta_direct = ov.to_meta_dict()
    _, peak_direct = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert meta_direct["min"] == pytest.approx(-3.0)
    assert meta_direct["max"] == pytest.approx(42.5)
    assert peak_direct < 5 * 1024 * 1024

    # Warm _bounds_cache on first slice call
    sess.slice_payload("LARGE_01", plane="axial", index=128, overlay_key="ov")

    tracemalloc.start()
    payload = sess.slice_payload("LARGE_01", plane="axial", index=129, overlay_key="ov")
    _, peak_scroll = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert payload["overlay_meta"]["min"] == pytest.approx(-3.0)
    assert payload["overlay_meta"]["max"] == pytest.approx(42.5)
    assert peak_scroll < 5 * 1024 * 1024


def test_aud21_lock_contention_cumulative_cap_and_generation_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """status_dict scans outside lock; cumulative cap & generation guard prevent races/OOM."""
    # 1. pub_dir.rglob('*') runs outside self._lock
    monkeypatch.chdir(tmp_path)
    pub_sub = tmp_path / "data" / "public_validation" / "sub"
    pub_sub.mkdir(parents=True)
    (pub_sub / "cohort.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    ws = StudioWorkspace(_single_case_session())
    lock_available_during_rglob: list[bool] = []
    real_rglob = Path.rglob

    def _spy_rglob(self: Path, pattern: str) -> Any:
        probe_result: list[bool] = []

        def _probe() -> None:
            acquired = ws._lock.acquire(blocking=False)  # pyright: ignore[reportPrivateUsage]
            if acquired:
                ws._lock.release()  # pyright: ignore[reportPrivateUsage]
            probe_result.append(acquired)

        t = threading.Thread(target=_probe)
        t.start()
        t.join(timeout=2)
        lock_available_during_rglob.extend(probe_result)
        return real_rglob(self, pattern)

    monkeypatch.setattr(Path, "rglob", _spy_rglob)
    status = ws.status_dict()
    assert status["local_tabular_hints"]
    assert lock_available_during_rglob
    assert all(lock_available_during_rglob)
    monkeypatch.undo()

    # 2. Cumulative MAX_DICOM_BATCH_CASES across load_dicom_batch and load_dicom_directory
    def _fake_dicom_loader(
        path: str,
        ct_series: str | None,
        rt_series: str | None,
        dose_series: str | None,
        case_id: str,
        recursive: bool,
        seg_series: str | None = None,
    ) -> StudioSession:
        _ = (path, ct_series, rt_series, dose_series, recursive, seg_series)
        return _single_case_session(case_id)

    ws_cap = StudioWorkspace(
        _single_case_session("INIT"),
        dicom_loader=_fake_dicom_loader,
    )
    batch_1 = [{"case_id": f"B_{i:02d}"} for i in range(MAX_DICOM_BATCH_CASES - 2)]
    res_1 = ws_cap.load_dicom_batch(str(tmp_path), batch_1, append=False)
    assert res_1["n_loaded"] == MAX_DICOM_BATCH_CASES - 2
    assert len(ws_cap.session.cases) == MAX_DICOM_BATCH_CASES - 2

    batch_2 = [{"case_id": f"EXTRA_{i:02d}"} for i in range(5)]
    res_2 = ws_cap.load_dicom_batch(str(tmp_path), batch_2, append=True)
    assert res_2["n_loaded"] == 2
    assert res_2["n_skipped"] == 3
    assert res_2["batch_cap_applied"] is True
    assert len(ws_cap.session.cases) == MAX_DICOM_BATCH_CASES
    assert all(s["error_code"] == "batch_cap_exceeded" for s in res_2["skipped"])

    with pytest.raises(InputError, match="cumulative cap"):
        ws_cap.load_dicom_directory(str(tmp_path), case_id="OVER_CAP", append=True)
    assert len(ws_cap.session.cases) == MAX_DICOM_BATCH_CASES

    # 3. Monotonic generation counter prevents concurrent batch load from clobbering preset switch
    ws_race_ref: list[StudioWorkspace] = []

    def _racing_loader(
        path: str,
        ct_series: str | None,
        rt_series: str | None,
        dose_series: str | None,
        case_id: str,
        recursive: bool,
        seg_series: str | None = None,
    ) -> StudioSession:
        _ = (path, ct_series, rt_series, dose_series, recursive, seg_series)
        ws_race_ref[0].switch_preset("rt_demo")
        return _single_case_session(case_id)

    ws_race = StudioWorkspace(_single_case_session("OLD"), dicom_loader=_racing_loader)
    ws_race_ref.append(ws_race)
    with pytest.raises(ContractViolationError, match="concurrently"):
        ws_race.load_dicom_batch(str(tmp_path), [{"case_id": "STALE_01"}], append=False)
    assert ws_race.status_dict()["preset_key"] == "rt_demo"
    assert "STALE_01" not in ws_race.session.cases


def test_aud22_channel_ablation_clear_multimodal_sync_and_load_compat(tmp_path: Path) -> None:
    """AUD-22: stale channel_ablation cleared, compare_adapters checks & syncs, load switches."""
    # 1. _replace_session_analysis clears both live and cached channel_ablation
    sess = _single_case_session(
        cached_sections={"channel_ablation": {"layer_name": "stale_layer", "channels": [0]}}
    )
    ws = StudioWorkspace(sess)
    assert ws.session.channels_payload()["ablation"] is not None
    ws._replace_session_analysis(  # pyright: ignore[reportPrivateUsage]
        case_id="CASE_01",
        model_spec=None,
        executed_graph=None,
        ch_diag=None,
    )
    assert ws.session.channel_ablation is None
    assert ws.session.channels_payload()["ablation"] is None

    # 2. load_session_directory calls _apply_adapter_compatibility_check()
    class _FakeFusionModule:
        def __init__(self) -> None:
            self.active_branches: dict[str, bool] = {
                "t1c_mri": True,
                "flair_mri": True,
                "rcbv_perfusion": True,
                "clinical_history": True,
            }

    class _FakeFusionAdapter:
        def __init__(self, name: str) -> None:
            self.module = _FakeFusionModule()
            self.spec = ModelSpec(
                name=name,
                adapter="fake_fusion",
                framework="fake_torch",
                task=ModelTask.SEGMENTATION,
                input_axes=("channel", "slice", "row", "column"),
                output_names=("seg",),
                capabilities=frozenset({ModelCapability.PREDICT, ModelCapability.PROBABILITIES}),
            )

        def capabilities(self) -> frozenset[ModelCapability]:
            return frozenset({ModelCapability.PREDICT, ModelCapability.PROBABILITIES})

        def predict(self, image: Any, *, case_ref: Any = None) -> PredictionBundle:
            arr = np.asarray(image, dtype=np.float32)
            # 4-branch (4, S, R, C) -> (1, 2, S, R, C) binary probability map
            fg = np.full((1, 1, *arr.shape[1:]), 0.6, dtype=np.float32)
            prob = np.concatenate([1.0 - fg, fg], axis=1)
            return PredictionBundle(
                model_name=self.spec.name,
                task=ModelTask.SEGMENTATION,
                probabilities={"seg": prob},
                case_ref=case_ref,
            )

    single_adp = CallableModelAdapter(
        lambda a: (a > 60.0).astype(np.bool_),
        name="single_fallback",
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        output_kind="masks",
    )
    fusion_a = _FakeFusionAdapter("brain_multimodal_fusion")
    fusion_b = _FakeFusionAdapter("brain_multimodal_fusion")
    save_dir = tmp_path / "ct_only_sess"
    _single_case_session("CT_ONLY").save(save_dir)

    ws_compat = StudioWorkspace(
        _single_case_session("INIT"),
        adapters={
            "fusion_a": cast(Any, fusion_a),
            "fusion_b": cast(Any, fusion_b),
            "single_fallback": single_adp,
        },
        default_model_key="fusion_a",
        include_demo_adapters=False,
    )
    ov = ws_compat.load_session_directory(str(save_dir))
    assert "adapter_switch" in ov
    assert ov["adapter_switch"]["previous_model_key"] == "fusion_a"
    assert ov["adapter_switch"]["active_model_key"] == "single_fallback"

    # 3. compare_adapters enforces _require_multimodal_case_compatible
    with pytest.raises(CapabilityError, match="zero compatible brain fusion"):
        ws_compat.compare_adapters("fusion_a", "fusion_b", case_id="CT_ONLY")

    # 4. compare_adapters syncs adapter_b branch gating on a compatible multimodal case
    mm_shape = (4, 8, 8)
    mm_img = _simple_image(shape=mm_shape, unit="intensity")
    flair_ov = StudioOverlay(
        label="FLAIR", image=_simple_image(shape=mm_shape, fill=2.0, unit="intensity")
    )
    rcbv_ov = StudioOverlay(
        label="rCBV", image=_simple_image(shape=mm_shape, fill=3.0, unit="intensity")
    )
    mm_case = StudioCaseBundle(
        case_id="MM_01",
        image=mm_img,
        overlays={"flair_mri": flair_ov, "rcbv_perfusion": rcbv_ov},
        modalities_present={
            "t1c_mri": True,
            "flair_mri": True,
            "rcbv_perfusion": True,
            "clinical_history": True,
        },
    )
    # Intentionally drift fusion_b's active_branches before comparison
    fusion_b.module.active_branches = {
        "t1c_mri": False,
        "flair_mri": False,
        "rcbv_perfusion": False,
        "clinical_history": False,
    }
    ws_mm = StudioWorkspace(
        StudioSession(title="MM Test", cases={"MM_01": mm_case}),
        adapters={"fusion_a": cast(Any, fusion_a), "fusion_b": cast(Any, fusion_b)},
        default_model_key="fusion_a",
        include_demo_adapters=False,
    )
    ws_mm.compare_adapters("fusion_a", "fusion_b", case_id="MM_01")
    assert fusion_b.module.active_branches == fusion_a.module.active_branches
    assert fusion_b.module.active_branches["flair_mri"] is True
