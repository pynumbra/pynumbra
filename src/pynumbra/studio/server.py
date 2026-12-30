# SPDX-License-Identifier: Apache-2.0
"""Lightweight stdlib HTTP server exposing PyNumbra Studio workspace and explorer routes."""

from __future__ import annotations

import ipaddress
import json
import math
import re
import socket
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any, cast

from pynumbra.analysis.channels import ChannelAblationMode
from pynumbra.artifacts.environment import package_version
from pynumbra.errors import CapabilityError, InputError, PyNumbraError
from pynumbra.studio.session import PlaneName, StudioSession
from pynumbra.studio.workspace import StudioWorkspace, inspect_csv_header

__all__ = [
    "create_studio_server",
    "serve_studio",
]

_MAX_BODY_BYTES = 2 * 1024 * 1024

_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "font-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)

_QUOTED_ABS_PATH_RE = re.compile(
    r"""(?P<q>['"])(?:[A-Za-z]:(?:\\|/)|\\|/)(?:\\.|(?!(?P=q)).)*?(?P=q)"""
)
_ABS_PATH_RE = re.compile(r"(?:[A-Za-z]:[/\\]|/)[^\s'\",;:)\]]+")

_STATIC_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".txt": "text/plain; charset=utf-8",
}

_FORBIDDEN_RAW_TOKENS = ("\x00", "\\", "..", "%00", "%2e", "%2f", "%5c")


def _load_static_html() -> bytes:
    static_file = resources.files("pynumbra.studio").joinpath("_static/index.html")
    return static_file.read_bytes()


def _validate_asset_rel_path(raw_path: str) -> str:
    """Validate and normalize a ``/assets/...`` request path against traversal attacks."""
    lowered = raw_path.lower()
    if any(tok in lowered for tok in _FORBIDDEN_RAW_TOKENS):
        raise InputError("Invalid static asset path.")
    decoded = urllib.parse.unquote(raw_path)
    if "\x00" in decoded or "\\" in decoded or ".." in decoded:
        raise InputError("Invalid static asset path.")
    if not decoded.startswith("/assets/"):
        raise InputError("Invalid static asset path.")
    rel = decoded[len("/assets/") :]
    if not rel or rel.startswith("/"):
        raise InputError("Invalid static asset path.")
    segments = rel.split("/")
    for seg in segments:
        if not seg or seg in {".", ".."} or any(ord(ch) < 32 for ch in seg):
            raise InputError("Invalid static asset path.")
    return "assets/" + "/".join(segments)


def _read_static_asset(rel_path: str) -> tuple[bytes, str] | None:
    """Load a regular file strictly contained inside ``pynumbra.studio/_static``."""
    static_root = resources.files("pynumbra.studio").joinpath("_static")
    target = static_root.joinpath(rel_path)

    if isinstance(static_root, Path) and isinstance(target, Path):
        root_resolved = static_root.resolve()
        try:
            target_resolved = target.resolve(strict=True)
        except OSError:
            return None
        if not target_resolved.is_relative_to(root_resolved) or not target_resolved.is_file():
            return None
        body = target_resolved.read_bytes()
        suffix = target_resolved.suffix.lower()
    else:
        if not target.is_file():
            return None
        body = target.read_bytes()
        suffix = Path(rel_path).suffix.lower()

    mime = _STATIC_MIME_TYPES.get(suffix, "application/octet-stream")
    return body, mime


def _validate_loopback_host(host: str) -> str:
    """Validate that ``host`` resolves strictly to a loopback bind address."""
    if type(host) is not str or not host or host != host.strip():
        raise InputError(
            "Studio server host must be a loopback address ('127.0.0.1', 'localhost', or '::1')."
        )
    if host.lower() == "localhost":
        return host
    try:
        addr = ipaddress.ip_address(host)
    except ValueError as exc:
        raise InputError(
            f"Refusing to bind Studio server to non-loopback host {host!r}; "
            "use '127.0.0.1', 'localhost', or a loopback IP address."
        ) from exc
    if not addr.is_loopback:
        raise InputError(
            f"Refusing to bind Studio server to non-loopback host {host!r}; "
            "use '127.0.0.1', 'localhost', or a loopback IP address."
        )
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.scope_id is not None:
            raise InputError(
                f"Refusing to bind Studio server to zone-scoped IPv6 host {host!r}; "
                "use canonical '::1' without a zone identifier."
            )
        if addr.ipv4_mapped is not None:
            raise InputError(
                f"Refusing to bind Studio server to IPv4-mapped IPv6 host {host!r}; "
                "use '127.0.0.1' or '::1'."
            )
    return host


def _allowed_hosts_for_bind(host: str, port: int) -> tuple[frozenset[str], frozenset[str]]:
    """Build exact allowed ``Host`` and ``Origin`` header sets for a loopback bind."""
    names = {"127.0.0.1", "localhost", "[::1]"}
    if host.lower() != "localhost":
        addr = ipaddress.ip_address(host)
        canonical = addr.compressed.lower()
        names.add(f"[{canonical}]" if addr.version == 6 else canonical)
    allowed_hosts = {f"{name}:{port}" for name in names}
    if port == 80:
        allowed_hosts.update(names)
    allowed_origins = {f"http://{h}" for h in allowed_hosts}
    return frozenset(allowed_hosts), frozenset(allowed_origins)


def _require_path_field(body: dict[str, Any], field: str = "path") -> str:
    """Require a non-empty, null-byte-free string path field in a JSON object."""
    raw = body.get(field)
    if not isinstance(raw, str) or "\x00" in raw or not raw.strip():
        raise InputError(f"Field {field!r} must be a non-empty string without null bytes.")
    return raw.strip()


def _safe_session_label(saved_path: str) -> str:
    """Return a path-free session folder label without exposing absolute host paths."""
    p = Path(saved_path)
    return p.parent.name or p.name or "session"


def _sanitize_error_message(message: str, raw_path: str | None = None) -> str:
    """Strip raw requested and absolute filesystem paths from error strings."""
    cleaned = " ".join(message.strip().split())
    if raw_path:
        try:
            resolved = str(Path(raw_path).expanduser().resolve(strict=False))
        except (OSError, ValueError):
            resolved = ""
        for candidate in (resolved, raw_path):
            if candidate and candidate in cleaned:
                cleaned = cleaned.replace(candidate, "<session_path>")
    cleaned = _QUOTED_ABS_PATH_RE.sub(r"\g<q><path>\g<q>", cleaned)
    return _ABS_PATH_RE.sub("<path>", cleaned)


def create_studio_server(
    target: StudioSession | StudioWorkspace,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a loopback-only ``ThreadingHTTPServer`` bound to ``host:port`` for ``target``."""
    _validate_loopback_host(host)
    workspace = target if isinstance(target, StudioWorkspace) else StudioWorkspace(target)
    allowed_hosts: frozenset[str] = frozenset()
    allowed_origins: frozenset[str] = frozenset()

    class _StudioHandler(BaseHTTPRequestHandler):
        disable_nagle_algorithm = True

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", _CONTENT_SECURITY_POLICY)

        def _send_json(self, status: int, payload: Any, *, filename: str | None = None) -> None:
            body = json.dumps(
                payload,
                sort_keys=True,
                ensure_ascii=True,
                separators=(",", ":"),
            ).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            if filename is not None:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers()
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self._send_security_headers()
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, body: bytes) -> None:
            self._send_bytes(HTTPStatus.OK, body, "text/html; charset=utf-8")

        def _validate_request_origin(self) -> bool:
            """Reject DNS-rebinding ``Host``, cross-origin ``Origin``, and cross-site fetches."""
            raw_hosts = self.headers.get_all("Host")
            if not raw_hosts or len(raw_hosts) != 1:
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Forbidden: missing or invalid Host header."},
                )
                return False
            host_header = raw_hosts[0].strip().lower()
            if host_header not in allowed_hosts:
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Forbidden: disallowed Host header."},
                )
                return False

            raw_origins = self.headers.get_all("Origin")
            if raw_origins is not None:
                if len(raw_origins) != 1:
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"error": "Forbidden: invalid Origin header."},
                    )
                    return False
                origin_val = raw_origins[0].strip().lower()
                if origin_val not in allowed_origins:
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"error": "Forbidden: cross-origin request rejected."},
                    )
                    return False

            raw_sfs = self.headers.get_all("Sec-Fetch-Site")
            if raw_sfs is not None and any(v.strip().lower() == "cross-site" for v in raw_sfs):
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Forbidden: cross-site request rejected."},
                )
                return False
            return True

        def _validate_json_content_type(self) -> bool:
            """Require ``Content-Type: application/json`` media type on POST requests."""
            raw_cts = self.headers.get_all("Content-Type")
            if not raw_cts or len(raw_cts) != 1:
                self._send_json(
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    {"error": "Content-Type must be application/json."},
                )
                return False
            media_type = raw_cts[0].split(";", 1)[0].strip().lower()
            if media_type != "application/json":
                self._send_json(
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    {"error": "Content-Type must be application/json."},
                )
                return False
            return True

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise InputError(f"Invalid Content-Length header {raw_len!r}.") from exc
            if length < 0 or length > _MAX_BODY_BYTES:
                raise InputError(f"Request payload length {length} exceeds limit.")
            if length == 0:
                return {}
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise InputError(f"Malformed JSON request body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise InputError("JSON request body must be an object.")
            return cast(dict[str, Any], parsed)

        def do_GET(self) -> None:
            if not self._validate_request_origin():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            session = workspace.session

            if path in {"/", "/index.html"}:
                self._send_html(_load_static_html())
                return
            if path.startswith("/assets/") or path == "/assets":
                try:
                    rel = _validate_asset_rel_path(path)
                except InputError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                asset = _read_static_asset(rel)
                if asset is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown asset: {path}"})
                    return
                body, mime = asset
                self._send_bytes(HTTPStatus.OK, body, mime)
                return
            if path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "version": package_version("pynumbra"),
                        "n_cases": len(session.cases),
                    },
                )
                return
            if path == "/api/workspace/status":
                self._send_json(HTTPStatus.OK, workspace.status_dict())
                return
            if path == "/api/workspace/browse":
                try:
                    browse_path = qs.get("path", [None])[0]
                    inc_raw = (qs.get("include_files", ["0"])[0] or "0").strip().lower()
                    include_files = inc_raw in {"1", "true", "yes"}
                    self._send_json(
                        HTTPStatus.OK,
                        workspace.browse_local_directory(
                            browse_path,
                            include_tabular_files=include_files,
                        ),
                    )
                except (PyNumbraError, OSError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            if path == "/api/overview":
                self._send_json(HTTPStatus.OK, session.overview_dict())
                return
            if path == "/api/cohort":
                self._send_json(HTTPStatus.OK, session.cohort_payload())
                return
            if path == "/api/imaging-audit":
                self._send_json(HTTPStatus.OK, workspace.imaging_cohort_audit())
                return
            if path == "/api/graph":
                self._send_json(HTTPStatus.OK, session.graph_payload())
                return
            if path == "/api/channels":
                self._send_json(HTTPStatus.OK, session.channels_payload())
                return
            if path == "/api/comparison":
                self._send_json(HTTPStatus.OK, session.comparison_payload())
                return
            if path == "/api/analytics":
                self._send_json(HTTPStatus.OK, session.analytics_payload())
                return
            if path == "/api/interventions":
                self._send_json(HTTPStatus.OK, session.interventions_payload())
                return
            if path == "/api/discovery":
                self._send_json(HTTPStatus.OK, session.discovery_payload())
                return
            if path == "/api/nlp":
                self._send_json(HTTPStatus.OK, session.nlp_payload())
                return
            if path == "/api/tabular":
                self._send_json(HTTPStatus.OK, session.tabular_payload())
                return
            if path == "/api/manifests":
                self._send_json(HTTPStatus.OK, session.manifests_payload())
                return
            if path == "/api/export/session.json":
                self._send_json(
                    HTTPStatus.OK,
                    session.full_export_dict(),
                    filename="pynumbra-studio-session.json",
                )
                return
            if path == "/api/explorer/overview":
                try:
                    cid = qs.get("case_id", [None])[0]
                    self._send_json(HTTPStatus.OK, workspace.explorer_overview(case_id=cid))
                except CapabilityError as exc:
                    self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
                except PyNumbraError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            if path == "/api/explorer/layer":
                try:
                    if not session.cases:
                        raise CapabilityError(
                            "imaging_cases",
                            "studio_workspace",
                            "Active session contains no spatial imaging volumes "
                            "(tabular / multi-omic session only).",
                        )
                    cid = qs.get("case_id", [sorted(session.cases)[0]])[0]
                    layer = qs.get("layer", [""])[0]
                    sl_raw = qs.get("slice", [None])[0]
                    sl_idx = int(sl_raw) if sl_raw is not None else None
                    self._send_json(
                        HTTPStatus.OK,
                        workspace.explorer_layer_maps(cid, layer, slice_index=sl_idx),
                    )
                except CapabilityError as exc:
                    self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
                except (ValueError, PyNumbraError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            parts = [urllib.parse.unquote(seg) for seg in path.strip("/").split("/") if seg]
            if (
                len(parts) == 4
                and parts[0] == "api"
                and parts[1] == "cases"
                and parts[3] == "slice"
            ):
                case_id = parts[2]
                plane_raw = qs.get("plane", ["axial"])[0]
                idx_str = qs.get("index", [None])[0]
                overlay_key = qs.get("overlay", [None])[0]
                mask_key = qs.get("mask", qs.get("mask_key", [None]))[0]
                try:
                    idx_val = int(idx_str) if idx_str is not None else None
                    payload = session.slice_payload(
                        case_id,
                        plane=cast(PlaneName, plane_raw),
                        index=idx_val,
                        overlay_key=overlay_key,
                        mask_key=mask_key,
                    )
                except (ValueError, PyNumbraError) as exc:
                    status = (
                        HTTPStatus.NOT_FOUND
                        if case_id not in session.cases
                        else HTTPStatus.BAD_REQUEST
                    )
                    self._send_json(status, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return
            if (
                len(parts) == 4
                and parts[0] == "api"
                and parts[1] == "cases"
                and parts[3] == "voxel"
            ):
                case_id = parts[2]
                mask_key = qs.get("mask", qs.get("mask_key", [None]))[0]
                try:
                    s_raw = qs.get("s", [None])[0]
                    r_raw = qs.get("r", [None])[0]
                    c_raw = qs.get("c", [None])[0]
                    if s_raw is None or r_raw is None or c_raw is None:
                        raise ValueError("Missing required voxel indices: s, r, c.")
                    payload = session.voxel_payload(
                        case_id,
                        s=int(s_raw),
                        r=int(r_raw),
                        c=int(c_raw),
                        mask_key=mask_key,
                    )
                except (ValueError, PyNumbraError) as exc:
                    status = (
                        HTTPStatus.NOT_FOUND
                        if case_id not in session.cases
                        else HTTPStatus.BAD_REQUEST
                    )
                    self._send_json(status, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        def _dispatch_post(self, path: str, body: dict[str, Any]) -> tuple[int, Any]:
            if path == "/api/workspace/preset":
                preset = str(body.get("preset", ""))
                return HTTPStatus.OK, workspace.switch_preset(preset)
            if path == "/api/workspace/scan-dicom":
                folder = str(body.get("path", ""))
                rec = bool(body.get("recursive", True))
                return HTTPStatus.OK, workspace.scan_dicom_directory(folder, recursive=rec)
            if path == "/api/workspace/load-dicom":
                folder = str(body.get("path", ""))
                ct_s = cast(str | None, body.get("ct_series"))
                rt_s = cast(str | None, body.get("rtstruct_series"))
                dose_s = cast(str | None, body.get("rtdose_series"))
                seg_raw = body.get("seg_series")
                if seg_raw is not None and not isinstance(seg_raw, str):
                    raise InputError("Field 'seg_series' must be a string or null.")
                seg_s: str | None = seg_raw
                cid = str(body.get("case_id", "DICOM_CASE_01"))
                rec = bool(body.get("recursive", True))
                append_raw = body.get("append", False)
                if not isinstance(append_raw, bool):
                    raise InputError("Field 'append' must be a boolean.")
                pid_raw = body.get("patient_id")
                if pid_raw is not None and not isinstance(pid_raw, str):
                    raise InputError("Field 'patient_id' must be a string or null.")
                return (
                    HTTPStatus.OK,
                    workspace.load_dicom_directory(
                        folder,
                        ct_series=ct_s,
                        rtstruct_series=rt_s,
                        rtdose_series=dose_s,
                        seg_series=seg_s,
                        case_id=cid,
                        recursive=rec,
                        append=append_raw,
                        patient_id=pid_raw,
                    ),
                )
            if path == "/api/workspace/load-dicom-batch":
                raw_path = body.get("path")
                if not isinstance(raw_path, str) or not raw_path.strip():
                    raise InputError("Field 'path' must be a non-empty string.")
                raw_cases = body.get("cases")
                if not isinstance(raw_cases, list) or not raw_cases:
                    raise InputError("Field 'cases' must be a non-empty list of objects.")
                validated_cases: list[dict[str, Any]] = []
                for idx, item in enumerate(cast(list[Any], raw_cases)):
                    if not isinstance(item, dict):
                        raise InputError(f"Field 'cases[{idx}]' must be a JSON object.")
                    validated_cases.append(cast(dict[str, Any], item))
                rec_raw = body.get("recursive", True)
                if not isinstance(rec_raw, bool):
                    raise InputError("Field 'recursive' must be a boolean.")
                append_raw = body.get("append", False)
                if not isinstance(append_raw, bool):
                    raise InputError("Field 'append' must be a boolean.")
                max_cases_raw = body.get("max_cases")
                if max_cases_raw is not None and (
                    isinstance(max_cases_raw, bool) or not isinstance(max_cases_raw, int)
                ):
                    raise InputError("Field 'max_cases' must be a positive integer or null.")
                return (
                    HTTPStatus.OK,
                    workspace.load_dicom_batch(
                        raw_path.strip(),
                        validated_cases,
                        recursive=rec_raw,
                        append=append_raw,
                        max_cases=max_cases_raw,
                    ),
                )
            if path == "/api/workspace/inspect-csv":
                raw_path = body.get("path")
                if not isinstance(raw_path, str) or not raw_path.strip():
                    raise InputError("Field 'path' must be a non-empty string.")
                return HTTPStatus.OK, inspect_csv_header(raw_path)
            if path == "/api/workspace/load-tabular":
                raw_path = body.get("path")
                if not isinstance(raw_path, str) or not raw_path.strip():
                    raise InputError("Field 'path' must be a non-empty string.")
                raw_fmt = body.get("format", "auto")
                if not isinstance(raw_fmt, str) or not raw_fmt.strip():
                    raise InputError("Field 'format' must be a non-empty string.")
                raw_unit = body.get("time_unit", "months")
                if not isinstance(raw_unit, str) or not raw_unit.strip():
                    raise InputError("Field 'time_unit' must be a non-empty string.")
                raw_horizon = body.get("survival_horizon")
                if raw_horizon is None:
                    horizon_val: float | None = None
                elif isinstance(raw_horizon, bool) or not isinstance(raw_horizon, int | float):
                    raise InputError(
                        "Field 'survival_horizon' must be a finite positive number or null."
                    )
                else:
                    horizon_val = float(raw_horizon)
                    if not math.isfinite(horizon_val) or horizon_val <= 0.0:
                        raise InputError(
                            "Field 'survival_horizon' must be a finite positive number or null."
                        )

                def _opt_str(field_name: str) -> str | None:
                    val = body.get(field_name)
                    if val is None:
                        return None
                    if not isinstance(val, str):
                        raise InputError(f"Field {field_name!r} must be a string or null.")
                    stripped = val.strip()
                    return stripped or None

                return (
                    HTTPStatus.OK,
                    workspace.load_tabular_cohort(
                        raw_path.strip(),
                        fmt=raw_fmt.strip(),
                        time_col=_opt_str("time_col"),
                        event_col=_opt_str("event_col"),
                        label_col=_opt_str("label_col"),
                        score_col=_opt_str("score_col"),
                        subgroup_col=_opt_str("subgroup_col"),
                        site_col=_opt_str("site_col"),
                        patient_col=_opt_str("patient_col"),
                        time_unit=raw_unit.strip(),
                        survival_horizon=horizon_val,
                    ),
                )
            if path == "/api/workspace/export-slicer":
                raw_cid = body.get("case_id")
                if not isinstance(raw_cid, str) or not raw_cid.strip():
                    raise InputError("Field 'case_id' must be a non-empty string.")
                raw_out = body.get("output_dir")
                if not isinstance(raw_out, str) or not raw_out.strip():
                    raise InputError("Field 'output_dir' must be a non-empty string.")
                ow_raw = body.get("overwrite", False)
                if not isinstance(ow_raw, bool):
                    raise InputError("Field 'overwrite' must be a boolean.")
                return (
                    HTTPStatus.OK,
                    workspace.export_case_for_slicer(
                        raw_cid.strip(), raw_out.strip(), overwrite=ow_raw
                    ),
                )
            if path == "/api/workspace/load-session":
                session_path = _require_path_field(body, "path")
                return HTTPStatus.OK, workspace.load_session_directory(session_path)
            if path == "/api/workspace/save-session":
                session_path = _require_path_field(body, "path")
                saved = workspace.save_session_directory(session_path)
                return HTTPStatus.OK, {"saved_path": _safe_session_label(saved)}
            if path == "/api/workspace/run-model":
                model_key = str(body.get("model_key", ""))
                cid = cast(str | None, body.get("case_id"))
                return HTTPStatus.OK, workspace.run_model_on_case(model_key, case_id=cid)
            if path == "/api/workspace/compare-models":
                raw_a = body.get("model_a")
                raw_b = body.get("model_b")
                if not isinstance(raw_a, str) or not raw_a.strip():
                    raise InputError("Field 'model_a' must be a non-empty string.")
                if not isinstance(raw_b, str) or not raw_b.strip():
                    raise InputError("Field 'model_b' must be a non-empty string.")
                cid_raw = body.get("case_id")
                if cid_raw is not None and not isinstance(cid_raw, str):
                    raise InputError("Field 'case_id' must be a string or null.")
                return (
                    HTTPStatus.OK,
                    workspace.compare_adapters(
                        raw_a.strip(),
                        raw_b.strip(),
                        case_id=cid_raw.strip() if cid_raw else None,
                    ),
                )
            if path == "/api/workspace/evaluate":
                raw_case_ids = body.get("case_ids")
                case_ids: list[str] | None = None
                if raw_case_ids is not None:
                    if not isinstance(raw_case_ids, list) or not all(
                        isinstance(x, str) for x in cast(list[Any], raw_case_ids)
                    ):
                        raise InputError("Field 'case_ids' must be a list of strings or null.")
                    case_ids = list(cast(list[str], raw_case_ids))
                raw_thr = body.get("threshold", 0.5)
                if isinstance(raw_thr, bool) or not isinstance(raw_thr, int | float):
                    raise InputError("Field 'threshold' must be a numeric value in [0, 1].")
                return (
                    HTTPStatus.OK,
                    workspace.evaluate_active_model(
                        case_ids=case_ids,
                        threshold=float(raw_thr),
                    ),
                )
            if path == "/api/explorer/ablate-channels":
                if not workspace.session.cases:
                    raise CapabilityError(
                        "imaging_cases",
                        "studio_workspace",
                        "Active session contains no spatial imaging volumes "
                        "(tabular / multi-omic session only).",
                    )
                cid_raw = body.get("case_id")
                if cid_raw is not None and not isinstance(cid_raw, str):
                    raise InputError("Field 'case_id' must be a string or null.")
                cid = cid_raw if cid_raw else sorted(workspace.session.cases)[0]
                layer = str(body.get("layer_name", ""))
                ch_raw = body.get("channels", [])
                channels = [int(x) for x in cast(list[Any], ch_raw)]
                mode = cast(ChannelAblationMode, str(body.get("mode", "zero")))
                sl_raw = body.get("slice")
                sl_idx = int(sl_raw) if sl_raw is not None else None
                return (
                    HTTPStatus.OK,
                    workspace.explorer_ablate_channels(
                        cid,
                        layer_name=layer,
                        channels=channels,
                        mode=mode,
                        slice_index=sl_idx,
                    ),
                )
            if path == "/api/explorer/occlude":
                if not workspace.session.cases:
                    raise CapabilityError(
                        "imaging_cases",
                        "studio_workspace",
                        "Active session contains no spatial imaging volumes "
                        "(tabular / multi-omic session only).",
                    )
                cid_raw = body.get("case_id")
                if cid_raw is not None and not isinstance(cid_raw, str):
                    raise InputError("Field 'case_id' must be a string or null.")
                cid = cid_raw if cid_raw else sorted(workspace.session.cases)[0]
                return (
                    HTTPStatus.OK,
                    workspace.explorer_occlude_region(
                        cid,
                        s=int(body.get("s", 0)),
                        r=int(body.get("r", 0)),
                        c=int(body.get("c", 0)),
                        radius=int(body.get("radius", 3)),
                        fill_value=float(body.get("fill_value", -1000.0)),
                    ),
                )
            if path == "/api/explorer/multimodal-probe":
                if not workspace.session.cases:
                    raise CapabilityError(
                        "imaging_cases",
                        "studio_workspace",
                        "Active session contains no spatial imaging volumes "
                        "(tabular / multi-omic session only).",
                    )
                cid_raw = body.get("case_id")
                if cid_raw is not None and not isinstance(cid_raw, str):
                    raise InputError("Field 'case_id' must be a string or null.")
                cid = cid_raw if cid_raw else sorted(workspace.session.cases)[0]
                raw_mods = body.get("active_modalities", {})
                if not isinstance(raw_mods, dict):
                    raise InputError("Field 'active_modalities' must be a JSON object.")
                validated_mods: dict[str, bool] = {}
                for raw_k, raw_v in cast(dict[Any, Any], raw_mods).items():
                    if not isinstance(raw_k, str):
                        raise InputError("Keys in 'active_modalities' must be strings.")
                    if not isinstance(raw_v, bool):
                        raise InputError(
                            f"Field 'active_modalities[{raw_k!r}]' must be a boolean, "
                            f"got {type(raw_v).__name__}."
                        )
                    validated_mods[raw_k] = raw_v
                return (
                    HTTPStatus.OK,
                    workspace.explorer_multimodal_probe(
                        cid,
                        active_modalities=validated_mods,
                    ),
                )
            return HTTPStatus.NOT_FOUND, {"error": f"Unknown POST route: {path}"}

        def do_POST(self) -> None:
            if not self._validate_request_origin():
                return
            if not self._validate_json_content_type():
                return
            path = urllib.parse.urlparse(self.path).path
            requested_session_path: str | None = None
            try:
                body = self._read_json_body()
                if path in {"/api/workspace/load-session", "/api/workspace/save-session"}:
                    raw_p = body.get("path")
                    if isinstance(raw_p, str):
                        requested_session_path = raw_p.strip() or None
                status, payload = self._dispatch_post(path, body)
                self._send_json(status, payload)
            except CapabilityError as exc:
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
            except PermissionError:
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Permission denied accessing the requested filesystem path."},
                )
            except FileNotFoundError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Requested file or directory was not found."},
                )
            except IsADirectoryError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Expected a file path, but a directory was provided."},
                )
            except NotADirectoryError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Expected a directory path, but a file was provided."},
                )
            except OSError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Filesystem operation failed."},
                )
            except (ValueError, TypeError, KeyError, PyNumbraError) as exc:
                err_msg = (
                    _sanitize_error_message(str(exc), requested_session_path)
                    if path in {"/api/workspace/load-session", "/api/workspace/save-session"}
                    else str(exc)
                )
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": err_msg})

    server_cls: type[ThreadingHTTPServer] = ThreadingHTTPServer
    if host.lower() != "localhost" and ipaddress.ip_address(host).version == 6:

        class _IPv6ThreadingHTTPServer(ThreadingHTTPServer):
            address_family = socket.AF_INET6

        server_cls = _IPv6ThreadingHTTPServer

    server = server_cls((host, port), _StudioHandler)
    bound_port = int(server.server_address[1])
    allowed_hosts, allowed_origins = _allowed_hosts_for_bind(host, bound_port)
    return server


def serve_studio(
    target: StudioSession | StudioWorkspace,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
) -> None:
    """Serve ``target`` interactively until interrupted."""
    server = create_studio_server(target, host=host, port=port)
    bound_port = int(server.server_address[1])
    display_host = f"[{host}]" if ":" in host else host
    url = f"http://{display_host}:{bound_port}/"
    print(f"PyNumbra Studio running at {url} (research use only; Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
