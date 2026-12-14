# SPDX-License-Identifier: Apache-2.0
"""Lightweight stdlib HTTP server exposing read-only PyNumbra Studio JSON and UI routes."""

from __future__ import annotations

import json
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any, cast

from pynumbra.artifacts.environment import package_version
from pynumbra.errors import PyNumbraError
from pynumbra.studio.session import PlaneName, StudioSession

__all__ = [
    "create_studio_server",
    "serve_studio",
]


def _load_static_html() -> bytes:
    static_file = resources.files("pynumbra.studio").joinpath("_static/index.html")
    return static_file.read_bytes()


def create_studio_server(
    session: StudioSession,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a read-only ``ThreadingHTTPServer`` bound to ``host:port`` for ``session``."""
    html_bytes = _load_static_html()

    class _StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status: int, payload: Any, *, filename: str | None = None) -> None:
            body = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            if filename is not None:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, body: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in {"/", "/index.html"}:
                self._send_html(html_bytes)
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
            if path == "/api/overview":
                self._send_json(HTTPStatus.OK, session.overview_dict())
                return
            if path == "/api/cohort":
                self._send_json(HTTPStatus.OK, session.cohort_payload())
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
                try:
                    idx_val = int(idx_str) if idx_str is not None else None
                    payload = session.slice_payload(
                        case_id,
                        plane=cast(PlaneName, plane_raw),
                        index=idx_val,
                        overlay_key=overlay_key,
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
                try:
                    s_raw = qs.get("s", [None])[0]
                    r_raw = qs.get("r", [None])[0]
                    c_raw = qs.get("c", [None])[0]
                    if s_raw is None or r_raw is None or c_raw is None:
                        raise ValueError("Missing required voxel indices: s, r, c.")
                    payload = session.voxel_payload(
                        case_id, s=int(s_raw), r=int(r_raw), c=int(c_raw)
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

    return ThreadingHTTPServer((host, port), _StudioHandler)


def serve_studio(
    session: StudioSession,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
) -> None:
    """Serve ``session`` interactively until interrupted."""
    server = create_studio_server(session, host=host, port=port)
    bound_port = int(server.server_address[1])
    url = f"http://{host}:{bound_port}/"
    print(f"PyNumbra Studio running at {url} (research use only; Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
