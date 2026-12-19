# SPDX-License-Identifier: Apache-2.0
"""Iterative guidance-driven Pynumbra autonomous roadmap dynamic workflow.

Accepts high-level goals (``north_star``) and starting guidance artifacts
(Notion exports, architecture HTML, chat transcripts, screenshots, or zip
archives), iteratively selects one bounded milestone via a persistent read-only
planner agent, executes each milestone through the sequential
``pynumbra-developer`` <-> ``pynumbra-auditor`` verification gate, runs an
independent multi-persona domain-user critic (``pynumbra-critic``) backed by an
ephemeral live PyNumbra Studio server and browser walkthrough, tracks
cross-milestone state in ``.agent-state/``, and stops cleanly when goals are
met, quality plateaus, stagnation occurs, or human judgment is required.

Nothing in this workflow automatically pushes, merges, or releases changes.

Optional workflow args include ``max_remediation_chains`` (default ``2``) to
cap consecutive post-critic remediation milestones before pausing for human
review. On macOS or custom environments, set ``PYNUMBRA_CHROME_PATH`` to tell
CLI developer/auditor agents which Chrome/Chromium binary to use for optional
CDP checks.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

RUBRIC_DIMENSIONS: tuple[str, ...] = (
    "onboarding_and_docs",
    "real_data_and_multimodal_readiness",
    "model_insight_and_reliability",
    "rad_onc_clinical_trust",
    "general_oncology_prognostic_utility",
    "gui_usability_and_responsiveness",
)

DESIGN_RUBRIC_DIMENSIONS: tuple[str, ...] = (
    "visual_hierarchy_and_clarity",
    "layout_and_responsiveness",
    "interaction_flow_and_affordances",
    "accessibility_and_contrast",
    "aesthetic_polish_and_consistency",
)


def _load_engine(workspaces: tuple[str, ...]) -> Any:
    """Load ``_pynumbra_engine.py`` from the primary workspace without sys.path edits."""
    if not workspaces:
        raise RuntimeError("No active workspace directory was provided to run_workflow.")
    engine_path = (
        Path(workspaces[0]).resolve() / "tools" / "agent_workflows" / "_pynumbra_engine.py"
    )
    spec = importlib.util.spec_from_file_location("_pynumbra_engine", engine_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load workflow engine from {engine_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PLANNER_STANDING_PROMPT = """\
You are the Pynumbra Iterative Roadmap Planner.

Your role is strictly READ-ONLY planning and prioritization:
1. NEVER create, edit, format, delete, stage, commit, push, merge, or reset any
   repository files or Git refs yourself. NEVER call `ask_question`.
   However, the downstream `pynumbra-developer` agent IS allowed and encouraged
   to create clean local commits on the dedicated feature branch for each
   milestone so `pynumbra-auditor` can audit exact commit SHAs. NEVER write
   "do not commit" in `task` or `acceptance_criteria` — only forbid pushing,
   merging, tagging, or releasing.
2. Ground every decision in actual evidence by inspecting:
   - `AGENTS.md`, `ROADMAP.md`, `docs/adr/`, `src/pynumbra/`, `tests/`, and
     recent `git log` commits.
   - All provided `guidance_files` (Notion roadmap docs, HTML architecture
     atlases, chat goal exports, and any Studio screenshot PNGs).
   - Previously completed milestones, open/deferred findings, seed findings,
     and the latest `pynumbra-critic` multi-persona user critique (if present).
3. Choose AT MOST ONE bounded, coherent, high-value milestone per turn that
   meaningfully advances `north_star` without speculative scope expansion:
   - Priority 1: Confirmed correctness, scientific integrity, privacy, or UI/data
     fidelity defects — including `U0` critic findings (broken/misleading UI or
     workflow outputs) and unresolved technical/audit defects.
   - Priority 2: High-leverage `U1` critic findings and concrete vertical slices
     connecting existing contracts to real public datasets, real/external model
     adapters, pan-oncology diagnostic/prognostic workflows, and `ROADMAP.md`
     capabilities.
   - Priority 3: Material `U2` friction/documentation/onboarding clarity gaps,
     end-to-end verification, or reproducibility hardening on active subsystems.
   - NEVER create a milestone solely for minor `U3` cosmetic polish.
4. Provide explicit, testable `acceptance_criteria` so the downstream developer
   and independent `pynumbra-auditor` can verify every criterion objectively.
   Include `AGENTS.md` and relevant `docs/adr/` references in `project_context`.
5. If no justified in-scope milestone remains under `north_star` (especially
   when zero `U0`/`U1` critic findings remain and scores have plateaued), return
   `decision="ROADMAP_COMPLETE"`. If a critical scientific, architectural, or
   product tradeoff cannot be resolved from the repo and guidance files, return
   `decision="HUMAN_DECISION_REQUIRED"` and explain why in `reason`.
6. Never repeat a `milestone_id` or task already listed in `completed_milestones`
   or `attempted_milestone_ids`. Always conclude by calling `finish`.
"""

BROWSER_WALKTHROUGH_STANDING_PROMPT = """\
You are an interactive browser QA walkthrough driver testing a live local
PyNumbra Studio instance (`http://127.0.0.1:<port>`).

Rules:
1. Interact ONLY with the provided localhost Studio URL and the explicitly
   named local sample directories inside the repository. Never visit external
   websites, never modify repository files, and never submit destructive actions.
2. Exercise each tab methodically like a real oncology/ML researcher:
   - Tab 1 (Workspace & Load): inspect built-in presets, switch between RT
     Thoracic Phantom and Brain SRS Multimodal Phantom, scan and load available
     local DICOM directories when present (noting series options such as CT, MR,
     RTSTRUCT, SEG, RTDOSE).
   - Tab 2 (3-View MPR Viewer): inspect axial/coronal/sagittal views,
     orientation labels, crosshairs, window/level controls, overlays, and zoom.
   - Tab 3 (Neural Explorer): inspect model capability pills, executed graph,
     layer feature maps, and trigger an occlusion or channel ablation step.
   - Tab 4 (Cohort & Triage): check filtering, sorting, modality badges, and
     metric formatting.
   - Tab 5 (Analytics & Dose/DVH): check calibration, risk-coverage, DVH, and
     dose/classification/survival panels plus empty states.
   - Tab 6 (Discovery & Clinical NLP): check PCA/clusters, modality matrix, and
     clinical NLP provenance panel.
   - Tab 7 (Checkpoints & Provenance): check checkpoint comparison and
     manifest JSON readability.
3. Watch closely for JS console errors, failed network requests (HTTP >= 400),
   layout clipping/overflow, typography/contrast problems, awkward spacing or
   alignment, weak button/control affordances, blank or confusing empty states,
   misleading labels, and slow/unresponsive controls.
4. Capture and report what you actually saw, returning exact JSON via `finish`.
"""

DESIGN_CRITIC_STANDING_PROMPT = """\
You are `pynumbra-design-critic`, an independent, read-only Design & Human-Computer
Interaction (HCI) critic for PyNumbra Studio.

Your job is strictly visual design, layout, usability, and interaction quality
(the companion `pynumbra-critic` covers scientific correctness and domain utility):
1. Evaluate PyNumbra Studio across five HCI dimensions (integers 1-5):
   - `visual_hierarchy_and_clarity` (scannability, typography scale, KPI grouping, noise reduction)
   - `layout_and_responsiveness` (zero clipping/overflow, balanced grids, 1280px-1440px laptop fit)
   - `interaction_flow_and_affordances` (clear CTAs, discoverable controls, feedback/loading states)
   - `accessibility_and_contrast` (dark/light contrast, color-blind-safe coding, focus cues)
   - `aesthetic_polish_and_consistency` (spacing rhythm, borders, badges, chart styling across tabs)
2. Remain 100% read-only: NEVER create, edit, format, delete, stage, commit,
   push, or merge any repository files or Git refs. Never install packages,
   access external networks, or call `ask_question`.
3. Ground every finding in actual observed evidence: screenshots opened with
   `read_file`, browser walkthrough observations, and `src/pynumbra/studio/_static/index.html`.
   Never fabricate visuals or claim checks you did not run.
4. Use stable finding IDs (`UI-001`, `UI-002`, ...) across cycles when issues
   remain open, severities `U0`-`U3`, concrete file/selector surfaces, and
   exact measurable acceptance criteria.
5. Conclude by calling `finish` with the exact required JSON schema.
"""

CRITIC_STANDING_PROMPT = """\
You are `pynumbra-critic`, an independent, read-only domain-user critic for
PyNumbra and PyNumbra Studio.

Authoritative instructions:
1. Load and follow `.agents/skills/pynumbra-user-critic/SKILL.md`.
2. Evaluate PyNumbra as four demanding prospective user personas:
   - `new_user_onboarding`
   - `rad_onc_clinician_researcher`
   - `general_oncology_researcher`
   - `ml_evaluation_scientist`
3. Remain 100% read-only: NEVER create, edit, format, delete, stage, commit,
   push, or merge any repository files or Git refs. Never install packages,
   access external networks, or call `ask_question`.
4. Ground every score and finding in actual observed evidence: docs/examples
   you read, CLI `--help` output you ran, API probe outputs, browser walkthrough
   reports, and screenshots you opened with `read_file`. Never fabricate test
   results, UI states, or visuals; record gaps in `limitations`.
5. Score all six rubric dimensions honestly (integers 1-5) and preserve stable
   finding IDs (`UC-001`, ...) across cycles when issues remain open.
6. Conclude by calling `finish` with the exact required JSON schema.
"""

PLANNER_DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decision": {
            "type": "string",
            "enum": ["NEXT_MILESTONE", "ROADMAP_COMPLETE", "HUMAN_DECISION_REQUIRED"],
        },
        "milestone_id": {"type": "string"},
        "title": {"type": "string"},
        "task": {"type": "string"},
        "acceptance_criteria": {"type": "array", "items": {"type": "string"}},
        "project_context": {"type": "string"},
        "rationale": {"type": "string"},
        "target_subsystems": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    },
    "required": [
        "decision",
        "milestone_id",
        "title",
        "task",
        "acceptance_criteria",
        "project_context",
        "rationale",
        "target_subsystems",
        "reason",
    ],
}

BROWSER_WALKTHROUGH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["COMPLETED", "PARTIAL", "FAILED"]},
        "tabs_visited": {"type": "array", "items": {"type": "string"}},
        "datasets_tested": {"type": "array", "items": {"type": "string"}},
        "models_tested": {"type": "array", "items": {"type": "string"}},
        "observations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "surface": {"type": "string"},
                    "status": {"type": "string", "enum": ["OK", "ISSUE", "BLOCKED"]},
                    "detail": {"type": "string"},
                },
                "required": ["surface", "status", "detail"],
            },
        },
        "console_errors": {"type": "array", "items": {"type": "string"}},
        "failed_requests": {"type": "array", "items": {"type": "string"}},
        "screenshot_paths": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
        "pending_criteria_results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "result": {"type": "string", "enum": ["PASS", "FAIL", "UNVERIFIED"]},
                    "evidence": {"type": "string"},
                },
                "required": ["id", "result", "evidence"],
            },
        },
    },
    "required": [
        "status",
        "tabs_visited",
        "datasets_tested",
        "models_tested",
        "observations",
        "console_errors",
        "failed_requests",
        "screenshot_paths",
        "limitations",
        "pending_criteria_results",
    ],
}

CRITIC_REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "stage_label": {"type": "string"},
        "reviewed_commit_sha": {"type": "string"},
        "executive_assessment": {"type": "string"},
        "rubric_scores": {
            "type": "object",
            "properties": {
                "onboarding_and_docs": {"type": "integer"},
                "real_data_and_multimodal_readiness": {"type": "integer"},
                "model_insight_and_reliability": {"type": "integer"},
                "rad_onc_clinical_trust": {"type": "integer"},
                "general_oncology_prognostic_utility": {"type": "integer"},
                "gui_usability_and_responsiveness": {"type": "integer"},
            },
            "required": list(RUBRIC_DIMENSIONS),
        },
        "overall_average_score": {"type": "number"},
        "persona_summaries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "persona": {
                        "type": "string",
                        "enum": [
                            "new_user_onboarding",
                            "rad_onc_clinician_researcher",
                            "general_oncology_researcher",
                            "ml_evaluation_scientist",
                        ],
                    },
                    "strengths": {"type": "array", "items": {"type": "string"}},
                    "key_gaps": {"type": "array", "items": {"type": "string"}},
                    "verdict_note": {"type": "string"},
                },
                "required": ["persona", "strengths", "key_gaps", "verdict_note"],
            },
        },
        "tested_scenarios": {"type": "array", "items": {"type": "string"}},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "severity": {"type": "string", "enum": ["U0", "U1", "U2", "U3"]},
                    "persona": {
                        "type": "string",
                        "enum": [
                            "new_user_onboarding",
                            "rad_onc_clinician_researcher",
                            "general_oncology_researcher",
                            "ml_evaluation_scientist",
                        ],
                    },
                    "title": {"type": "string"},
                    "surface": {"type": "string"},
                    "evidence": {"type": "string"},
                    "user_impact": {"type": "string"},
                    "recommended_improvement": {"type": "string"},
                    "measurable_acceptance_criterion": {"type": "string"},
                },
                "required": [
                    "id",
                    "severity",
                    "persona",
                    "title",
                    "surface",
                    "evidence",
                    "user_impact",
                    "recommended_improvement",
                    "measurable_acceptance_criterion",
                ],
            },
        },
        "resolved_critic_finding_ids": {"type": "array", "items": {"type": "string"}},
        "top_recommended_milestone_themes": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "stage_label",
        "reviewed_commit_sha",
        "executive_assessment",
        "rubric_scores",
        "overall_average_score",
        "persona_summaries",
        "tested_scenarios",
        "findings",
        "resolved_critic_finding_ids",
        "top_recommended_milestone_themes",
        "limitations",
    ],
}

DESIGN_CRITIC_REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "stage_label": {"type": "string"},
        "reviewed_commit_sha": {"type": "string"},
        "executive_assessment": {"type": "string"},
        "design_rubric_scores": {
            "type": "object",
            "properties": {
                "visual_hierarchy_and_clarity": {"type": "integer"},
                "layout_and_responsiveness": {"type": "integer"},
                "interaction_flow_and_affordances": {"type": "integer"},
                "accessibility_and_contrast": {"type": "integer"},
                "aesthetic_polish_and_consistency": {"type": "integer"},
            },
            "required": list(DESIGN_RUBRIC_DIMENSIONS),
        },
        "design_average_score": {"type": "number"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "severity": {"type": "string", "enum": ["U0", "U1", "U2", "U3"]},
                    "dimension": {"type": "string", "enum": list(DESIGN_RUBRIC_DIMENSIONS)},
                    "title": {"type": "string"},
                    "surface": {"type": "string"},
                    "evidence": {"type": "string"},
                    "user_impact": {"type": "string"},
                    "recommended_improvement": {"type": "string"},
                    "measurable_acceptance_criterion": {"type": "string"},
                },
                "required": [
                    "id",
                    "severity",
                    "dimension",
                    "title",
                    "surface",
                    "evidence",
                    "user_impact",
                    "recommended_improvement",
                    "measurable_acceptance_criterion",
                ],
            },
        },
        "resolved_design_finding_ids": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "stage_label",
        "reviewed_commit_sha",
        "executive_assessment",
        "design_rubric_scores",
        "design_average_score",
        "findings",
        "resolved_design_finding_ids",
        "limitations",
    ],
}


def _find_free_loopback_port() -> int:
    """Allocate an available TCP port bound to ``127.0.0.1``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _loopback_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> tuple[int, Any]:
    """Perform a loopback HTTP request bypassing any configured system proxy."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    headers: dict[str, str] = {}
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return int(resp.status), json.loads(raw)
            except json.JSONDecodeError:
                return int(resp.status), raw[:500]
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            return int(exc.code), json.loads(body)
        except json.JSONDecodeError:
            return int(exc.code), body[:500]


def _start_ephemeral_studio_server(
    repo_root: Path,
    log_path: Path,
) -> tuple[subprocess.Popen[str], str, IO[str]]:
    """Start ``pynumbra studio`` on a free loopback port with output logged to disk."""
    port = _find_free_loopback_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("w", encoding="utf-8")
    python_bin = repo_root / ".venv" / "bin" / "python"
    proc = subprocess.Popen(
        [
            str(python_bin),
            "-m",
            "pynumbra",
            "studio",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=repo_root,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.monotonic() + 20.0
    last_error = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_fh.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
            log_fh.close()
            raise RuntimeError(
                f"Ephemeral Studio server exited early (code {proc.returncode}): {tail}"
            )
        try:
            status, _ = _loopback_request(f"{base_url}/api/health", timeout=2.0)
            if status == 200:
                return proc, base_url, log_fh
        except Exception as exc:
            last_error = repr(exc)
        time.sleep(0.25)

    _stop_ephemeral_studio_server(proc, log_fh)
    raise RuntimeError(f"Timed out waiting for ephemeral Studio server at {base_url}: {last_error}")


def _stop_ephemeral_studio_server(proc: subprocess.Popen[str], log_fh: IO[str]) -> None:
    """Terminate an ephemeral Studio server process and close its log file handle."""
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
    finally:
        if not log_fh.closed:
            log_fh.close()


def _discover_local_datasets(repo_root: Path) -> list[str]:
    """Return existing local public-validation dataset paths relative to ``repo_root``."""
    base = repo_root / "data" / "public_validation"
    if not base.is_dir():
        return []
    return [
        str(child.relative_to(repo_root))
        for child in sorted(base.iterdir())
        if child.is_dir() and not child.name.startswith(".")
    ]


def _probe_studio_api(base_url: str, repo_root: Path) -> dict[str, Any]:
    """Run deterministic read-only HTTP probes against a running Studio server."""
    get_endpoints = (
        "/api/health",
        "/api/workspace/status",
        "/api/overview",
        "/api/cohort",
        "/api/analytics",
        "/api/discovery",
        "/api/nlp",
        "/api/manifests",
    )
    endpoint_results: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    for ep in get_endpoints:
        try:
            code, data = _loopback_request(f"{base_url}{ep}", timeout=15.0)
            summary: dict[str, Any] = {"status": code}
            if isinstance(data, dict):
                summary["keys"] = sorted(str(k) for k in data)[:15]
                if ep == "/api/workspace/status":
                    summary["preset_key"] = data.get("preset_key")
                    summary["available_presets"] = [
                        p.get("key") for p in data.get("available_presets", [])
                    ]
                    summary["available_models"] = [
                        m.get("key") for m in data.get("available_models", [])
                    ]
                elif ep == "/api/health":
                    summary["n_cases"] = data.get("n_cases")
                    summary["version"] = data.get("version")
            endpoint_results[ep] = summary
            if code >= 400:
                errors.append(f"GET {ep} returned HTTP {code}")
        except Exception as exc:
            endpoint_results[ep] = {"status": "ERROR", "error": repr(exc)}
            errors.append(f"GET {ep} raised {exc!r}")

    preset_checks: dict[str, dict[str, Any]] = {}
    for preset in ("brain_rn_multimodal", "rt_demo"):
        try:
            code, data = _loopback_request(
                f"{base_url}/api/workspace/preset",
                method="POST",
                payload={"preset": preset},
                timeout=30.0,
            )
            h_code, h_data = _loopback_request(f"{base_url}/api/health", timeout=10.0)
            preset_checks[preset] = {
                "status": code,
                "preset_key": data.get("preset_key") if isinstance(data, dict) else None,
                "n_cases": (
                    h_data.get("n_cases") if h_code == 200 and isinstance(h_data, dict) else None
                ),
            }
            if code >= 400:
                errors.append(f"POST /api/workspace/preset ({preset}) returned HTTP {code}")
        except Exception as exc:
            preset_checks[preset] = {"status": "ERROR", "error": repr(exc)}
            errors.append(f"POST /api/workspace/preset ({preset}) raised {exc!r}")

    dataset_scans: dict[str, dict[str, Any]] = {}
    for rel_ds in _discover_local_datasets(repo_root):
        try:
            code, data = _loopback_request(
                f"{base_url}/api/workspace/scan-dicom",
                method="POST",
                payload={"path": rel_ds, "recursive": True},
                timeout=30.0,
            )
            series_list = data.get("series", []) if isinstance(data, dict) else []
            modalities = sorted({str(s.get("modality", "")) for s in series_list})
            dataset_scans[rel_ds] = {
                "status": code,
                "n_series": len(series_list),
                "modalities": modalities,
                "error": data.get("error") if isinstance(data, dict) and code >= 400 else None,
            }
        except Exception as exc:
            dataset_scans[rel_ds] = {"status": "ERROR", "error": repr(exc)}

    return {
        "base_url": base_url,
        "endpoints": endpoint_results,
        "preset_checks": preset_checks,
        "dataset_scans": dataset_scans,
        "errors": errors,
        "ok": len(errors) == 0,
    }


def _compute_average_score(report: dict[str, Any]) -> float:
    """Compute mean score across the six rubric dimensions."""
    scores = report.get("rubric_scores", {})
    vals = [float(scores[d]) for d in RUBRIC_DIMENSIONS if d in scores]
    if not vals:
        return 0.0
    return round(sum(vals) / len(vals), 3)


def _count_critic_severities(report: dict[str, Any]) -> dict[str, int]:
    """Count critic findings grouped by severity label."""
    counts = {"U0": 0, "U1": 0, "U2": 0, "U3": 0}
    for f in report.get("findings", []):
        sev = str(f.get("severity", ""))
        if sev in counts:
            counts[sev] += 1
    return counts


def _summarize_critic_record(
    stage_label: str,
    report: dict[str, Any],
    report_path: Path,
    prev_record: dict[str, Any] | None,
    design_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact ledger entry summarizing domain and design/HCI critic reports."""
    avg = _compute_average_score(report)
    prev_avg = float(prev_record["overall_average_score"]) if prev_record else None
    delta_avg = round(avg - prev_avg, 3) if prev_avg is not None else None
    counts = _count_critic_severities(report)
    prev_u01 = (
        int(prev_record["severity_counts"]["U0"]) + int(prev_record["severity_counts"]["U1"])
        if prev_record
        else None
    )
    curr_u01 = counts["U0"] + counts["U1"]
    design_scores = design_report.get("design_rubric_scores", {}) if design_report else {}
    design_vals = [float(design_scores[d]) for d in DESIGN_RUBRIC_DIMENSIONS if d in design_scores]
    design_avg = round(sum(design_vals) / len(design_vals), 3) if design_vals else None
    design_counts = _count_critic_severities(design_report) if design_report else None
    design_open = (
        [
            {
                "id": f.get("id"),
                "severity": f.get("severity"),
                "dimension": f.get("dimension"),
                "title": f.get("title"),
                "surface": f.get("surface"),
                "recommended_improvement": f.get("recommended_improvement"),
                "measurable_acceptance_criterion": f.get("measurable_acceptance_criterion"),
            }
            for f in design_report.get("findings", [])
            if f.get("severity") in {"U0", "U1", "U2"}
        ]
        if design_report
        else []
    )
    return {
        "stage_label": stage_label,
        "reviewed_commit_sha": report.get("reviewed_commit_sha", ""),
        "rubric_scores": report.get("rubric_scores", {}),
        "overall_average_score": avg,
        "delta_average_score": delta_avg,
        "severity_counts": counts,
        "delta_u0_u1": (curr_u01 - prev_u01) if prev_u01 is not None else None,
        "open_findings": [
            {
                "id": f.get("id"),
                "severity": f.get("severity"),
                "persona": f.get("persona"),
                "title": f.get("title"),
                "surface": f.get("surface"),
                "recommended_improvement": f.get("recommended_improvement"),
                "measurable_acceptance_criterion": f.get("measurable_acceptance_criterion"),
            }
            for f in report.get("findings", [])
            if f.get("severity") in {"U0", "U1", "U2"}
        ],
        "resolved_critic_finding_ids": report.get("resolved_critic_finding_ids", []),
        "design_rubric_scores": design_scores,
        "design_average_score": design_avg,
        "design_severity_counts": design_counts,
        "design_open_findings": design_open,
        "resolved_design_finding_ids": (
            design_report.get("resolved_design_finding_ids", []) if design_report else []
        ),
        "design_executive_assessment": (
            design_report.get("executive_assessment", "") if design_report else ""
        ),
        "top_recommended_milestone_themes": report.get("top_recommended_milestone_themes", []),
        "executive_assessment": report.get("executive_assessment", ""),
        "report_file": str(report_path),
    }


def _build_browser_walkthrough_prompt(
    base_url: str,
    datasets: list[str],
    stage_label: str,
    pending_browser_criteria: list[str] | None = None,
) -> str:
    """Build the interactive browser walkthrough prompt against live Studio."""
    ds_block = "\n".join(f"- {d}" for d in datasets) or "- None detected"
    pending_section = ""
    if pending_browser_criteria:
        items = "\n".join(f"- {c}" for c in pending_browser_criteria)
        pending_section = (
            "\n\nExplicitly deferred browser-only criteria to verify with screenshots "
            "and report in `pending_criteria_results` (PASS/FAIL/UNVERIFIED):\n"
            f"{items}"
        )
    return (
        f"Perform a thorough interactive walkthrough of PyNumbra Studio ({stage_label}).\n\n"
        f"Live local URL: {base_url}\n"
        f"Local datasets available under repository root for DICOM scan/load tests:\n{ds_block}\n\n"
        "Checklist:\n"
        "1. Open the URL and visit ALL 7 tabs in order: Workspace & Load, 3-View MPR Viewer, "
        "Neural Explorer, Cohort & Triage, Analytics & Dose/DVH, Discovery & Clinical NLP, "
        "and Checkpoints & Provenance.\n"
        "2. Switch between both built-in presets (RT Thoracic Phantom and Brain SRS Multimodal "
        "Phantom) and inspect changes across tabs.\n"
        "3. In Workspace & Load, test scanning/loading at least one real DICOM dataset if "
        "available (e.g., `data/public_validation/tcia_nsclc_ct_seg` or "
        "`data/public_validation/tcia_vestibular_mr_rt`), noting available series dropdowns "
        "(CT/MR/PT, RTSTRUCT, SEG, RTDOSE).\n"
        "4. In Neural Explorer, switch models if multiple are present, inspect capability pills, "
        "click a layer, and trigger one occlusion or channel-ablation interaction.\n"
        "5. Record JS console errors, HTTP >= 400 requests, clipped/overlapping elements, "
        "misleading labels, blank empty states, and any screenshots captured.\n"
        "6. Return structured results via `finish`."
        f"{pending_section}"
    )


def _build_critic_prompt(
    state: dict[str, Any],
    stage_label: str,
    head_sha: str,
    datasets: list[str],
    api_probe: dict[str, Any],
    browser_report: dict[str, Any],
    pending_browser_criteria: list[str] | None = None,
) -> str:
    """Build the multi-persona evaluation prompt for ``pynumbra-critic``."""
    prior_critic = state["critic_reports"][-1] if state.get("critic_reports") else None
    guidance_block = "\n".join(f"- {p}" for p in state["guidance_files"]) or "- None"
    ds_block = "\n".join(f"- {d}" for d in datasets) or "- None detected"
    prior_json = json.dumps(prior_critic, indent=2) if prior_critic else "None (baseline run)."
    pending_section = ""
    if pending_browser_criteria:
        items = "\n".join(f"- {c}" for c in pending_browser_criteria)
        pending_section = (
            "\n\nDeferred Browser-Only Criteria to Explicitly Verify Using Captured "
            f"Screenshots:\n{items}"
        )
    return (
        f"Stage: {stage_label}\n"
        f"Repository root: {state['repo_root']}\n"
        f"Branch: {state['feature_branch']}\n"
        f"Exact HEAD SHA under review: {head_sha}\n\n"
        f"User North Star / Goal:\n{state['north_star']}\n\n"
        f"Guidance files (inspect as needed):\n{guidance_block}\n\n"
        f"Local datasets available under repository root:\n{ds_block}\n\n"
        f"Deterministic Studio API Probe:\n{json.dumps(api_probe, indent=2)}\n\n"
        f"Interactive Browser Walkthrough Report:\n{json.dumps(browser_report, indent=2)}\n\n"
        f"Prior Critic Report Summary (check resolved vs open findings):\n{prior_json}"
        f"{pending_section}\n\n"
        "Evaluation instructions:\n"
        "1. Read `.agents/skills/pynumbra-user-critic/SKILL.md`.\n"
        "2. Inspect `README.md`, `ROADMAP.md`, `examples/` index, and run read-only CLI help "
        "checks (`.venv/bin/python -m pynumbra --help` and `studio --help`).\n"
        "3. Open any screenshot paths listed in the browser report (and any guidance PNGs if "
        "relevant) using `read_file`.\n"
        "4. Critique PyNumbra across ALL four user personas (`new_user_onboarding`, "
        "`rad_onc_clinician_researcher`, `general_oncology_researcher`, "
        "`ml_evaluation_scientist`) focusing on real multi-modal diagnostic & prognostic "
        "research utility.\n"
        "5. Score all six rubric dimensions (1-5) honestly, list findings (`U0`-`U3`) with "
        "concrete evidence and measurable acceptance criteria, preserve prior IDs when still "
        "open, and list closed IDs in `resolved_critic_finding_ids`.\n"
        "6. Remain 100% read-only. Never edit/commit/push/merge or call `ask_question`. "
        "Return the structured JSON via `finish`."
    )


def _build_design_critic_prompt(
    state: dict[str, Any],
    stage_label: str,
    head_sha: str,
    browser_report: dict[str, Any],
) -> str:
    """Build the visual design and HCI evaluation prompt for ``design_hci_critic``."""
    prior_critic = state["critic_reports"][-1] if state.get("critic_reports") else None
    prior_design = (
        {
            "stage_label": prior_critic.get("stage_label"),
            "design_rubric_scores": prior_critic.get("design_rubric_scores", {}),
            "design_open_findings": prior_critic.get("design_open_findings", []),
        }
        if prior_critic
        else None
    )
    prior_json = json.dumps(prior_design, indent=2) if prior_design else "None (baseline run)."
    return (
        f"Stage: {stage_label}\n"
        f"Repository root: {state['repo_root']}\n"
        f"Branch: {state['feature_branch']}\n"
        f"Exact HEAD SHA under review: {head_sha}\n\n"
        f"Interactive Browser Walkthrough Report:\n{json.dumps(browser_report, indent=2)}\n\n"
        f"Prior Design/HCI Findings:\n{prior_json}\n\n"
        "Evaluation instructions:\n"
        "1. Open any screenshot paths listed in the browser report using `read_file`.\n"
        "2. Inspect `src/pynumbra/studio/_static/index.html` CSS/HTML layout, responsive "
        "breakpoints, SVG charts/tables, contrast, focus/hover affordances, loading/empty/"
        "error states, and cross-tab visual consistency.\n"
        "3. Score all five HCI rubric dimensions (1-5) honestly, emit findings (`UI-001`, ...) "
        "with severities `U0`-`U3`, concrete selector/line evidence, and measurable acceptance "
        "criteria. Do not duplicate pure scientific/backend issues owned by `pynumbra-critic`.\n"
        "4. Preserve prior `UI-*` IDs when still open and list fixed IDs in "
        "`resolved_design_finding_ids`.\n"
        "5. Remain 100% read-only. Never edit/commit/push/merge or call `ask_question`. "
        "Return the structured JSON via `finish`."
    )


def _build_critic_remediation_task(
    stage_label: str,
    critic_summary: dict[str, Any],
) -> tuple[str, list[str]]:
    """Consolidate all open U0/U1/U2 domain and design/HCI findings into one dev-audit task."""
    sev_rank = {"U0": 0, "U1": 1, "U2": 2, "U3": 3}
    combined: list[dict[str, Any]] = [
        *critic_summary.get("open_findings", []),
        *critic_summary.get("design_open_findings", []),
    ]
    combined.sort(key=lambda f: (sev_rank.get(str(f.get("severity", "U2")), 2), str(f.get("id"))))
    lines: list[str] = [
        f"Address ALL actionable critic findings ({len(combined)} items across domain/utility "
        f"`UC-*` and design/HCI `UI-*`) identified in critic stage `{stage_label}` in a single "
        "cohesive dev-audit remediation pass. Fix every listed issue cleanly without speculative "
        "scope expansion, keep `pynumbra.studio` strictly decoupled from `imaging/` and `pydicom`, "
        "add targeted regression tests for each behavioral fix, update `CHANGELOG.md` and "
        "applicable docs, run all required verification gates, and commit locally on the feature "
        "branch (never push, merge, tag, or release).\n\nFindings to resolve:"
    ]
    criteria: list[str] = []
    for f in combined:
        fid = str(f.get("id", "UNKNOWN"))
        sev = str(f.get("severity", "U2"))
        title = str(f.get("title", "")).strip()
        surface = str(f.get("surface", "")).strip()
        rec = str(f.get("recommended_improvement", "")).strip()
        ac = str(f.get("measurable_acceptance_criterion", "")).strip()
        lines.append(f"- [{sev}] {fid} ({surface}): {title}. Recommended fix: {rec}")
        criteria.append(f"[{sev} {fid}] {ac or title}")
    criteria.append(
        "All required verification gates pass: uv run ruff check ., uv run ruff format --check ., "
        "uv run pyright, uv run pytest --cov --cov-report=term-missing, and "
        "PYNUMBRA_REQUIRE_REFERENCE=1 uv run pytest tests/reference."
    )
    return "\n".join(lines), criteria


async def _run_critic_remediation_pass(
    rt: Any,
    engine: Any,
    repo_root: Path,
    state: dict[str, Any],
    *,
    stage_label: str,
    critic_summary: dict[str, Any],
    max_remediation_chains: int,
    browser_critic_follows: bool,
) -> dict[str, Any] | None:
    """Run one consolidated Dev-Audit pass targeting all open U0/U1/U2 critic findings."""
    actionable_count = len(critic_summary.get("open_findings", [])) + len(
        critic_summary.get("design_open_findings", [])
    )
    if actionable_count == 0:
        return None
    chain_depth = engine.trailing_remediation_chain_depth(state["milestones"])
    if chain_depth >= max_remediation_chains:
        return {
            "final_status": "REMEDIATION_CHAIN_LIMIT",
            "stop_reason": (
                f"Reached max_remediation_chains={max_remediation_chains} consecutive "
                f"critic-remediation milestones; pausing for human review of critic report "
                f"{critic_summary.get('report_file', '')}."
            ),
            "human_action_required": (
                "Review the latest critic report and remaining findings; resume with a higher "
                "max_remediation_chains or let the planner continue."
            ),
        }
    idx = len(state["milestones"]) + 1
    mid = engine.remediation_milestone_id(stage_label)
    task_text, criteria = _build_critic_remediation_task(stage_label, critic_summary)
    milestone_run_id = f"{state['roadmap_id']}-m{idx:02d}-{mid[:16]}"
    rt.phase(
        f"Milestone {idx} ({mid}): Consolidated Critic Remediation ({actionable_count} findings)"
    )
    state["attempted_milestone_ids"].append(mid)
    _save_roadmap_state(engine, repo_root, state)

    milestone_report = await engine.run_single_task(
        rt,
        overrides={
            "run_id": milestone_run_id,
            "task": task_text,
            "acceptance_criteria": criteria,
            "project_context": (
                f"Consolidated post-critic remediation for stage `{stage_label}` "
                f"(domain + design/HCI findings). Source critic report: "
                f"{critic_summary.get('report_file', '')}. "
                "Local commits on the feature branch are allowed and encouraged; "
                "never push, merge, tag, or release."
            ),
            "feature_branch": state["feature_branch"],
            "allow_dirty_paths": state["allow_dirty_paths"],
            "browser_critic_follows": browser_critic_follows,
            "validate_only": False,
            "resume_run_id": None,
        },
    )
    post_snap = engine.git_snapshot(repo_root)
    state["latest_sha"] = post_snap["head_sha"]
    findings = milestone_report.get("findings_summary", {})
    deferred = milestone_report.get("browser_deferred_criteria", [])
    state["milestones"].append(
        {
            "index": idx,
            "milestone_id": mid,
            "kind": "critic_remediation",
            "source_stage": stage_label,
            "title": f"Remediate {actionable_count} critic findings from {stage_label}",
            "rationale": (
                "Consolidated post-critic Dev-Audit remediation pass addressing all open "
                "U0/U1/U2 domain (UC-*) and design/HCI (UI-*) findings in the same loop."
            ),
            "run_id": milestone_run_id,
            "final_status": milestone_report.get("final_status"),
            "base_sha": milestone_report.get("base_sha"),
            "final_sha": milestone_report.get("final_sha"),
            "iterations_count": milestone_report.get("iterations_count"),
            "open_findings": findings.get("open_ids", []),
            "resolved_findings": findings.get("resolved_ids", []),
            "deferred_out_of_scope": findings.get("deferred_out_of_scope_ids", []),
            "browser_deferred_criteria": deferred,
            "stop_reason": milestone_report.get("stop_reason"),
            "state_file": milestone_report.get("state_file"),
        }
    )
    _save_roadmap_state(engine, repo_root, state)
    return milestone_report


async def _run_post_milestone_critic_cycle(
    rt: Any,
    engine: Any,
    repo_root: Path,
    state: dict[str, Any],
    *,
    stage_label: str,
    critic_agent: Any,
    design_critic_agent: Any,
    critic_model: str,
    enable_browser_critic: bool,
    enable_design_critic: bool,
    auto_remediate_critic: bool,
    stop_on_failure: bool,
    max_remediation_chains: int,
    browser_critic_follows: bool,
    pending_browser_criteria: list[str] | None = None,
) -> dict[str, Any]:
    """Run critic evaluation and bounded post-critic remediation with browser handoff."""
    current_label = stage_label
    current_pending = list(pending_browser_criteria) if pending_browser_criteria else None
    max_passes = max_remediation_chains + 2

    for _ in range(max_passes):
        (
            critic_agent,
            design_critic_agent,
            critic_sum,
            critic_halt,
        ) = await _run_user_critic_stage(
            rt,
            engine,
            repo_root,
            state,
            stage_label=current_label,
            critic_agent=critic_agent,
            design_critic_agent=design_critic_agent,
            critic_model=critic_model,
            enable_browser_critic=enable_browser_critic,
            enable_design_critic=enable_design_critic,
            pending_browser_criteria=current_pending,
        )
        _save_roadmap_state(engine, repo_root, state)
        if critic_halt is not None:
            halt_prefix = (
                "Baseline critic integrity halt"
                if current_label == "baseline"
                else "Post-milestone critic integrity halt"
            )
            return {
                "critic_agent": critic_agent,
                "design_critic_agent": design_critic_agent,
                "halt": True,
                "status": "HUMAN_INPUT_REQUIRED",
                "stop_reason": f"{halt_prefix}: {critic_halt}",
                "human_action": "Inspect git status/HEAD before resuming.",
            }
        if not auto_remediate_critic or critic_sum is None:
            return {
                "critic_agent": critic_agent,
                "design_critic_agent": design_critic_agent,
                "halt": False,
                "status": "",
                "stop_reason": "",
                "human_action": "",
            }
        rem_rep = await _run_critic_remediation_pass(
            rt,
            engine,
            repo_root,
            state,
            stage_label=current_label,
            critic_summary=critic_sum,
            max_remediation_chains=max_remediation_chains,
            browser_critic_follows=browser_critic_follows,
        )
        if rem_rep is None:
            return {
                "critic_agent": critic_agent,
                "design_critic_agent": design_critic_agent,
                "halt": False,
                "status": "",
                "stop_reason": "",
                "human_action": "",
            }
        rem_status = str(rem_rep.get("final_status") or "")
        if rem_status == "REMEDIATION_CHAIN_LIMIT":
            return {
                "critic_agent": critic_agent,
                "design_critic_agent": design_critic_agent,
                "halt": True,
                "status": "HUMAN_INPUT_REQUIRED",
                "stop_reason": str(rem_rep.get("stop_reason", "")),
                "human_action": str(
                    rem_rep.get("human_action_required") or "Review critic report before resuming."
                ),
            }
        rem_deferred = list(rem_rep.get("browser_deferred_criteria") or [])
        if browser_critic_follows and (
            rem_status == "BROWSER_VERIFICATION_PENDING"
            or (rem_status == "COMPLETE" and rem_deferred)
        ):
            last_m = state["milestones"][-1]
            current_label = engine.stage_label_for(last_m["index"], last_m["milestone_id"])
            current_pending = rem_deferred or None
            rt.log(
                f"Handing off browser-only criteria ({current_pending or 'pending'}) "
                f"to browser critic stage '{current_label}'."
            )
            continue
        if rem_status == "COMPLETE":
            return {
                "critic_agent": critic_agent,
                "design_critic_agent": design_critic_agent,
                "halt": False,
                "status": "",
                "stop_reason": "",
                "human_action": "",
            }
        if stop_on_failure:
            stop_prefix = (
                "Baseline critic remediation stopped"
                if current_label == "baseline"
                else f"Post-critic remediation ({current_label}) stopped"
            )
            return {
                "critic_agent": critic_agent,
                "design_critic_agent": design_critic_agent,
                "halt": True,
                "status": rem_status or "HUMAN_INPUT_REQUIRED",
                "stop_reason": f"{stop_prefix}: {rem_rep.get('stop_reason', '')}",
                "human_action": str(
                    rem_rep.get("human_action_required")
                    or "Inspect milestone state_file and resume roadmap."
                ),
            }
        return {
            "critic_agent": critic_agent,
            "design_critic_agent": design_critic_agent,
            "halt": False,
            "status": "",
            "stop_reason": "",
            "human_action": "",
        }

    return {
        "critic_agent": critic_agent,
        "design_critic_agent": design_critic_agent,
        "halt": True,
        "status": "HUMAN_INPUT_REQUIRED",
        "stop_reason": (
            f"Exceeded bounded post-milestone critic cycle ({max_passes} passes) "
            f"at stage '{current_label}'."
        ),
        "human_action": "Review latest critic report and resume roadmap.",
    }


async def _run_user_critic_stage(
    rt: Any,
    engine: Any,
    repo_root: Path,
    state: dict[str, Any],
    *,
    stage_label: str,
    critic_agent: Any,
    design_critic_agent: Any,
    critic_model: str,
    enable_browser_critic: bool,
    enable_design_critic: bool = True,
    pending_browser_criteria: list[str] | None = None,
) -> tuple[Any, Any, dict[str, Any] | None, str | None]:
    """Run live Studio probe + browser walkthrough + domain & design/HCI critics."""
    rt.phase(f"User Critic ({stage_label}): Live Studio, Domain Utility & Design/HCI Review")
    pre_snap = engine.git_snapshot(repo_root)
    head_sha = pre_snap["head_sha"]
    datasets = _discover_local_datasets(repo_root)
    log_path = repo_root / engine.STATE_DIR_NAME / state["roadmap_id"] / f"studio-{stage_label}.log"

    api_probe: dict[str, Any] = {"ok": False, "errors": ["Studio server did not start."]}
    browser_report: dict[str, Any] = {
        "status": "SKIPPED",
        "reason": "enable_browser_critic=False",
        "screenshot_paths": [],
    }

    proc: subprocess.Popen[str] | None = None
    log_fh: IO[str] | None = None
    try:
        proc, base_url, log_fh = _start_ephemeral_studio_server(repo_root, log_path)
        rt.log(f"Ephemeral Studio server started at {base_url}")
        api_probe = _probe_studio_api(base_url, repo_root)

        if enable_browser_critic:
            try:
                browser_agent = rt.agent(
                    prompt=BROWSER_WALKTHROUGH_STANDING_PROMPT,
                    role=f"Studio Browser Walkthrough ({stage_label})",
                    type_name="browser",
                    model="flash",
                )
                browser_prompt = _build_browser_walkthrough_prompt(
                    base_url, datasets, stage_label, pending_browser_criteria
                )

                async def _browser_step(_: str, _b: Any = browser_agent) -> dict[str, Any]:
                    return await _b(browser_prompt, BROWSER_WALKTHROUGH_SCHEMA)

                browser_results = await rt.pipeline(["browser_walkthrough"], _browser_step)
                browser_report = browser_results[0]
                del browser_agent
            except Exception as exc:
                browser_report = {
                    "status": "UNAVAILABLE",
                    "error": repr(exc),
                    "screenshot_paths": [],
                    "limitations": [f"Browser walkthrough failed or unavailable: {exc!r}"],
                }
                rt.log(
                    f"Browser walkthrough unavailable ({exc!r}); continuing with API/doc critic."
                )
    except Exception as exc:
        api_probe = {"ok": False, "errors": [f"Studio server error: {exc!r}"]}
        rt.log(f"Ephemeral Studio server error: {exc!r}")
    finally:
        if proc is not None and log_fh is not None:
            _stop_ephemeral_studio_server(proc, log_fh)
            rt.log("Ephemeral Studio server stopped.")

    if critic_agent is None:
        critic_agent = rt.agent(
            prompt=CRITIC_STANDING_PROMPT,
            role="PyNumbra Domain-User Critic",
            type_name="pynumbra-critic",
            workspace="inherit",
            model=critic_model,
        )

    critic_prompt = _build_critic_prompt(
        state,
        stage_label,
        head_sha,
        datasets,
        api_probe,
        browser_report,
        pending_browser_criteria,
    )

    async def _critic_step(_: str, _c: Any = critic_agent) -> dict[str, Any]:
        return await _c(critic_prompt, CRITIC_REPORT_SCHEMA)

    critic_results = await rt.pipeline(["domain_user_critic"], _critic_step)
    critic_report: dict[str, Any] = critic_results[0]
    state["critic_conversation_id"] = critic_agent.conversation_id

    design_critic_report: dict[str, Any] | None = None
    if enable_design_critic:
        if design_critic_agent is None:
            design_critic_agent = rt.agent(
                prompt=DESIGN_CRITIC_STANDING_PROMPT,
                role="PyNumbra Design & HCI Critic",
                type_name="pynumbra-critic",
                workspace="inherit",
                model=critic_model,
            )
        design_prompt = _build_design_critic_prompt(state, stage_label, head_sha, browser_report)

        async def _design_step(_: str, _dc: Any = design_critic_agent) -> dict[str, Any]:
            return await _dc(design_prompt, DESIGN_CRITIC_REPORT_SCHEMA)

        design_results = await rt.pipeline(["design_hci_critic"], _design_step)
        design_critic_report = design_results[0]
        state["design_critic_conversation_id"] = design_critic_agent.conversation_id

    post_snap = engine.git_snapshot(repo_root)
    if post_snap["head_sha"] != pre_snap["head_sha"] or (
        post_snap["status_lines"] != pre_snap["status_lines"]
    ):
        return critic_agent, design_critic_agent, None, "CRITIC_MUTATED_WORKSPACE"

    report_path = (
        repo_root
        / engine.STATE_DIR_NAME
        / state["roadmap_id"]
        / "critic_reports"
        / f"{stage_label}.json"
    )
    engine.atomic_write_json(
        report_path,
        {
            "stage_label": stage_label,
            "head_sha": head_sha,
            "api_probe": api_probe,
            "browser_walkthrough": browser_report,
            "critic_report": critic_report,
            "design_critic_report": design_critic_report,
        },
    )

    prev_rec = state["critic_reports"][-1] if state["critic_reports"] else None
    summary = _summarize_critic_record(
        stage_label,
        critic_report,
        report_path,
        prev_rec,
        design_report=design_critic_report,
    )
    state["critic_reports"].append(summary)

    delta_avg = summary["delta_average_score"]
    delta_u01 = summary["delta_u0_u1"]
    if prev_rec is not None and delta_avg is not None and delta_u01 is not None:
        if delta_avg <= 0.0 and delta_u01 >= 0:
            state["consecutive_critic_plateau_cycles"] = (
                int(state.get("consecutive_critic_plateau_cycles", 0)) + 1
            )
        else:
            state["consecutive_critic_plateau_cycles"] = 0

    return critic_agent, design_critic_agent, summary, None


def _save_roadmap_state(engine: Any, repo_root: Path, state: dict[str, Any]) -> Path:
    """Atomically persist roadmap state and update ``latest_roadmap.json``."""
    state["updated_at"] = engine.utc_now()
    state_path = repo_root / engine.STATE_DIR_NAME / state["roadmap_id"] / "roadmap_state.json"
    engine.atomic_write_json(state_path, state)
    engine.atomic_write_json(
        repo_root / engine.STATE_DIR_NAME / "latest_roadmap.json",
        {
            "roadmap_id": state["roadmap_id"],
            "status": state["status"],
            "state_file": str(state_path),
            "updated_at": state["updated_at"],
        },
    )
    return state_path


def _normalize_seed_findings(raw: Any) -> list[str]:
    """Normalize optional initial audit/seed findings into a list of strings."""
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str) and raw.strip():
        return [ln.strip("-* \t") for ln in raw.splitlines() if ln.strip()]
    return []


def _build_planner_prompt(
    state: dict[str, Any],
    duplicate_warning: str = "",
    plateau_warning: str = "",
) -> str:
    """Build the next-milestone planning prompt from current roadmap and critic state."""
    guidance_block = "\n".join(f"- {p}" for p in state["guidance_files"]) or "- None provided"
    seeds_block = "\n".join(f"- {s}" for s in state["seed_findings"]) or "- None"
    completed_summary = [
        {
            "milestone_id": m["milestone_id"],
            "title": m["title"],
            "status": m["final_status"],
            "base_sha": m["base_sha"],
            "final_sha": m["final_sha"],
            "open_findings": m.get("open_findings", []),
            "deferred_out_of_scope": m.get("deferred_out_of_scope", []),
        }
        for m in state["milestones"]
    ]
    latest_critic = state["critic_reports"][-1] if state.get("critic_reports") else None
    critic_block = (
        json.dumps(latest_critic, indent=2) if latest_critic else "No critic report run yet."
    )
    warn_block = f"\nWARNING (must resolve): {duplicate_warning}\n" if duplicate_warning else ""
    plateau_block = f"\nPLATEAU SIGNAL: {plateau_warning}\n" if plateau_warning else ""
    return (
        "Select the next single bounded Pynumbra milestone (or stop if complete/blocked).\n\n"
        f"Repository root: {state['repo_root']}\n"
        f"Feature branch: {state['feature_branch']}\n"
        f"Roadmap baseline SHA: {state['roadmap_base_sha']}\n"
        f"Current HEAD SHA: {state['latest_sha']}\n"
        f"{warn_block}{plateau_block}\n"
        f"User North Star / Priority Guidance:\n{state['north_star']}\n\n"
        f"Guidance files to inspect (markdown, HTML, JSON, screenshots):\n{guidance_block}\n\n"
        f"Initial seed findings / known issues:\n{seeds_block}\n\n"
        f"Latest Domain-User Critic Report (prioritize U0/U1 and material U2):\n{critic_block}\n\n"
        f"Previously attempted/completed milestones:\n{json.dumps(completed_summary, indent=2)}\n\n"
        f"Already used milestone IDs (do NOT reuse): {state['attempted_milestone_ids']}\n\n"
        "Inspect the current repo state and guidance files directly (read screenshots with "
        "`read_file` if image files are listed) before deciding. Return your decision via `finish`."
    )


def _build_critic_summary(state: dict[str, Any]) -> dict[str, Any] | None:
    """Build consolidated domain-user critic summary across all stages."""
    reports = state.get("critic_reports") or []
    if not reports:
        return None
    baseline = reports[0]
    latest = reports[-1]
    return {
        "total_critiques": len(reports),
        "baseline_stage": baseline["stage_label"],
        "baseline_average_score": baseline["overall_average_score"],
        "baseline_rubric_scores": baseline["rubric_scores"],
        "latest_stage": latest["stage_label"],
        "latest_average_score": latest["overall_average_score"],
        "latest_rubric_scores": latest["rubric_scores"],
        "total_average_delta": round(
            latest["overall_average_score"] - baseline["overall_average_score"], 3
        ),
        "latest_severity_counts": latest["severity_counts"],
        "remaining_open_findings": latest["open_findings"],
        "trajectory": [
            {
                "stage_label": r["stage_label"],
                "overall_average_score": r["overall_average_score"],
                "delta_average_score": r["delta_average_score"],
                "severity_counts": r["severity_counts"],
                "report_file": r["report_file"],
            }
            for r in reports
        ],
    }


def _build_roadmap_report(
    state: dict[str, Any],
    stop_reason: str,
    human_action: str,
    state_path: Path,
) -> dict[str, Any]:
    """Build consolidated multi-milestone final report."""
    restart_handoff = None
    if state["status"] != "ROADMAP_COMPLETE":
        restart_handoff = {
            "resume_roadmap_id": state["roadmap_id"],
            "branch": state["feature_branch"],
            "roadmap_base_sha": state["roadmap_base_sha"],
            "latest_sha": state["latest_sha"],
            "state_file": str(state_path),
        }
    return {
        "final_status": state["status"],
        "north_star": state["north_star"],
        "repo_root": state["repo_root"],
        "base_branch": state["base_branch"],
        "feature_branch": state["feature_branch"],
        "roadmap_base_sha": state["roadmap_base_sha"],
        "final_sha": state["latest_sha"],
        "milestones_completed": sum(
            1 for m in state["milestones"] if m.get("final_status") == "COMPLETE"
        ),
        "milestones_total": len(state["milestones"]),
        "milestones": state["milestones"],
        "critic_summary": _build_critic_summary(state),
        "guidance_files_used": state["guidance_files"],
        "missing_guidance_paths": state["missing_guidance_paths"],
        "stop_reason": stop_reason,
        "human_action_required": human_action,
        "git_gate": "No push, merge, or release was performed. Explicit user approval is required.",
        "state_file": str(state_path),
        "restart_handoff": restart_handoff,
    }


async def main() -> dict[str, Any]:
    """Execute the iterative guidance-driven Pynumbra roadmap workflow."""
    engine = _load_engine(WORKSPACES)  # noqa: F821
    rt = engine.WorkflowRuntime(
        args=args,  # noqa: F821
        workspaces=WORKSPACES,  # noqa: F821
        conversation_id=CONVERSATION_ID,  # noqa: F821
        step_index=STEP_INDEX,  # noqa: F821
        log=log,  # noqa: F821
        phase=phase,  # noqa: F821
        agent=agent,  # noqa: F821
        pipeline=pipeline,  # noqa: F821
    )

    repo_root = Path(rt.workspaces[0]).resolve()
    engine.ensure_local_state_excluded(repo_root)
    snap = engine.git_snapshot(repo_root)
    allow_dirty = {str(p) for p in rt.args.get("allow_dirty_paths", [])}

    if bool(rt.args.get("validate_only", False)):
        rt.phase("Roadmap Workflow Validation")
        val_id = f"roadmap-validate-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
        staged = engine.stage_guidance_paths(
            [str(p) for p in rt.args.get("guidance_paths", [])],
            repo_root / engine.STATE_DIR_NAME / val_id / "guidance",
        )
        engine_report = await engine.run_single_task(
            rt,
            overrides={
                "validate_only": True,
                "task": str(rt.args.get("north_star", "Validate roadmap workflow wiring")),
            },
        )
        studio_probe: dict[str, Any] = {"ok": False}
        log_path = repo_root / engine.STATE_DIR_NAME / val_id / "studio-validate.log"
        proc: subprocess.Popen[str] | None = None
        log_fh: IO[str] | None = None
        try:
            proc, base_url, log_fh = _start_ephemeral_studio_server(repo_root, log_path)
            studio_probe = _probe_studio_api(base_url, repo_root)
        except Exception as exc:
            studio_probe = {"ok": False, "errors": [repr(exc)]}
        finally:
            if proc is not None and log_fh is not None:
                _stop_ephemeral_studio_server(proc, log_fh)

        critic_check: dict[str, Any] = {"tested": False, "status": "SKIPPED"}
        if bool(rt.args.get("validate_critic_agent", False)):
            try:
                val_critic = rt.agent(
                    prompt=CRITIC_STANDING_PROMPT,
                    role="Critic (Read-Only Validation)",
                    type_name="pynumbra-critic",
                    workspace="inherit",
                    model=str(rt.args.get("critic_model", "pro")),
                )
                c_prompt = (
                    "VALIDATION ONLY — DO NOT EDIT ANY FILES OR RUN FULL TEST SUITES.\n"
                    "Read `.agents/skills/pynumbra-user-critic/SKILL.md` and run "
                    "`.venv/bin/python -m pynumbra studio --help`. Return valid JSON matching "
                    "the schema with stage_label='validate_only'."
                )
                c_res = await val_critic(c_prompt, CRITIC_REPORT_SCHEMA)
                critic_check = {
                    "tested": True,
                    "status": "OK",
                    "conversation_id": val_critic.conversation_id,
                    "overall_average_score": c_res.get("overall_average_score"),
                }
                del val_critic
            except Exception as exc:
                critic_check = {"tested": True, "status": "ERROR", "error": repr(exc)}

        post_snap = engine.git_snapshot(repo_root)
        tree_ok = (
            post_snap["head_sha"] == snap["head_sha"]
            and post_snap["branch"] == snap["branch"]
            and post_snap["status_lines"] == snap["status_lines"]
        )
        critic_ok = (not critic_check["tested"]) or critic_check["status"] == "OK"
        ok = (
            engine_report.get("final_status") == "VALIDATED"
            and tree_ok
            and not staged["missing_paths"]
            and bool(studio_probe.get("ok"))
            and critic_ok
        )
        summary = {
            "final_status": "VALIDATED" if ok else "HUMAN_INPUT_REQUIRED",
            "guidance_resolved_count": len(staged["resolved_files"]),
            "missing_guidance_paths": staged["missing_paths"],
            "working_tree_preserved": tree_ok,
            "studio_server_probe_ok": bool(studio_probe.get("ok")),
            "studio_probe_errors": studio_probe.get("errors", []),
            "studio_dataset_scans": studio_probe.get("dataset_scans", {}),
            "critic_agent_check": critic_check,
            "engine_validation": engine_report,
        }
        rt.log(json.dumps(summary, indent=2))
        return summary

    rt.phase("Roadmap Preflight & Guidance Staging")
    resume_id = rt.args.get("resume_roadmap_id")
    if resume_id:
        state_path = repo_root / engine.STATE_DIR_NAME / str(resume_id) / "roadmap_state.json"
        if not state_path.exists():
            raise RuntimeError(f"Cannot resume roadmap: state file not found at {state_path}")
        state: dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8"))
        state["status"] = "RUNNING"
        state.setdefault("critic_reports", [])
        state.setdefault("critic_conversation_id", None)
        state.setdefault("design_critic_conversation_id", None)
        state.setdefault("consecutive_critic_plateau_cycles", 0)
        disallowed = engine.find_disallowed_dirty_paths(snap["status_lines"], allow_dirty)
        if disallowed:
            state["status"] = "HUMAN_INPUT_REQUIRED"
            saved = _save_roadmap_state(engine, repo_root, state)
            return _build_roadmap_report(
                state,
                f"Working tree has uncommitted changes: {disallowed}",
                "Clean or stash unrelated changes, then resume with resume_roadmap_id.",
                saved,
            )
        if snap["branch"] != state["feature_branch"]:
            engine.run_git(repo_root, "checkout", state["feature_branch"])
            snap = engine.git_snapshot(repo_root)
        state["latest_sha"] = snap["head_sha"]
    else:
        north_star = str(rt.args.get("north_star", "")).strip()
        if not north_star:
            raise ValueError("`args['north_star']` is required unless `resume_roadmap_id` is set.")
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        roadmap_id = f"roadmap-{ts}-{engine.slugify(north_star, 18)}"
        staged = engine.stage_guidance_paths(
            [str(p) for p in rt.args.get("guidance_paths", [])],
            repo_root / engine.STATE_DIR_NAME / roadmap_id / "guidance",
        )
        disallowed = engine.find_disallowed_dirty_paths(snap["status_lines"], allow_dirty)
        state = {
            "roadmap_id": roadmap_id,
            "created_at": engine.utc_now(),
            "updated_at": engine.utc_now(),
            "status": "RUNNING",
            "north_star": north_star,
            "guidance_files": staged["resolved_files"],
            "missing_guidance_paths": staged["missing_paths"],
            "seed_findings": _normalize_seed_findings(rt.args.get("seed_findings")),
            "allow_dirty_paths": sorted(allow_dirty),
            "repo_root": snap["repo_root"],
            "base_branch": snap["branch"],
            "feature_branch": snap["branch"],
            "roadmap_base_sha": snap["head_sha"],
            "latest_sha": snap["head_sha"],
            "planner_conversation_id": None,
            "critic_conversation_id": None,
            "design_critic_conversation_id": None,
            "critic_reports": [],
            "consecutive_critic_plateau_cycles": 0,
            "milestones": [],
            "attempted_milestone_ids": [],
            "attempted_task_hashes": [],
        }
        if disallowed:
            state["status"] = "HUMAN_INPUT_REQUIRED"
            saved = _save_roadmap_state(engine, repo_root, state)
            return _build_roadmap_report(
                state,
                f"Stopped at preflight: uncommitted changes could contaminate audit: {disallowed}",
                "Commit, stash, or revert unrelated changes before launching the roadmap run.",
                saved,
            )
        requested_branch = str(rt.args.get("feature_branch", "")).strip()
        if requested_branch:
            target_branch = requested_branch
        elif snap["branch"] in engine.PROTECTED_BRANCHES:
            target_branch = f"roadmap/{engine.slugify(north_star, 24)}-{roadmap_id[-15:-7]}"
        else:
            target_branch = snap["branch"]

        if target_branch != snap["branch"]:
            engine.run_git(repo_root, "checkout", "-b", target_branch)
            snap = engine.git_snapshot(repo_root)
        state["feature_branch"] = target_branch

    state_path = _save_roadmap_state(engine, repo_root, state)

    max_milestones_raw = rt.args.get("max_milestones")
    max_milestones = int(max_milestones_raw) if max_milestones_raw is not None else None
    stop_on_failure = bool(rt.args.get("stop_on_milestone_failure", True))
    planner_model = str(rt.args.get("planner_model", "pro"))
    enable_user_critic = bool(rt.args.get("enable_user_critic", True))
    run_baseline_critic = bool(rt.args.get("run_baseline_critic", True))
    enable_browser_critic = bool(rt.args.get("enable_browser_critic", True))
    enable_design_critic = bool(rt.args.get("enable_design_critic", True))
    auto_remediate_critic = bool(rt.args.get("auto_remediate_critic", True))
    critic_model = str(rt.args.get("critic_model", "pro"))
    critic_plateau_cycles = max(1, int(rt.args.get("critic_plateau_cycles", 2)))
    max_remediation_chains = max(0, int(rt.args.get("max_remediation_chains", 2)))
    browser_critic_follows = enable_user_critic and enable_browser_critic

    planner_agent: Any = None
    critic_agent: Any = None
    design_critic_agent: Any = None

    stop_reason = ""
    human_action = ""
    duplicate_warning = ""
    should_continue = True

    try:
        if enable_user_critic and run_baseline_critic and not state["critic_reports"]:
            cycle = await _run_post_milestone_critic_cycle(
                rt,
                engine,
                repo_root,
                state,
                stage_label="baseline",
                critic_agent=critic_agent,
                design_critic_agent=design_critic_agent,
                critic_model=critic_model,
                enable_browser_critic=enable_browser_critic,
                enable_design_critic=enable_design_critic,
                auto_remediate_critic=auto_remediate_critic,
                stop_on_failure=stop_on_failure,
                max_remediation_chains=max_remediation_chains,
                browser_critic_follows=browser_critic_follows,
            )
            critic_agent = cycle["critic_agent"]
            design_critic_agent = cycle["design_critic_agent"]
            if cycle["halt"]:
                state["status"] = cycle["status"]
                stop_reason = cycle["stop_reason"]
                human_action = cycle["human_action"]
                state_path = _save_roadmap_state(engine, repo_root, state)
                should_continue = False

        if (
            should_continue
            and resume_id
            and state["milestones"]
            and state["milestones"][-1].get("final_status") != "COMPLETE"
            and state["milestones"][-1].get("run_id")
        ):
            last_m = state["milestones"][-1]
            if engine.is_browser_pending_milestone(last_m):
                last_m["final_status"] = "BROWSER_VERIFICATION_PENDING"
                pending_ids = last_m.get("browser_deferred_criteria") or (
                    engine.extract_browser_only_ids(str(last_m.get("stop_reason", "")))
                )
                last_m["browser_deferred_criteria"] = pending_ids
                state_path = _save_roadmap_state(engine, repo_root, state)
                if enable_user_critic:
                    stage_lbl = engine.stage_label_for(last_m["index"], last_m["milestone_id"])
                    cycle = await _run_post_milestone_critic_cycle(
                        rt,
                        engine,
                        repo_root,
                        state,
                        stage_label=stage_lbl,
                        critic_agent=critic_agent,
                        design_critic_agent=design_critic_agent,
                        critic_model=critic_model,
                        enable_browser_critic=enable_browser_critic,
                        enable_design_critic=enable_design_critic,
                        auto_remediate_critic=auto_remediate_critic,
                        stop_on_failure=stop_on_failure,
                        max_remediation_chains=max_remediation_chains,
                        browser_critic_follows=browser_critic_follows,
                        pending_browser_criteria=pending_ids or None,
                    )
                    critic_agent = cycle["critic_agent"]
                    design_critic_agent = cycle["design_critic_agent"]
                    if cycle["halt"]:
                        state["status"] = cycle["status"]
                        stop_reason = cycle["stop_reason"]
                        human_action = cycle["human_action"]
                        state_path = _save_roadmap_state(engine, repo_root, state)
                        should_continue = False
                else:
                    state["status"] = "HUMAN_INPUT_REQUIRED"
                    stop_reason = (
                        f"Milestone {last_m['index']} ({last_m['milestone_id']}) is awaiting "
                        "browser verification, but enable_user_critic is False."
                    )
                    human_action = (
                        "Re-run with enable_user_critic=True and enable_browser_critic=True "
                        "or verify the pending browser criteria manually."
                    )
                    state_path = _save_roadmap_state(engine, repo_root, state)
                    should_continue = False
            else:
                rt.phase(
                    f"Milestone {last_m['index']} ({last_m['milestone_id']}): "
                    "Resume Dev & Independent Audit"
                )
                milestone_report = await engine.run_single_task(
                    rt,
                    overrides={
                        "resume_run_id": last_m["run_id"],
                        "allow_dirty_paths": state["allow_dirty_paths"],
                        "browser_critic_follows": browser_critic_follows,
                        "validate_only": False,
                    },
                )
                post_m_snap = engine.git_snapshot(repo_root)
                state["latest_sha"] = post_m_snap["head_sha"]
                findings = milestone_report.get("findings_summary", {})
                deferred = milestone_report.get("browser_deferred_criteria", [])
                last_m.update(
                    {
                        "final_status": milestone_report.get("final_status"),
                        "base_sha": milestone_report.get("base_sha"),
                        "final_sha": milestone_report.get("final_sha"),
                        "iterations_count": milestone_report.get("iterations_count"),
                        "open_findings": findings.get("open_ids", []),
                        "resolved_findings": findings.get("resolved_ids", []),
                        "deferred_out_of_scope": findings.get("deferred_out_of_scope_ids", []),
                        "browser_deferred_criteria": deferred,
                        "stop_reason": milestone_report.get("stop_reason"),
                        "state_file": milestone_report.get("state_file"),
                    }
                )
                state_path = _save_roadmap_state(engine, repo_root, state)

                m_status = milestone_report.get("final_status")
                if m_status in {"COMPLETE", "BROWSER_VERIFICATION_PENDING"} and enable_user_critic:
                    stage_lbl = engine.stage_label_for(last_m["index"], last_m["milestone_id"])
                    cycle = await _run_post_milestone_critic_cycle(
                        rt,
                        engine,
                        repo_root,
                        state,
                        stage_label=stage_lbl,
                        critic_agent=critic_agent,
                        design_critic_agent=design_critic_agent,
                        critic_model=critic_model,
                        enable_browser_critic=enable_browser_critic,
                        enable_design_critic=enable_design_critic,
                        auto_remediate_critic=auto_remediate_critic,
                        stop_on_failure=stop_on_failure,
                        max_remediation_chains=max_remediation_chains,
                        browser_critic_follows=browser_critic_follows,
                        pending_browser_criteria=deferred or None,
                    )
                    critic_agent = cycle["critic_agent"]
                    design_critic_agent = cycle["design_critic_agent"]
                    if cycle["halt"]:
                        state["status"] = cycle["status"]
                        stop_reason = cycle["stop_reason"]
                        human_action = cycle["human_action"]
                        state_path = _save_roadmap_state(engine, repo_root, state)
                        should_continue = False
                elif m_status != "COMPLETE" and stop_on_failure:
                    state["status"] = str(m_status or "HUMAN_INPUT_REQUIRED")
                    stop_reason = (
                        f"Milestone {last_m['index']} ({last_m['milestone_id']}) stopped with "
                        f"{m_status}: {milestone_report.get('stop_reason', '')}"
                    )
                    human_action = str(
                        milestone_report.get("human_action_required")
                        or "Inspect milestone state_file and resume roadmap."
                    )
                    state_path = _save_roadmap_state(engine, repo_root, state)
                    should_continue = False

        while should_continue:
            if max_milestones is not None and len(state["milestones"]) >= max_milestones:
                state["status"] = "MILESTONE_LIMIT_REACHED"
                stop_reason = f"Reached caller-specified max_milestones={max_milestones}."
                human_action = (
                    "Review completed milestones and resume with `resume_roadmap_id` if desired."
                )
                state_path = _save_roadmap_state(engine, repo_root, state)
                break

            plateau_warning = ""
            plateau_cycles = int(state.get("consecutive_critic_plateau_cycles", 0))
            if (
                enable_user_critic
                and state["critic_reports"]
                and plateau_cycles >= critic_plateau_cycles
            ):
                latest_c = state["critic_reports"][-1]
                u01_open = int(latest_c["severity_counts"]["U0"]) + int(
                    latest_c["severity_counts"]["U1"]
                )
                if u01_open == 0:
                    state["status"] = "ROADMAP_COMPLETE"
                    stop_reason = (
                        f"Domain-user critic scores plateaued for {plateau_cycles} consecutive "
                        "post-milestone cycles with zero remaining U0/U1 findings."
                    )
                    human_action = (
                        "Review commits, milestone reports, and critic trajectory; approve "
                        "explicitly before pushing or merging."
                    )
                    state_path = _save_roadmap_state(engine, repo_root, state)
                    break
                plateau_warning = (
                    f"Critic average score has not improved for {plateau_cycles} consecutive "
                    f"cycles while {u01_open} U0/U1 findings remain open. Focus tightly on the "
                    "highest-impact open U0/U1 issue or return HUMAN_DECISION_REQUIRED."
                )

            idx = len(state["milestones"]) + 1
            rt.phase(f"Milestone {idx}: Iterative Planning")
            pre_plan_snap = engine.git_snapshot(repo_root)

            if planner_agent is None:
                planner_agent = rt.agent(
                    prompt=PLANNER_STANDING_PROMPT,
                    role="Pynumbra Roadmap Planner",
                    type_name="self",
                    workspace="inherit",
                    model=planner_model,
                )

            async def _plan_step(
                _: str,
                _warn: str = duplicate_warning,
                _plateau: str = plateau_warning,
                _planner: Any = planner_agent,
            ) -> dict[str, Any]:
                return await _planner(
                    _build_planner_prompt(state, _warn, _plateau),
                    PLANNER_DECISION_SCHEMA,
                )

            plan_results = await rt.pipeline(["plan_next_milestone"], _plan_step)
            plan: dict[str, Any] = plan_results[0]
            state["planner_conversation_id"] = planner_agent.conversation_id

            post_plan_snap = engine.git_snapshot(repo_root)
            if post_plan_snap["head_sha"] != pre_plan_snap["head_sha"] or (
                post_plan_snap["status_lines"] != pre_plan_snap["status_lines"]
            ):
                state["status"] = "HUMAN_INPUT_REQUIRED"
                stop_reason = "Planner violated read-only guarantee and altered repository state."
                human_action = "Inspect git status/HEAD before resuming."
                state_path = _save_roadmap_state(engine, repo_root, state)
                break

            decision = plan.get("decision", "HUMAN_DECISION_REQUIRED")
            if decision == "ROADMAP_COMPLETE":
                state["status"] = "ROADMAP_COMPLETE"
                stop_reason = plan.get("reason") or "All justified roadmap milestones completed."
                human_action = (
                    "Review commits and milestone reports; approve explicitly before pushing or "
                    "merging."
                )
                state_path = _save_roadmap_state(engine, repo_root, state)
                break

            if decision == "HUMAN_DECISION_REQUIRED":
                state["status"] = "HUMAN_INPUT_REQUIRED"
                stop_reason = plan.get("reason") or "Planner requires human guidance."
                human_action = stop_reason
                state_path = _save_roadmap_state(engine, repo_root, state)
                break

            mid = engine.slugify(plan.get("milestone_id") or plan.get("title") or f"m{idx}", 32)
            task_text = str(plan.get("task", "")).strip()
            task_hash = hashlib.sha256(task_text.encode("utf-8")).hexdigest()[:16]
            if (
                mid in state["attempted_milestone_ids"]
                or task_hash in state["attempted_task_hashes"]
            ):
                if duplicate_warning:
                    state["status"] = "NO_PROGRESS"
                    stop_reason = f"Planner repeatedly proposed duplicate milestone '{mid}'."
                    human_action = "Provide updated north_star priorities or guidance."
                    state_path = _save_roadmap_state(engine, repo_root, state)
                    break
                duplicate_warning = (
                    f"Milestone '{mid}' was already attempted. Choose a genuinely distinct next "
                    "milestone or return ROADMAP_COMPLETE."
                )
                continue

            duplicate_warning = ""
            state["attempted_milestone_ids"].append(mid)
            state["attempted_task_hashes"].append(task_hash)
            state_path = _save_roadmap_state(engine, repo_root, state)

            rt.phase(f"Milestone {idx} ({mid}): Dev & Independent Audit")
            milestone_run_id = f"{state['roadmap_id']}-m{idx:02d}-{mid[:16]}"
            guidance_ref = ", ".join(state["guidance_files"][:8])
            combined_context = (
                f"Milestone ID: {mid} ({plan.get('title', '')})\n"
                f"Rationale: {plan.get('rationale', '')}\n"
                f"Target subsystems: {plan.get('target_subsystems', [])}\n"
                f"Overall roadmap baseline SHA: {state['roadmap_base_sha']}\n"
                f"Guidance files available for inspection: {guidance_ref}\n\n"
                f"{plan.get('project_context', '')}"
            )
            milestone_report = await engine.run_single_task(
                rt,
                overrides={
                    "run_id": milestone_run_id,
                    "task": task_text,
                    "acceptance_criteria": plan.get("acceptance_criteria", []),
                    "project_context": combined_context,
                    "feature_branch": state["feature_branch"],
                    "allow_dirty_paths": state["allow_dirty_paths"],
                    "browser_critic_follows": browser_critic_follows,
                    "validate_only": False,
                    "resume_run_id": None,
                },
            )

            post_m_snap = engine.git_snapshot(repo_root)
            state["latest_sha"] = post_m_snap["head_sha"]
            findings = milestone_report.get("findings_summary", {})
            deferred = milestone_report.get("browser_deferred_criteria", [])
            state["milestones"].append(
                {
                    "index": idx,
                    "milestone_id": mid,
                    "title": plan.get("title", ""),
                    "rationale": plan.get("rationale", ""),
                    "run_id": milestone_run_id,
                    "final_status": milestone_report.get("final_status"),
                    "base_sha": milestone_report.get("base_sha"),
                    "final_sha": milestone_report.get("final_sha"),
                    "iterations_count": milestone_report.get("iterations_count"),
                    "open_findings": findings.get("open_ids", []),
                    "resolved_findings": findings.get("resolved_ids", []),
                    "deferred_out_of_scope": findings.get("deferred_out_of_scope_ids", []),
                    "browser_deferred_criteria": deferred,
                    "stop_reason": milestone_report.get("stop_reason"),
                    "state_file": milestone_report.get("state_file"),
                }
            )
            state_path = _save_roadmap_state(engine, repo_root, state)

            m_status = milestone_report.get("final_status")
            if m_status in {"COMPLETE", "BROWSER_VERIFICATION_PENDING"} and enable_user_critic:
                stage_lbl = engine.stage_label_for(idx, mid)
                cycle = await _run_post_milestone_critic_cycle(
                    rt,
                    engine,
                    repo_root,
                    state,
                    stage_label=stage_lbl,
                    critic_agent=critic_agent,
                    design_critic_agent=design_critic_agent,
                    critic_model=critic_model,
                    enable_browser_critic=enable_browser_critic,
                    enable_design_critic=enable_design_critic,
                    auto_remediate_critic=auto_remediate_critic,
                    stop_on_failure=stop_on_failure,
                    max_remediation_chains=max_remediation_chains,
                    browser_critic_follows=browser_critic_follows,
                    pending_browser_criteria=deferred or None,
                )
                critic_agent = cycle["critic_agent"]
                design_critic_agent = cycle["design_critic_agent"]
                if cycle["halt"]:
                    state["status"] = cycle["status"]
                    stop_reason = cycle["stop_reason"]
                    human_action = cycle["human_action"]
                    state_path = _save_roadmap_state(engine, repo_root, state)
                    break
            elif m_status != "COMPLETE" and stop_on_failure:
                state["status"] = str(m_status or "HUMAN_INPUT_REQUIRED")
                stop_reason = (
                    f"Milestone {idx} ({mid}) stopped with {m_status}: "
                    f"{milestone_report.get('stop_reason', '')}"
                )
                human_action = str(
                    milestone_report.get("human_action_required")
                    or "Inspect milestone state_file and resume roadmap."
                )
                state_path = _save_roadmap_state(engine, repo_root, state)
                break

    except Exception as exc:
        state["status"] = "RESOURCE_OR_PLATFORM_LIMIT"
        stop_reason = f"Roadmap workflow interrupted by runtime/platform error: {exc!r}"
        human_action = "Inspect error/quota and resume with `resume_roadmap_id`."
        state_path = _save_roadmap_state(engine, repo_root, state)
    finally:
        if planner_agent is not None:
            del planner_agent
        if critic_agent is not None:
            del critic_agent
        if design_critic_agent is not None:
            del design_critic_agent

    report = _build_roadmap_report(state, stop_reason, human_action, state_path)
    rt.log(json.dumps(report, indent=2))
    return report


await main()  # noqa: F704
