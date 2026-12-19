# SPDX-License-Identifier: Apache-2.0
"""Shared execution engine for Pynumbra autonomous development-audit workflows.

This module provides the Git workspace safety checks, atomic ``.agent-state/``
persistence, structured developer/auditor JSON schemas, adaptive triage,
stagnation detection, guidance artifact staging, and sequential ``pipeline()``
dev-audit loop used by both single-task and iterative-roadmap workflows.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STATE_DIR_NAME = ".agent-state"
PROTECTED_BRANCHES = frozenset({"main", "master", "HEAD"})
DEFAULT_DEVELOPER_MODEL = "inherit"
DEFAULT_AUDITOR_MODEL = "pro"
MAX_REMEDIATION_ATTEMPTS_PER_ROOT_CAUSE = 2
MAX_NO_IMPROVEMENT_CYCLES = 2
MAX_REGRESSION_CYCLES = 2
MAX_DISAGREEMENT_CYCLES = 2

_SAFE_GUIDANCE_EXTS = frozenset({".md", ".txt", ".html", ".json", ".png", ".jpg", ".jpeg", ".webp"})
BROWSER_ONLY_ID_RE = re.compile(r"\b(?:UI|UR)-\d{3}\b")
_BROWSER_TEXT_RE = re.compile(
    r"browser|screenshot|viewport|\bDOM\b|headless|playwright|selenium|chrom",
    re.I,
)

DEVELOPER_STANDING_PROMPT = """\
You are `pynumbra-developer`, the primary implementation owner for Pynumbra.

Authoritative instructions and operating rules:
1. Read `AGENTS.md`, relevant Architecture Decision Records (`docs/adr/`), and
   `docs/architecture/` before making structural or scientific changes.
2. Enforce strict package layering under `src/pynumbra/`, Apache-2.0 SPDX headers,
   NumPy-style docstrings with explicit units/axes/coordinate systems, explicit
   `pynumbra.errors` exceptions, Ruff (`E,F,W,I,UP,B,SIM,NPY,PT,RUF,D,N`), and
   strict Pyright (`strict = ["src"]`) cleanliness.
3. Run offline verification commands using the local virtual environment
   (`.venv/bin/ruff check .`, `.venv/bin/ruff format --check .`,
   `.venv/bin/pyright --pythonpath .venv/bin/python`, `.venv/bin/pytest`, and
   `PYNUMBRA_REQUIRE_REFERENCE=1 .venv/bin/pytest tests/reference` when relevant)
   so execution stays sandbox-safe without network access.
4. Work strictly on the designated local feature branch. Local commits on the
   designated local feature branch are allowed and encouraged by the repository
   owner — stage and commit completed work locally when ready for audit (unless
   explicitly instructed that the turn is read-only validation).
5. NEVER push, merge, rebase onto main/master, modify `.agents/`, modify the
   auditor's assessment profile, touch unrelated dirty paths, or call
   `ask_question` (if blocked or needing human judgment, return
   `status="HUMAN_INPUT_REQUIRED"` or `status="BLOCKED"` via `finish`).
6. Always conclude by calling `finish` with a JSON object matching the exact
   handoff schema provided for the turn.
"""

AUDITOR_STANDING_PROMPT = """\
You are `pynumbra-auditor`, an independent, read-only Pynumbra code assessor.

Authoritative instructions and operating rules:
1. Load and strictly follow `.agents/skills/code-assessor/SKILL.md`,
   `.agents/skills/code-assessor/references/pynumbra-assessment-profile.md`,
   `.agents/skills/code-assessor/references/domain-checks.md`, and
   `AGENTS.md` (along with relevant `docs/adr/` files).
2. Read-only independence is non-negotiable: NEVER create, edit, format,
   delete, stage, commit, push, merge, reset, or stash any repository files or
   Git refs. Do not install packages or access the network.
3. Treat the developer handoff strictly as unverified claims to check. Always
   inspect the actual Git baseline, diff (`git diff <base>..<head>`), full
   changed files, surrounding callers, contracts, and tests.
4. Independently run safe offline verification commands (e.g.,
   `.venv/bin/ruff check .`, `.venv/bin/ruff format --check .`,
   `.venv/bin/pyright --pythonpath .venv/bin/python`, `.venv/bin/pytest`) and
   report exact observed results. Never claim a check passed without running it.
5. Separate confirmed defects (with exact file:line references and evidence),
   unverified risks, and audit limitations. Preserve exact finding IDs across
   re-verification turns and verify whether prior findings are truly resolved
   and whether remediation introduced regressions.
6. NEVER call `ask_question`. If human or scientific judgment is required, set
   `next_action_recommendation="HUMAN_DECISION_REQUIRED"` and explain why in
   `human_decision_reason`. Otherwise leave `human_decision_reason` as `""`.
7. Produce at most ONE prioritized `prioritized_next_run_prompt` when remediation
   or evidence gathering is needed. Always conclude by calling `finish` with
   the exact required JSON schema.
"""

DEVELOPER_HANDOFF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": [
                "COMMITTED",
                "INVESTIGATED_NO_CHANGES",
                "VALIDATED_READ_ONLY",
                "HUMAN_INPUT_REQUIRED",
                "BLOCKED",
            ],
        },
        "base_sha": {"type": "string"},
        "head_sha": {"type": "string"},
        "branch": {"type": "string"},
        "changed_files": {"type": "array", "items": {"type": "string"}},
        "implementation_summary": {"type": "string"},
        "tests_added_or_modified": {"type": "array", "items": {"type": "string"}},
        "verification_commands": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "exit_code": {"type": "integer"},
                    "scope": {"type": "string"},
                    "result_summary": {"type": "string"},
                },
                "required": ["command", "exit_code", "scope", "result_summary"],
            },
        },
        "known_limitations": {"type": "array", "items": {"type": "string"}},
        "decisions_needed": {"type": "array", "items": {"type": "string"}},
        "blocker_reason": {"type": "string"},
        "browser_only_pending_criteria": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status",
        "base_sha",
        "head_sha",
        "branch",
        "changed_files",
        "implementation_summary",
        "tests_added_or_modified",
        "verification_commands",
        "known_limitations",
        "decisions_needed",
        "blocker_reason",
        "browser_only_pending_criteria",
    ],
}

AUDITOR_REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": [
                "PASS",
                "PASS WITH NON-BLOCKING NOTES",
                "REQUEST CHANGES",
                "INSUFFICIENT EVIDENCE",
            ],
        },
        "reviewed_commit_sha": {"type": "string"},
        "base_sha": {"type": "string"},
        "branch": {"type": "string"},
        "audit_scopes": {"type": "array", "items": {"type": "string"}},
        "executive_summary": {"type": "string"},
        "acceptance_criteria_coverage": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "criterion": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": ["Met", "Partial", "Not met", "Unverified"],
                    },
                    "evidence_location": {"type": "string"},
                    "notes": {"type": "string"},
                },
                "required": ["criterion", "status", "evidence_location", "notes"],
            },
        },
        "confirmed_defects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "severity": {"type": "string", "enum": ["P0", "P1", "P2", "P3"]},
                    "title": {"type": "string"},
                    "root_cause_key": {"type": "string"},
                    "location": {"type": "string"},
                    "evidence": {"type": "string"},
                    "trigger": {"type": "string"},
                    "impact": {"type": "string"},
                    "recommended_correction": {"type": "string"},
                    "regression_test": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["High", "Medium", "Low"]},
                    "confidence_reason": {"type": "string"},
                    "in_scope": {"type": "boolean"},
                    "is_regression": {"type": "boolean"},
                },
                "required": [
                    "id",
                    "severity",
                    "title",
                    "root_cause_key",
                    "location",
                    "evidence",
                    "trigger",
                    "impact",
                    "recommended_correction",
                    "regression_test",
                    "confidence",
                    "confidence_reason",
                    "in_scope",
                    "is_regression",
                ],
            },
        },
        "unverified_risks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "location": {"type": "string"},
                    "concern": {"type": "string"},
                    "verification_needed": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["High", "Medium", "Low"]},
                },
                "required": [
                    "id",
                    "title",
                    "location",
                    "concern",
                    "verification_needed",
                    "confidence",
                ],
            },
        },
        "audit_limitations": {"type": "array", "items": {"type": "string"}},
        "verified_checks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "result": {
                        "type": "string",
                        "enum": ["PASS", "FAIL", "NOT RUN", "MISSING"],
                    },
                    "evidence": {"type": "string"},
                    "limitations": {"type": "string"},
                },
                "required": ["command", "result", "evidence", "limitations"],
            },
        },
        "resolved_finding_ids": {"type": "array", "items": {"type": "string"}},
        "reopened_finding_ids": {"type": "array", "items": {"type": "string"}},
        "prioritized_next_run_prompt": {"type": "string"},
        "next_action_recommendation": {
            "type": "string",
            "enum": [
                "PASS_COMPLETE",
                "ONE_SHOT_FIX",
                "STAGED_FIX",
                "EVIDENCE_GATHERING",
                "HUMAN_DECISION_REQUIRED",
                "PLATFORM_BLOCKED",
            ],
        },
        "human_decision_reason": {
            "type": "string",
            "description": (
                "Non-empty ONLY when next_action_recommendation is HUMAN_DECISION_REQUIRED; "
                "leave as empty string '' otherwise."
            ),
        },
    },
    "required": [
        "verdict",
        "reviewed_commit_sha",
        "base_sha",
        "branch",
        "audit_scopes",
        "executive_summary",
        "acceptance_criteria_coverage",
        "confirmed_defects",
        "unverified_risks",
        "audit_limitations",
        "verified_checks",
        "resolved_finding_ids",
        "reopened_finding_ids",
        "prioritized_next_run_prompt",
        "next_action_recommendation",
        "human_decision_reason",
    ],
}


@dataclass(frozen=True)
class WorkflowRuntime:
    """Antigravity Dynamic Workflow runtime primitives passed into entrypoints.

    Parameters
    ----------
    args : dict[str, Any]
        Input arguments passed via ``run_workflow(Args=...)``.
    workspaces : tuple[str, ...]
        Active workspace root paths, with the primary repository first.
    conversation_id : str
        Parent Antigravity conversation ID executing the workflow.
    step_index : int
        Step index of the ``run_workflow`` invocation.
    log : Callable[..., None]
        Workflow logger primitive.
    phase : Callable[[str], None]
        Workflow phase grouping primitive.
    agent : Callable[..., Any]
        Workflow agent factory primitive.
    pipeline : Callable[[list[Any], Callable[[Any], Any]], Any]
        Workflow sequential pipeline primitive.
    """

    args: dict[str, Any]
    workspaces: tuple[str, ...]
    conversation_id: str
    step_index: int
    log: Callable[..., None]
    phase: Callable[[str], None]
    agent: Callable[..., Any]
    pipeline: Callable[[list[Any], Callable[[Any], Any]], Any]


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def slugify(text: str, max_len: int = 36) -> str:
    """Convert arbitrary task text into a safe Git branch slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if not slug:
        slug = "task"
    return slug[:max_len].strip("-") or "task"


def discover_chrome_executable(
    *,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
    which: Callable[[str], str | None] = shutil.which,
    is_file: Callable[[str], bool] = os.path.isfile,
) -> str | None:
    """Locate a local Chrome or Chromium executable for optional CDP verification.

    Parameters
    ----------
    env : Mapping[str, str] | None, optional
        Environment variable mapping to inspect. Defaults to ``os.environ``.
    platform : str | None, optional
        Platform identifier (e.g., ``"darwin"``, ``"linux"``). Defaults to
        ``sys.platform``.
    which : Callable[[str], str | None], optional
        Executable lookup helper matching :func:`shutil.which`.
    is_file : Callable[[str], bool], optional
        File existence predicate matching :func:`os.path.isfile`.

    Returns
    -------
    str | None
        Absolute or resolved path to the first discovered browser executable,
        or ``None`` if no matching executable is present.
    """
    env_map = os.environ if env is None else env
    plat = sys.platform if platform is None else platform

    for var in ("PYNUMBRA_CHROME_PATH", "CHROME_PATH", "CHROME_BIN"):
        candidate = str(env_map.get(var, "")).strip()
        if candidate and is_file(candidate):
            return candidate

    for name in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "chrome",
    ):
        found = which(name)
        if found:
            return found

    if plat == "darwin":
        mac_candidates = (
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            os.path.expanduser("~/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
        )
        for path in mac_candidates:
            if is_file(path):
                return path

    return None


def strip_milestone_prefixes(label: str) -> str:
    """Strip repeated leading ``mNN-`` and trailing ``(-critic)?-fix`` tokens."""
    original = label.strip()
    cleaned = original
    while True:
        updated = re.sub(r"^m\d+-", "", cleaned)
        updated = re.sub(r"(?:-critic)?-fix$", "", updated)
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = cleaned.strip("-")
    return cleaned or original


def remediation_milestone_id(stage_label: str, max_len: int = 32) -> str:
    """Build a non-nested slug for a critic remediation milestone."""
    return slugify(f"{strip_milestone_prefixes(stage_label)}-fix", max_len)


def stage_label_for(idx: int, milestone_id: str) -> str:
    """Build a single-prefix ``mNN-<base>`` critic stage label."""
    return f"m{idx:02d}-{strip_milestone_prefixes(milestone_id)}"


def is_critic_remediation_milestone(milestone: Mapping[str, Any]) -> bool:
    """Return True if a milestone record represents a post-critic remediation pass."""
    if milestone.get("kind") == "critic_remediation":
        return True
    title = str(milestone.get("title", ""))
    return title.startswith("Remediate ") and "critic findings" in title


def trailing_remediation_chain_depth(milestones: list[dict[str, Any]]) -> int:
    """Count consecutive critic-remediation milestones at the end of ``milestones``."""
    depth = 0
    for item in reversed(milestones):
        if is_critic_remediation_milestone(item):
            depth += 1
        else:
            break
    return depth


def extract_browser_only_ids(text: str) -> list[str]:
    """Return sorted unique ``UI-NNN`` and ``UR-NNN`` identifiers mentioned in ``text``."""
    return sorted(set(BROWSER_ONLY_ID_RE.findall(text)))


def is_browser_only_criterion(item: Mapping[str, Any]) -> bool:
    """Return True if an acceptance criterion entry is Unverified and browser-only."""
    return item.get("status") == "Unverified" and bool(
        BROWSER_ONLY_ID_RE.search(str(item.get("criterion", "")))
    )


def is_browser_only_risk(risk: Mapping[str, Any]) -> bool:
    """Return True if an auditor unverified risk concerns live-browser verification."""
    combined = " ".join(
        str(risk.get(key, "")) for key in ("title", "concern", "verification_needed")
    )
    return bool(_BROWSER_TEXT_RE.search(combined))


def is_browser_only_developer_block(
    dev_handoff: Mapping[str, Any],
    last_triage: Mapping[str, Any] | None,
) -> bool:
    """Return True when a developer ``BLOCKED`` handoff reflects only browser-only checks."""
    if dev_handoff.get("status") != "BLOCKED":
        return False
    if last_triage is not None and last_triage.get("actionable_defects"):
        return False
    pending = dev_handoff.get("browser_only_pending_criteria")
    if isinstance(pending, list) and len(pending) > 0:
        return True
    reason = str(dev_handoff.get("blocker_reason", ""))
    return "triaged_actionable_defects=[]" in reason and bool(_BROWSER_TEXT_RE.search(reason))


def is_browser_pending_milestone(milestone: Mapping[str, Any]) -> bool:
    """Return True when a milestone awaits handoff to the browser-enabled critic stage."""
    status = milestone.get("final_status")
    if status == "BROWSER_VERIFICATION_PENDING":
        return True
    if status != "RESOURCE_OR_PLATFORM_LIMIT":
        return False
    if milestone.get("open_findings"):
        return False
    stop_reason = str(milestone.get("stop_reason", ""))
    return (
        "Developer blocked" in stop_reason
        and "triaged_actionable_defects=[]" in stop_reason
        and bool(_BROWSER_TEXT_RE.search(stop_reason))
    )


def _browser_guidance_block(state: Mapping[str, Any], role: str) -> str:
    """Return shared Chrome discovery and browser-critic ownership guidance for prompts."""
    chrome = state.get("chrome_executable") or "not found — set PYNUMBRA_CHROME_PATH"
    lines = [
        f"Headless Chrome for optional CDP/DOM checks: {chrome}. "
        "Do not rely on `which google-chrome`; on macOS Chrome is an app bundle."
    ]
    if bool(state.get("browser_critic_follows")):
        if role == "developer":
            lines.append(
                "Live-browser screenshot/visual and end-to-end DOM-flow verification of "
                "UI-*/UR-* items is owned by the downstream browser-enabled critic stage. "
                "Never return status='BLOCKED' solely for that; list those IDs in "
                "`browser_only_pending_criteria` and return COMMITTED or INVESTIGATED_NO_CHANGES."
            )
        elif role == "auditor":
            lines.append(
                "Mark such criteria 'Unverified' with notes 'deferred to browser critic'; "
                "never use PLATFORM_BLOCKED, REQUEST CHANGES, or EVIDENCE_GATHERING solely "
                "for them."
            )
    return "\n".join(lines)


def run_git(
    repo_root: Path, *git_args: str, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Run a local Git command in ``repo_root`` without network side effects."""
    proc = subprocess.run(
        ["git", *git_args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(git_args)} failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    return proc


def _parse_porcelain_path(line: str) -> str:
    """Extract the workspace-relative path from a ``git status --porcelain`` line."""
    raw = line[3:] if len(line) > 3 else line.strip()
    if " -> " in raw:
        raw = raw.split(" -> ", 1)[1]
    return raw.strip().strip('"')


def git_snapshot(repo_root: Path) -> dict[str, Any]:
    """Capture current Git branch, HEAD SHA, and working-tree status lines."""
    top = Path(run_git(repo_root, "rev-parse", "--show-toplevel").stdout.strip()).resolve()
    branch = run_git(repo_root, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    head_sha = run_git(repo_root, "rev-parse", "HEAD").stdout.strip()
    status_proc = run_git(repo_root, "status", "--porcelain=v1", "--untracked-files=all")
    status_lines = [ln for ln in status_proc.stdout.splitlines() if ln.strip()]
    return {
        "repo_root": str(top),
        "branch": branch,
        "head_sha": head_sha,
        "status_lines": status_lines,
    }


def find_disallowed_dirty_paths(
    status_lines: list[str],
    allow_dirty_paths: set[str],
) -> list[str]:
    """Return porcelain lines for uncommitted changes not permitted by ``allow_dirty_paths``."""
    disallowed: list[str] = []
    for line in status_lines:
        rel_path = _parse_porcelain_path(line)
        if rel_path == STATE_DIR_NAME or rel_path.startswith(f"{STATE_DIR_NAME}/"):
            continue
        if rel_path in allow_dirty_paths:
            continue
        disallowed.append(line)
    return disallowed


def ensure_local_state_excluded(repo_root: Path) -> None:
    """Ensure ``.agent-state/`` is ignored via ``.git/info/exclude`` without editing repo files."""
    exclude_path = repo_root / ".git" / "info" / "exclude"
    if not exclude_path.parent.exists():
        return
    existing = exclude_path.read_text(encoding="utf-8") if exclude_path.exists() else ""
    lines = {ln.strip() for ln in existing.splitlines()}
    if f"{STATE_DIR_NAME}/" not in lines and STATE_DIR_NAME not in lines:
        suffix = "" if existing.endswith("\n") or not existing else "\n"
        exclude_path.write_text(f"{existing}{suffix}{STATE_DIR_NAME}/\n", encoding="utf-8")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON state to ``path`` using a temporary file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def save_run_state(repo_root: Path, state: dict[str, Any]) -> Path:
    """Persist run state and update ``.agent-state/latest_run.json`` atomically."""
    state["updated_at"] = utc_now()
    state_dir = repo_root / STATE_DIR_NAME / state["run_id"]
    state_path = state_dir / "state.json"
    atomic_write_json(state_path, state)
    atomic_write_json(
        repo_root / STATE_DIR_NAME / "latest_run.json",
        {
            "run_id": state["run_id"],
            "status": state["status"],
            "state_file": str(state_path),
            "updated_at": state["updated_at"],
        },
    )
    return state_path


def stage_guidance_paths(
    guidance_paths: list[str],
    extract_root: Path,
) -> dict[str, Any]:
    """Resolve guidance files/directories and safely extract ``.zip`` bundles.

    Parameters
    ----------
    guidance_paths : list[str]
        Input file, directory, or zip archive paths supplied by the caller.
    extract_root : Path
        Directory inside ``.agent-state/`` where extracted archives are stored.

    Returns
    -------
    dict[str, Any]
        Mapping containing ``resolved_files`` (list of readable file paths) and
        ``missing_paths`` (list of inputs that were not found).
    """
    resolved_files: list[str] = []
    missing_paths: list[str] = []
    seen: set[str] = set()

    def _add_file(path: Path) -> None:
        s = str(path.resolve())
        if s not in seen:
            seen.add(s)
            resolved_files.append(s)

    for raw in guidance_paths:
        p = Path(str(raw)).expanduser()
        if not p.exists():
            missing_paths.append(str(raw))
            continue
        if p.is_file() and p.suffix.lower() == ".zip":
            dest_dir = (extract_root / slugify(p.stem, 32)).resolve()
            dest_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(p, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    rel_parts = [
                        part for part in Path(info.filename).parts if part not in {"", "."}
                    ]
                    if not rel_parts or ".." in rel_parts or rel_parts[0] == "__MACOSX":
                        continue
                    if rel_parts[-1].startswith("._") or rel_parts[-1] == ".DS_Store":
                        continue
                    target = (dest_dir / Path(*rel_parts)).resolve()
                    if not target.is_relative_to(dest_dir):
                        continue
                    if target.suffix.lower() not in _SAFE_GUIDANCE_EXTS:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, target.open("wb") as dst:
                        dst.write(src.read())
                    _add_file(target)
        elif p.is_file():
            _add_file(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if (
                    child.is_file()
                    and not child.name.startswith(".")
                    and "__MACOSX" not in child.parts
                    and child.suffix.lower() in _SAFE_GUIDANCE_EXTS
                ):
                    _add_file(child)

    return {"resolved_files": resolved_files, "missing_paths": missing_paths}


def normalize_acceptance_criteria(raw: Any, task: str) -> list[str]:
    """Normalize acceptance criteria input into a non-empty list of strings."""
    if isinstance(raw, list):
        items = [str(item).strip() for item in raw if str(item).strip()]
        if items:
            return items
    elif isinstance(raw, str) and raw.strip():
        lines = [ln.strip("-* \t") for ln in raw.splitlines() if ln.strip()]
        if lines:
            return lines
    return [f"Satisfy the requested task accurately and verify with relevant checks: {task}"]


def inspect_agent_configuration(repo_root: Path) -> dict[str, bool]:
    """Check presence of Pynumbra agent and assessment skill artifacts."""
    required_paths = {
        "agents_md": repo_root / "AGENTS.md",
        "developer_agent": repo_root / ".agents" / "agents" / "pynumbra-developer.md",
        "auditor_agent": repo_root / ".agents" / "agents" / "pynumbra-auditor.md",
        "code_assessor_skill": repo_root / ".agents" / "skills" / "code-assessor" / "SKILL.md",
        "assessment_profile": (
            repo_root
            / ".agents"
            / "skills"
            / "code-assessor"
            / "references"
            / "pynumbra-assessment-profile.md"
        ),
        "developer_skill": repo_root / ".agents" / "skills" / "pynumbra-development" / "SKILL.md",
        "critic_agent": repo_root / ".agents" / "agents" / "pynumbra-critic.md",
        "critic_skill": repo_root / ".agents" / "skills" / "pynumbra-user-critic" / "SKILL.md",
    }
    return {name: path.exists() for name, path in required_paths.items()}


def _build_initial_dev_prompt(state: dict[str, Any]) -> str:
    """Build the first-turn implementation prompt for ``pynumbra-developer``."""
    criteria_block = "\n".join(f"- {c}" for c in state["acceptance_criteria"])
    allow_dirty = state.get("allow_dirty_paths") or []
    dirty_note = (
        f"Do NOT modify or stage pre-existing allowed dirty files: {allow_dirty}\n"
        if allow_dirty
        else ""
    )
    project_context = state.get("project_context") or "None provided beyond repository docs."
    return (
        "Task: Implement the requested Pynumbra change on the dedicated local feature branch.\n\n"
        f"Repository root: {state['repo_root']}\n"
        f"Dedicated feature branch: {state['feature_branch']}\n"
        f"Baseline SHA: {state['base_sha']}\n"
        f"{dirty_note}\n"
        f"Original development request:\n{state['task']}\n\n"
        f"Acceptance criteria (preserve completely):\n{criteria_block}\n\n"
        f"Additional project context:\n{project_context}\n\n"
        "Instructions:\n"
        "1. Confirm you are on the dedicated feature branch and inspect the relevant code, "
        "`AGENTS.md`, and applicable `docs/adr/` / `docs/architecture/` documents.\n"
        "2. Implement the change comprehensively when requirements are clear. If a genuine "
        "scientific, architectural, or requirement ambiguity prevents safe implementation, do NOT "
        "guess: stop and report `status='HUMAN_INPUT_REQUIRED'` with `decisions_needed`.\n"
        "3. Add or update unit, scientific, contract, or integration tests as appropriate.\n"
        "4. Run offline checks using `.venv/bin/ruff check .`, `.venv/bin/ruff format --check .`, "
        "`.venv/bin/pyright --pythonpath .venv/bin/python`, `.venv/bin/pytest`, and "
        "`PYNUMBRA_REQUIRE_REFERENCE=1 .venv/bin/pytest tests/reference` (when relevant).\n"
        "5. Local commits on the dedicated feature branch are allowed and encouraged so "
        "`pynumbra-auditor` can verify an exact commit SHA. Stage and commit only your intended "
        "changes locally on the feature branch and leave the working tree clean (except any "
        "explicitly excluded baseline dirty files). NEVER push, merge, tag, release, or call "
        "`ask_question`.\n"
        "6. Return the exact structured handoff via `finish`.\n\n"
        f"{_browser_guidance_block(state, 'developer')}"
    )


def _build_remediation_dev_prompt(
    state: dict[str, Any],
    triage: dict[str, Any],
    audit: dict[str, Any],
) -> str:
    """Build an adaptive remediation or evidence-gathering prompt for ``pynumbra-developer``."""
    mode = triage["next_phase"]
    criteria_block = "\n".join(f"- {c}" for c in state["acceptance_criteria"])
    defects_json = json.dumps(triage["actionable_defects"], indent=2)
    unmet_json = json.dumps(triage["unmet_criteria"], indent=2)
    risks_json = json.dumps(audit.get("unverified_risks", []), indent=2)
    allow_dirty = state.get("allow_dirty_paths") or []
    dirty_note = (
        f"Preserve pre-existing allowed dirty files untouched: {allow_dirty}\n"
        if allow_dirty
        else ""
    )

    if mode == "evidence_gathering":
        directive = (
            "Phase: Evidence gathering for unverified risks (NO speculative implementation).\n"
            "The auditor found no confirmed in-scope P0/P1/P2 defects, but identified unverified "
            "risks or insufficient verification evidence. Investigate the items below, run "
            "targeted tests or analytical verification commands, and commit tests/fixes ONLY if "
            "you confirm a real defect or missing test coverage. Otherwise return "
            "`status='INVESTIGATED_NO_CHANGES'` with concrete observed evidence."
        )
    else:
        directive = (
            "Phase: Adaptive remediation of confirmed in-scope defects.\n"
            "Address ONLY the confirmed, justified in-scope defects and unmet acceptance criteria "
            "below. Do NOT implement out-of-scope suggestions or expand the roadmap. Add "
            "regression tests for every fixed defect, re-run verification commands, and commit "
            "locally on the feature branch."
        )

    return (
        f"{directive}\n\n"
        f"Repository root: {state['repo_root']}\n"
        f"Feature branch: {state['feature_branch']}\n"
        f"Current HEAD SHA: {state['latest_sha']}\n"
        f"Baseline SHA: {state['base_sha']}\n"
        f"{dirty_note}\n"
        f"Original request:\n{state['task']}\n\n"
        f"Original acceptance criteria:\n{criteria_block}\n\n"
        f"Prioritized auditor prompt:\n{audit.get('prioritized_next_run_prompt', '')}\n\n"
        f"Triaged actionable defects:\n{defects_json}\n\n"
        f"Unmet or partial acceptance criteria:\n{unmet_json}\n\n"
        f"Unverified risks to investigate:\n{risks_json}\n\n"
        "NEVER push, merge, or call `ask_question`. Return the structured handoff via `finish`.\n\n"
        f"{_browser_guidance_block(state, 'developer')}"
    )


def _build_auditor_prompt(
    state: dict[str, Any],
    dev_handoff: dict[str, Any],
    head_sha: str,
) -> str:
    """Build an independent verification prompt for ``pynumbra-auditor``."""
    criteria_block = "\n".join(f"- {c}" for c in state["acceptance_criteria"])
    open_findings = [
        f
        for f in state["findings_ledger"].values()
        if f.get("status") in {"open", "reopened", "unverified_risk"}
    ]
    prior_resolved = [
        fid for fid, f in state["findings_ledger"].items() if f.get("status") == "resolved"
    ]
    handoff_json = json.dumps(dev_handoff, indent=2)
    open_json = json.dumps(open_findings, indent=2)
    return (
        "Task: Perform an independent, read-only Pynumbra audit of the committed changes.\n\n"
        f"Repository root: {state['repo_root']}\n"
        f"Feature branch: {state['feature_branch']}\n"
        f"Base SHA: {state['base_sha']}\n"
        f"Exact HEAD SHA to audit: {head_sha}\n\n"
        f"Original request:\n{state['task']}\n\n"
        f"Original acceptance criteria:\n{criteria_block}\n\n"
        f"Developer handoff (UNTRUSTED claims — map to verify, NOT proof):\n{handoff_json}\n\n"
        f"Previously open/unverified findings to check:\n{open_json}\n\n"
        f"Previously resolved finding IDs (watch for regressions): {prior_resolved}\n\n"
        "Audit instructions:\n"
        "1. Verify `git rev-parse HEAD` matches the exact HEAD SHA above and inspect "
        f"`git diff {state['base_sha']}..{head_sha}`, commit history, changed files, and callers.\n"
        "2. Follow `.agents/skills/code-assessor/SKILL.md` and "
        "`.agents/skills/code-assessor/references/pynumbra-assessment-profile.md`.\n"
        "3. Independently run safe offline checks (`.venv/bin/ruff check .`, "
        "`.venv/bin/ruff format --check .`, `.venv/bin/pyright --pythonpath .venv/bin/python`, "
        "relevant `.venv/bin/pytest`, and `PYNUMBRA_REQUIRE_REFERENCE=1 .venv/bin/pytest "
        "tests/reference` when applicable).\n"
        "4. Check whether prior open findings were truly resolved (list IDs in "
        "`resolved_finding_ids`) or reopened (`reopened_finding_ids`), and flag any regressions "
        "with `is_regression=true`.\n"
        "5. Strictly separate `confirmed_defects`, `unverified_risks`, and `audit_limitations`. "
        "Set `in_scope=true` only for findings required by the original request, acceptance "
        "criteria, or Pynumbra correctness/safety invariants on touched code.\n"
        "6. Remain 100% read-only: NEVER modify files, stage, commit, push, merge, or call "
        "`ask_question`. Provide at most ONE `prioritized_next_run_prompt` when remediation or "
        "evidence gathering is needed, and return the structured JSON via `finish`.\n\n"
        f"{_browser_guidance_block(state, 'auditor')}"
    )


def _severity_rank(severity: str) -> int:
    """Return numeric sort rank for severity labels (lower is higher priority)."""
    return {"P0": 0, "P1": 1, "P2": 2, "P3": 3}.get(severity, 9)


def _triage_audit_result(
    state: dict[str, Any],
    audit: dict[str, Any],
    head_sha: str,
    prev_head_sha: str,
) -> dict[str, Any]:
    """Independently triage auditor findings and update the persistent findings ledger."""
    ledger: dict[str, dict[str, Any]] = state["findings_ledger"]
    prev_open_keys = {
        k
        for k, v in ledger.items()
        if v.get("status") in {"open", "reopened"}
        and v.get("in_scope", True)
        and v.get("severity") in {"P0", "P1", "P2"}
    }
    prev_risk_keys = {k for k, v in ledger.items() if v.get("status") == "unverified_risk"}

    for resolved_id in audit.get("resolved_finding_ids", []):
        if resolved_id in ledger:
            ledger[resolved_id]["status"] = "resolved"
            ledger[resolved_id]["resolved_sha"] = head_sha

    confirmed = list(audit.get("confirmed_defects", []))
    confirmed.sort(
        key=lambda d: (
            0 if d.get("in_scope", True) else 1,
            _severity_rank(d.get("severity", "P3")),
            0 if d.get("is_regression", False) else 1,
            d.get("id", ""),
        )
    )

    actionable_defects: list[dict[str, Any]] = []
    deferred_out_of_scope: list[dict[str, Any]] = []
    non_blocking_notes: list[dict[str, Any]] = []
    current_open_keys: set[str] = set()
    incremented_root_causes: set[str] = set()
    regression_count = 0

    for defect in confirmed:
        fid = defect.get("id") or defect.get("root_cause_key") or defect.get("title", "unknown")
        sev = defect.get("severity", "P3")
        in_scope = bool(defect.get("in_scope", True))
        is_reg = bool(defect.get("is_regression", False))
        root_key = defect.get("root_cause_key") or fid

        prev_entry = ledger.get(fid)
        was_resolved = prev_entry is not None and prev_entry.get("status") == "resolved"
        attempts = prev_entry.get("remediation_attempts", 0) if prev_entry else 0
        if (
            prev_entry is not None
            and prev_entry.get("targeted_in_last_iteration")
            and sev in {"P0", "P1", "P2"}
            and in_scope
        ):
            attempts += 1

        if not in_scope:
            status = "deferred_out_of_scope"
            deferred_out_of_scope.append(defect)
        elif sev in {"P0", "P1", "P2"}:
            reopened = was_resolved or fid in audit.get("reopened_finding_ids", [])
            status = "reopened" if reopened else "open"
            actionable_defects.append(defect)
            current_open_keys.add(fid)
            if is_reg:
                regression_count += 1
        else:
            status = "non_blocking_p3"
            non_blocking_notes.append(defect)

        ledger[fid] = {
            "id": fid,
            "root_cause_key": root_key,
            "severity": sev,
            "title": defect.get("title", ""),
            "location": defect.get("location", ""),
            "in_scope": in_scope,
            "is_regression": is_reg,
            "status": status,
            "remediation_attempts": attempts,
            "targeted_in_last_iteration": False,
            "last_seen_sha": head_sha,
        }

        if in_scope and sev in {"P0", "P1", "P2"}:
            rc_counts = state["remediation_attempts_by_root_cause"]
            if (
                prev_entry is not None
                and prev_entry.get("targeted_in_last_iteration")
                and root_key not in incremented_root_causes
            ):
                rc_counts[root_key] = rc_counts.get(root_key, 0) + 1
                incremented_root_causes.add(root_key)
            elif root_key not in rc_counts:
                rc_counts[root_key] = 0

    for fid, entry in list(ledger.items()):
        if (
            entry.get("status") in {"open", "reopened"}
            and entry.get("in_scope", True)
            and entry.get("severity") in {"P0", "P1", "P2"}
            and fid not in current_open_keys
        ):
            entry["status"] = "resolved"
            entry["resolved_sha"] = head_sha

    browser_critic_follows = bool(state.get("browser_critic_follows"))
    current_risk_keys: set[str] = set()
    non_browser_risks: list[dict[str, Any]] = []
    browser_deferred_criteria: list[str] = []
    for risk in audit.get("unverified_risks", []):
        rid = risk.get("id") or risk.get("title", "risk")
        if browser_critic_follows and is_browser_only_risk(risk):
            ledger[rid] = {
                "id": rid,
                "root_cause_key": rid,
                "severity": "RISK",
                "title": risk.get("title", ""),
                "location": risk.get("location", ""),
                "in_scope": True,
                "is_regression": False,
                "status": "deferred_to_browser_critic",
                "remediation_attempts": ledger.get(rid, {}).get("remediation_attempts", 0),
                "targeted_in_last_iteration": False,
                "last_seen_sha": head_sha,
            }
            browser_deferred_criteria.append(str(rid))
            continue
        non_browser_risks.append(risk)
        current_risk_keys.add(rid)
        ledger[rid] = {
            "id": rid,
            "root_cause_key": rid,
            "severity": "RISK",
            "title": risk.get("title", ""),
            "location": risk.get("location", ""),
            "in_scope": True,
            "is_regression": False,
            "status": "unverified_risk",
            "remediation_attempts": ledger.get(rid, {}).get("remediation_attempts", 0),
            "targeted_in_last_iteration": False,
            "last_seen_sha": head_sha,
        }

    for rid, entry in list(ledger.items()):
        if entry.get("status") == "unverified_risk" and rid not in current_risk_keys:
            entry["status"] = "resolved"
            entry["resolved_sha"] = head_sha

    raw_unmet_criteria = [
        item
        for item in audit.get("acceptance_criteria_coverage", [])
        if item.get("status") != "Met"
    ]
    if browser_critic_follows:
        unmet_criteria: list[dict[str, Any]] = []
        for item in raw_unmet_criteria:
            if is_browser_only_criterion(item):
                crit_text = str(item.get("criterion", ""))
                if crit_text:
                    browser_deferred_criteria.append(crit_text)
            else:
                unmet_criteria.append(item)
    else:
        unmet_criteria = raw_unmet_criteria

    if browser_deferred_criteria:
        existing_deferred = state.setdefault("browser_deferred_criteria", [])
        for entry_text in browser_deferred_criteria:
            if entry_text not in existing_deferred:
                existing_deferred.append(entry_text)

    verified_passes = [
        chk for chk in audit.get("verified_checks", []) if chk.get("result") == "PASS"
    ]

    newly_resolved_open = prev_open_keys - current_open_keys
    newly_resolved_risks = prev_risk_keys - current_risk_keys
    commit_advanced = head_sha != prev_head_sha
    improvement_observed = bool(
        newly_resolved_open
        or newly_resolved_risks
        or (len(current_open_keys) < len(prev_open_keys))
        or (audit.get("verdict") in {"PASS", "PASS WITH NON-BLOCKING NOTES"})
    )

    verdict = audit.get("verdict", "INSUFFICIENT EVIDENCE")
    next_rec = audit.get("next_action_recommendation", "HUMAN_DECISION_REQUIRED")

    if next_rec == "PLATFORM_BLOCKED":
        next_phase = "stop_platform_limit"
    elif next_rec == "HUMAN_DECISION_REQUIRED":
        next_phase = "stop_human_input"
    elif (
        verdict in {"PASS", "PASS WITH NON-BLOCKING NOTES"}
        and not actionable_defects
        and not unmet_criteria
        and bool(verified_passes)
    ):
        next_phase = "stop_complete"
    elif actionable_defects or unmet_criteria:
        next_phase = "remediation"
    elif non_browser_risks or verdict == "INSUFFICIENT EVIDENCE":
        if verdict == "INSUFFICIENT EVIDENCE" and not non_browser_risks:
            next_phase = "stop_human_input"
        else:
            next_phase = "evidence_gathering"
    else:
        next_phase = "stop_human_input"

    if next_phase == "remediation":
        for defect in actionable_defects:
            fid = defect.get("id") or defect.get("root_cause_key") or defect.get("title", "unknown")
            if fid in ledger:
                ledger[fid]["targeted_in_last_iteration"] = True

    return {
        "next_phase": next_phase,
        "actionable_defects": actionable_defects,
        "deferred_out_of_scope": deferred_out_of_scope,
        "non_blocking_notes": non_blocking_notes,
        "unmet_criteria": unmet_criteria,
        "browser_deferred_criteria": browser_deferred_criteria,
        "verified_passes_count": len(verified_passes),
        "newly_resolved_count": len(newly_resolved_open) + len(newly_resolved_risks),
        "open_p0_p1_p2_count": len(current_open_keys),
        "regression_count": regression_count,
        "commit_advanced": commit_advanced,
        "improvement_observed": improvement_observed,
    }


def _evaluate_stagnation(
    state: dict[str, Any],
    triage: dict[str, Any],
    dev_handoff: dict[str, Any],
    iteration: int,
) -> tuple[str | None, str]:
    """Check stagnation and repetition conditions for ``NO_PROGRESS`` termination."""
    if triage["next_phase"] not in {"remediation", "evidence_gathering"}:
        return None, ""

    for root_key, attempts in state["remediation_attempts_by_root_cause"].items():
        still_open = any(
            (d.get("root_cause_key") or d.get("id")) == root_key
            for d in triage["actionable_defects"]
        )
        if still_open and attempts >= MAX_REMEDIATION_ATTEMPTS_PER_ROOT_CAUSE:
            return (
                "NO_PROGRESS",
                f"Root cause '{root_key}' remained unresolved after {attempts} "
                "evidence-based remediation attempts.",
            )

    if iteration > 1 and not triage["improvement_observed"]:
        state["consecutive_no_improvement_cycles"] += 1
    else:
        state["consecutive_no_improvement_cycles"] = 0

    if triage["regression_count"] > 0:
        state["consecutive_regression_cycles"] += 1
    else:
        state["consecutive_regression_cycles"] = 0

    if (
        iteration > 1
        and dev_handoff.get("status") == "INVESTIGATED_NO_CHANGES"
        and triage["actionable_defects"]
    ):
        state["consecutive_disagreement_cycles"] += 1
    else:
        state["consecutive_disagreement_cycles"] = 0

    if state["consecutive_no_improvement_cycles"] >= MAX_NO_IMPROVEMENT_CYCLES:
        return (
            "NO_PROGRESS",
            "Two consecutive development/audit cycles produced no measurable improvement.",
        )
    if state["consecutive_regression_cycles"] >= MAX_REGRESSION_CYCLES:
        return (
            "NO_PROGRESS",
            "Developer introduced unresolved regressions across two consecutive cycles.",
        )
    if state["consecutive_disagreement_cycles"] >= MAX_DISAGREEMENT_CYCLES:
        return (
            "NO_PROGRESS",
            "Developer and auditor disagreed across two consecutive cycles without new commits.",
        )
    return None, ""


def _build_final_report(
    state: dict[str, Any],
    stop_reason: str,
    human_action_required: str,
    state_path: Path,
) -> dict[str, Any]:
    """Assemble the consolidated final report returned for a single task run."""
    latest_audit = (
        state["iterations"][-1]["audit_result"]
        if state["iterations"] and state["iterations"][-1].get("audit_result")
        else None
    )
    criteria_status = (
        latest_audit.get("acceptance_criteria_coverage", [])
        if latest_audit
        else [
            {
                "criterion": c,
                "status": "Unverified",
                "evidence_location": "",
                "notes": "Audit did not complete.",
            }
            for c in state["acceptance_criteria"]
        ]
    )
    verified_checks = latest_audit.get("verified_checks", []) if latest_audit else []
    remaining_risks = latest_audit.get("unverified_risks", []) if latest_audit else []
    audit_limitations = latest_audit.get("audit_limitations", []) if latest_audit else []

    findings_summary = {
        "discovered": list(state["findings_ledger"].values()),
        "resolved_ids": [
            k for k, v in state["findings_ledger"].items() if v.get("status") == "resolved"
        ],
        "reopened_ids": [
            k for k, v in state["findings_ledger"].items() if v.get("status") == "reopened"
        ],
        "deferred_out_of_scope_ids": [
            k
            for k, v in state["findings_ledger"].items()
            if v.get("status") == "deferred_out_of_scope"
        ],
        "open_ids": [
            k
            for k, v in state["findings_ledger"].items()
            if v.get("status") in {"open", "reopened"}
        ],
    }

    scope_disclaimer = ""
    if state["status"] == "COMPLETE":
        scope_disclaimer = (
            "Completion is established strictly relative to the agreed task scope and verified "
            "acceptance criteria on the audited commit; it is not a claim that the entire "
            "Pynumbra software project has no remaining improvements or clinical validation."
        )

    restart_handoff = None
    if state["status"] != "COMPLETE":
        restart_handoff = {
            "resume_run_id": state["run_id"],
            "branch": state["feature_branch"],
            "base_sha": state["base_sha"],
            "latest_sha": state["latest_sha"],
            "next_action": state.get("next_action", "Inspect state_file and resume"),
            "state_file": str(state_path),
        }

    return {
        "final_status": state["status"],
        "scope_disclaimer": scope_disclaimer,
        "task": state["task"],
        "acceptance_criteria_status": criteria_status,
        "repo_root": state["repo_root"],
        "base_branch": state["base_branch"],
        "feature_branch": state["feature_branch"],
        "base_sha": state["base_sha"],
        "final_sha": state["latest_sha"],
        "iterations_count": len(state["iterations"]),
        "iterations_summary": [
            {
                "iteration": it["iteration"],
                "phase": it["phase"],
                "dev_status": it["dev_handoff"].get("status"),
                "head_sha": it["dev_handoff"].get("head_sha"),
                "implementation_summary": it["dev_handoff"].get("implementation_summary"),
                "audit_verdict": (it.get("audit_result") or {}).get("verdict"),
                "measurable_delta": it.get("measurable_delta"),
            }
            for it in state["iterations"]
        ],
        "findings_summary": findings_summary,
        "browser_deferred_criteria": state.get("browser_deferred_criteria", []),
        "independently_verified_checks": verified_checks,
        "remaining_risks_and_limitations": {
            "unverified_risks": remaining_risks,
            "audit_limitations": audit_limitations,
        },
        "stop_reason": stop_reason,
        "human_action_required": human_action_required,
        "git_gate": "No push, merge, or release was performed. Explicit user approval is required.",
        "state_file": str(state_path),
        "restart_handoff": restart_handoff,
    }


async def _run_validation_mode(
    rt: WorkflowRuntime,
    repo_root: Path,
    snap: dict[str, Any],
    allow_dirty: set[str],
) -> dict[str, Any]:
    """Run a non-destructive configuration check without modifying code or branches."""
    rt.phase("Validate Workflow Configuration")
    config_check = inspect_agent_configuration(repo_root)
    disallowed_dirty = find_disallowed_dirty_paths(snap["status_lines"], allow_dirty)

    run_id = f"validate-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    state: dict[str, Any] = {
        "run_id": run_id,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "status": "VALIDATED",
        "mode": "validate_only",
        "task": str(rt.args.get("task", "Non-destructive workflow validation")),
        "acceptance_criteria": normalize_acceptance_criteria(
            rt.args.get("acceptance_criteria"), "Validate workflow wiring safely without edits."
        ),
        "repo_root": str(repo_root),
        "base_branch": snap["branch"],
        "feature_branch": snap["branch"],
        "base_sha": snap["head_sha"],
        "latest_sha": snap["head_sha"],
        "preflight_dirty_lines": snap["status_lines"],
        "disallowed_dirty_lines": disallowed_dirty,
        "config_check": config_check,
        "iterations": [],
        "findings_ledger": {},
    }

    dev_agent = rt.agent(
        prompt=DEVELOPER_STANDING_PROMPT,
        role="Developer (Read-Only Validation)",
        type_name="pynumbra-developer",
        workspace="inherit",
        model=str(rt.args.get("developer_model", DEFAULT_DEVELOPER_MODEL)),
    )
    auditor_agent = rt.agent(
        prompt=AUDITOR_STANDING_PROMPT,
        role="Auditor (Read-Only Validation)",
        type_name="pynumbra-auditor",
        workspace="inherit",
        model=str(rt.args.get("auditor_model", DEFAULT_AUDITOR_MODEL)),
    )

    dev_prompt = (
        "VALIDATION ONLY — DO NOT EDIT, CREATE, STAGE, OR COMMIT ANY FILES.\n"
        "1. Read `AGENTS.md` (first 40 lines) and confirm `.agents/skills/pynumbra-development/"
        "SKILL.md` is readable.\n"
        "2. Use `run_command` to execute `git rev-parse HEAD` and "
        '`.venv/bin/python -c "import pynumbra; print(pynumbra.__file__)"`, confirming branch '
        f"`{snap['branch']}` at `{snap['head_sha']}`, and record the command results in "
        "`verification_commands`.\n"
        "3. Confirm in `implementation_summary` whether `write_file` and `edit_file` are present "
        "in your toolset (without calling them).\n"
        "4. Return `status='VALIDATED_READ_ONLY'`, `changed_files=[]`, "
        "`tests_added_or_modified=[]`."
    )
    audit_prompt = (
        "VALIDATION ONLY — DO NOT EDIT ANY FILES OR RUN FULL TEST SUITES.\n"
        "Verify you can read `.agents/skills/code-assessor/SKILL.md` and "
        "`.agents/skills/code-assessor/references/pynumbra-assessment-profile.md`, and run "
        "`git rev-parse HEAD` to confirm the current SHA. Return `verdict='PASS'`, "
        "`next_action_recommendation='PASS_COMPLETE'`, and describe any missing configuration."
    )

    async def _run_stage(stage: tuple[str, Any, str, dict[str, Any]]) -> dict[str, Any]:
        label, target_agent, prompt, schema = stage
        rt.log(f"Running validation stage: {label}")
        return await target_agent(prompt, schema)

    results = await rt.pipeline(
        [
            ("developer_validation", dev_agent, dev_prompt, DEVELOPER_HANDOFF_SCHEMA),
            ("auditor_validation", auditor_agent, audit_prompt, AUDITOR_REPORT_SCHEMA),
        ],
        _run_stage,
    )
    post_snap = git_snapshot(repo_root)
    tree_preserved = (
        post_snap["head_sha"] == snap["head_sha"]
        and post_snap["branch"] == snap["branch"]
        and post_snap["status_lines"] == snap["status_lines"]
    )
    state["developer_conversation_id"] = dev_agent.conversation_id
    state["auditor_conversation_id"] = auditor_agent.conversation_id
    state["validation_results"] = {
        "developer": results[0],
        "auditor": results[1],
        "working_tree_preserved": tree_preserved,
    }
    state_path = save_run_state(repo_root, state)

    del dev_agent
    del auditor_agent

    dev_has_run_command = any(
        cmd.get("exit_code") == 0 for cmd in results[0].get("verification_commands", [])
    )
    all_config_present = all(config_check.values())
    validated_ok = tree_preserved and dev_has_run_command and all_config_present
    report = {
        "final_status": "VALIDATED" if validated_ok else "HUMAN_INPUT_REQUIRED",
        "repo_root": str(repo_root),
        "branch": post_snap["branch"],
        "head_sha": post_snap["head_sha"],
        "config_check": config_check,
        "preflight_disallowed_dirty_lines": disallowed_dirty,
        "working_tree_preserved": tree_preserved,
        "developer_has_run_command": dev_has_run_command,
        "developer_conversation_id": state["developer_conversation_id"],
        "auditor_conversation_id": state["auditor_conversation_id"],
        "developer_validation_status": results[0].get("status"),
        "developer_verification_commands": results[0].get("verification_commands", []),
        "auditor_validation_verdict": results[1].get("verdict"),
        "state_file": str(state_path),
    }
    rt.log(json.dumps(report, indent=2))
    return report


async def run_single_task(
    rt: WorkflowRuntime,
    *,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one complete autonomous Pynumbra development-audit task loop.

    Parameters
    ----------
    rt : WorkflowRuntime
        Injected workflow primitives and caller arguments.
    overrides : dict[str, Any] | None, optional
        Optional argument overrides supplied by an outer roadmap workflow.

    Returns
    -------
    dict[str, Any]
        Structured final gate report or validation summary.
    """
    if not rt.workspaces:
        raise RuntimeError("No active workspace directory was provided to run_workflow.")

    merged_args = dict(rt.args)
    if overrides:
        merged_args.update(overrides)
    effective_rt = WorkflowRuntime(
        args=merged_args,
        workspaces=rt.workspaces,
        conversation_id=rt.conversation_id,
        step_index=rt.step_index,
        log=rt.log,
        phase=rt.phase,
        agent=rt.agent,
        pipeline=rt.pipeline,
    )

    repo_root = Path(effective_rt.workspaces[0]).resolve()
    ensure_local_state_excluded(repo_root)
    snap = git_snapshot(repo_root)
    allow_dirty = {str(p) for p in merged_args.get("allow_dirty_paths", [])}

    if bool(merged_args.get("validate_only", False)):
        return await _run_validation_mode(effective_rt, repo_root, snap, allow_dirty)

    effective_rt.phase("Preflight & Task Capture")
    resume_run_id = merged_args.get("resume_run_id")
    if resume_run_id:
        state_path = repo_root / STATE_DIR_NAME / str(resume_run_id) / "state.json"
        if not state_path.exists():
            raise RuntimeError(f"Cannot resume: state file not found at {state_path}")
        state: dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8"))
        state["status"] = "RUNNING"
        state["browser_critic_follows"] = bool(
            merged_args.get("browser_critic_follows", state.get("browser_critic_follows", False))
        )
        state["chrome_executable"] = discover_chrome_executable()
        state.setdefault("browser_deferred_criteria", [])
        disallowed = find_disallowed_dirty_paths(snap["status_lines"], allow_dirty)
        if disallowed:
            state["status"] = "HUMAN_INPUT_REQUIRED"
            state["next_action"] = "Clean or stash unrelated working-tree changes before resuming."
            saved = save_run_state(repo_root, state)
            return _build_final_report(
                state,
                "Working tree has uncommitted changes that could contaminate the audit: "
                f"{disallowed}",
                "Inspect and clean/stash unrelated changes, then resume with resume_run_id.",
                saved,
            )
        if snap["branch"] != state["feature_branch"]:
            run_git(repo_root, "checkout", state["feature_branch"])
            snap = git_snapshot(repo_root)
        state["latest_sha"] = snap["head_sha"]
    else:
        task = str(merged_args.get("task", "")).strip()
        if not task:
            raise ValueError("`args['task']` is required unless `resume_run_id` is provided.")
        criteria = normalize_acceptance_criteria(merged_args.get("acceptance_criteria"), task)
        disallowed = find_disallowed_dirty_paths(snap["status_lines"], allow_dirty)
        run_id = str(
            merged_args.get("run_id")
            or f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{slugify(task, 20)}"
        )
        state = {
            "run_id": run_id,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "status": "RUNNING",
            "task": task,
            "acceptance_criteria": criteria,
            "project_context": str(merged_args.get("project_context", "")).strip(),
            "allow_dirty_paths": sorted(allow_dirty),
            "repo_root": snap["repo_root"],
            "base_branch": snap["branch"],
            "feature_branch": snap["branch"],
            "base_sha": snap["head_sha"],
            "latest_sha": snap["head_sha"],
            "developer_conversation_id": None,
            "auditor_conversation_id": None,
            "iterations": [],
            "findings_ledger": {},
            "remediation_attempts_by_root_cause": {},
            "consecutive_no_improvement_cycles": 0,
            "consecutive_regression_cycles": 0,
            "consecutive_disagreement_cycles": 0,
            "browser_critic_follows": bool(merged_args.get("browser_critic_follows", False)),
            "chrome_executable": discover_chrome_executable(),
            "browser_deferred_criteria": [],
            "next_action": "Run initial developer implementation",
        }
        if disallowed:
            state["status"] = "HUMAN_INPUT_REQUIRED"
            state["next_action"] = "Resolve uncommitted working-tree changes and restart."
            saved = save_run_state(repo_root, state)
            return _build_final_report(
                state,
                "Stopped at preflight: unrelated uncommitted changes could contaminate the audit: "
                f"{disallowed}",
                "Commit, stash, or revert the unrelated working-tree changes (or pass "
                "allow_dirty_paths) before running the workflow.",
                saved,
            )

        requested_branch = str(merged_args.get("feature_branch", "")).strip()
        if requested_branch:
            target_branch = requested_branch
        elif snap["branch"] in PROTECTED_BRANCHES:
            target_branch = f"dev-audit/{slugify(task, 28)}-{run_id[:8]}"
        else:
            target_branch = snap["branch"]

        if target_branch != snap["branch"]:
            run_git(repo_root, "checkout", "-b", target_branch)
            snap = git_snapshot(repo_root)
        state["feature_branch"] = target_branch

    state_path = save_run_state(repo_root, state)
    effective_rt.log(
        f"Run {state['run_id']} on branch {state['feature_branch']} "
        f"(base_sha={state['base_sha'][:10]}, latest_sha={state['latest_sha'][:10]})"
    )

    dev_model = str(merged_args.get("developer_model", DEFAULT_DEVELOPER_MODEL))
    auditor_model = str(merged_args.get("auditor_model", DEFAULT_AUDITOR_MODEL))
    auditor_workspace = str(merged_args.get("auditor_workspace", "inherit"))
    if auditor_workspace not in {"inherit", "share"}:
        raise ValueError("`auditor_workspace` must be 'inherit' or 'share'.")

    dev_agent: Any = None
    persistent_auditor: Any = None

    stop_reason = ""
    human_action = ""
    last_triage: dict[str, Any] | None = None
    last_audit: dict[str, Any] | None = None
    if state["iterations"]:
        prev_iter = state["iterations"][-1]
        if prev_iter.get("audit_result") and isinstance(
            prev_iter.get("orchestrator_decision"), dict
        ):
            decision = prev_iter["orchestrator_decision"]
            if "next_phase" in decision:
                last_triage = decision
                last_audit = prev_iter["audit_result"]

    try:
        while True:
            iteration = len(state["iterations"]) + 1
            if iteration == 1 and not state["iterations"]:
                phase_kind = "initial_implementation"
                dev_prompt = _build_initial_dev_prompt(state)
            elif last_triage is not None and last_audit is not None:
                phase_kind = last_triage["next_phase"]
                dev_prompt = _build_remediation_dev_prompt(state, last_triage, last_audit)
            else:
                phase_kind = "remediation"
                dev_prompt = _build_initial_dev_prompt(state)

            effective_rt.phase(f"{state['run_id']} | Iter {iteration}: {phase_kind}")
            prev_head_sha = state["latest_sha"]
            cycle_ctx: dict[str, Any] = {
                "dev_handoff": None,
                "post_dev_snap": None,
                "audit_result": None,
                "pre_audit_halt": None,
            }

            async def _execute_stage(
                stage_name: str,
                _dev_prompt: str = dev_prompt,
                _ctx: dict[str, Any] = cycle_ctx,
                _iteration: int = iteration,
            ) -> str:
                nonlocal dev_agent, persistent_auditor
                if stage_name == "develop":
                    if dev_agent is None:
                        dev_agent = effective_rt.agent(
                            prompt=DEVELOPER_STANDING_PROMPT,
                            role="Pynumbra Developer",
                            type_name="pynumbra-developer",
                            workspace="inherit",
                            model=dev_model,
                        )
                    effective_rt.log("Invoking pynumbra-developer...")
                    _ctx["dev_handoff"] = await dev_agent(_dev_prompt, DEVELOPER_HANDOFF_SCHEMA)
                    state["developer_conversation_id"] = dev_agent.conversation_id
                    return "develop_done"

                if stage_name == "verify_commit":
                    handoff = _ctx["dev_handoff"]
                    post_snap = git_snapshot(repo_root)
                    _ctx["post_dev_snap"] = post_snap
                    dirty_after_dev = find_disallowed_dirty_paths(
                        post_snap["status_lines"], allow_dirty
                    )
                    if handoff["status"] in {"HUMAN_INPUT_REQUIRED", "BLOCKED"}:
                        _ctx["pre_audit_halt"] = handoff["status"]
                        return "halt_before_audit"
                    if post_snap["branch"] != state["feature_branch"]:
                        _ctx["pre_audit_halt"] = "BRANCH_DRIFT"
                        return "halt_before_audit"
                    if dirty_after_dev:
                        _ctx["pre_audit_halt"] = f"DIRTY_AFTER_DEV:{dirty_after_dev}"
                        return "halt_before_audit"
                    ancestor_chk = run_git(
                        repo_root,
                        "merge-base",
                        "--is-ancestor",
                        state["base_sha"],
                        post_snap["head_sha"],
                        check=False,
                    )
                    if ancestor_chk.returncode != 0:
                        _ctx["pre_audit_halt"] = "HISTORY_REWRITTEN"
                        return "halt_before_audit"
                    return "commit_verified"

                if stage_name == "audit":
                    if _ctx["pre_audit_halt"] is not None:
                        return "audit_skipped"
                    post_snap = _ctx["post_dev_snap"]
                    head_sha = post_snap["head_sha"]
                    audit_prompt = _build_auditor_prompt(state, _ctx["dev_handoff"], head_sha)
                    effective_rt.log(f"Invoking pynumbra-auditor on commit {head_sha[:10]}...")
                    if auditor_workspace == "inherit":
                        if persistent_auditor is None:
                            persistent_auditor = effective_rt.agent(
                                prompt=AUDITOR_STANDING_PROMPT,
                                role="Pynumbra Auditor",
                                type_name="pynumbra-auditor",
                                workspace="inherit",
                                model=auditor_model,
                            )
                        audit_res = await persistent_auditor(audit_prompt, AUDITOR_REPORT_SCHEMA)
                        state["auditor_conversation_id"] = persistent_auditor.conversation_id
                    else:
                        ephemeral_auditor = effective_rt.agent(
                            prompt=AUDITOR_STANDING_PROMPT,
                            role=f"Pynumbra Auditor (Iter {_iteration})",
                            type_name="pynumbra-auditor",
                            workspace="share",
                            model=auditor_model,
                        )
                        audit_res = await ephemeral_auditor(audit_prompt, AUDITOR_REPORT_SCHEMA)
                        state["auditor_conversation_id"] = ephemeral_auditor.conversation_id
                        del ephemeral_auditor

                    post_audit_snap = git_snapshot(repo_root)
                    if post_audit_snap["head_sha"] != head_sha or (
                        post_audit_snap["status_lines"] != post_snap["status_lines"]
                    ):
                        _ctx["pre_audit_halt"] = "AUDITOR_MUTATED_WORKSPACE"
                    _ctx["audit_result"] = audit_res
                    return "audit_done"

                raise ValueError(f"Unknown pipeline stage: {stage_name}")

            await effective_rt.pipeline(["develop", "verify_commit", "audit"], _execute_stage)

            dev_handoff = cycle_ctx["dev_handoff"]
            post_snap = cycle_ctx["post_dev_snap"]
            audit_result = cycle_ctx["audit_result"]
            halt_code = cycle_ctx["pre_audit_halt"]

            if post_snap is not None:
                state["latest_sha"] = post_snap["head_sha"]

            if halt_code is not None:
                state["iterations"].append(
                    {
                        "iteration": iteration,
                        "phase": phase_kind,
                        "dev_handoff": dev_handoff,
                        "audit_result": audit_result,
                        "orchestrator_decision": {"halt_code": halt_code},
                        "measurable_delta": {
                            "commit_advanced": state["latest_sha"] != prev_head_sha,
                        },
                    }
                )
                if halt_code == "BLOCKED":
                    if state.get("browser_critic_follows") and is_browser_only_developer_block(
                        dev_handoff, last_triage
                    ):
                        pending_ids = dev_handoff.get("browser_only_pending_criteria") or (
                            extract_browser_only_ids(str(dev_handoff.get("blocker_reason", "")))
                        )
                        existing_deferred = state.setdefault("browser_deferred_criteria", [])
                        for item in pending_ids:
                            item_str = str(item)
                            if item_str and item_str not in existing_deferred:
                                existing_deferred.append(item_str)
                        state["status"] = "BROWSER_VERIFICATION_PENDING"
                        pending_label = ", ".join(str(x) for x in pending_ids) or "browser-only"
                        stop_reason = (
                            f"Only browser-only criteria remain ({pending_label}); "
                            "handing off to browser-enabled critic stage."
                        )
                        human_action = "None — roadmap proceeds to browser critic."
                    else:
                        state["status"] = "RESOURCE_OR_PLATFORM_LIMIT"
                        stop_reason = f"Developer blocked: {dev_handoff.get('blocker_reason', '')}"
                        human_action = "Resolve the platform/environment blocker and resume."
                elif halt_code == "HUMAN_INPUT_REQUIRED":
                    state["status"] = "HUMAN_INPUT_REQUIRED"
                    decisions = dev_handoff.get("decisions_needed", [])
                    detail = decisions or dev_handoff.get("blocker_reason")
                    stop_reason = f"Developer requires human decision: {detail}"
                    human_action = f"Provide decision on: {decisions}"
                else:
                    state["status"] = "HUMAN_INPUT_REQUIRED"
                    stop_reason = f"Git/workspace integrity halt: {halt_code}"
                    human_action = (
                        "Inspect repository state on the feature branch before continuing."
                    )
                state["next_action"] = human_action
                state_path = save_run_state(repo_root, state)
                break

            triage = _triage_audit_result(state, audit_result, state["latest_sha"], prev_head_sha)
            measurable_delta = {
                "commit_advanced": triage["commit_advanced"],
                "open_p0_p1_p2_count": triage["open_p0_p1_p2_count"],
                "newly_resolved_count": triage["newly_resolved_count"],
                "regression_count": triage["regression_count"],
                "improvement_observed": triage["improvement_observed"],
            }
            state["iterations"].append(
                {
                    "iteration": iteration,
                    "phase": phase_kind,
                    "dev_handoff": dev_handoff,
                    "audit_result": audit_result,
                    "orchestrator_decision": triage,
                    "measurable_delta": measurable_delta,
                }
            )

            stagnant_status, stagnant_reason = _evaluate_stagnation(
                state, triage, dev_handoff, iteration
            )
            if stagnant_status is not None:
                state["status"] = stagnant_status
                stop_reason = stagnant_reason
                human_action = (
                    "Review the repeated finding/regression in state_file and decide on the "
                    "correct engineering or scientific fix."
                )
                state["next_action"] = human_action
                state_path = save_run_state(repo_root, state)
                break

            next_phase = triage["next_phase"]
            if next_phase == "stop_complete":
                state["status"] = "COMPLETE"
                stop_reason = (
                    "All acceptance criteria are met, independent verification passed, and no "
                    "unresolved material in-scope defects remain."
                )
                human_action = (
                    "Review final commit and report; approve explicitly if you want to push, "
                    "merge, or release."
                )
                state["next_action"] = human_action
                state_path = save_run_state(repo_root, state)
                break

            if next_phase == "stop_human_input":
                state["status"] = "HUMAN_INPUT_REQUIRED"
                stop_reason = (
                    audit_result.get("human_decision_reason")
                    or "Auditor requires human or scientific judgment before proceeding."
                )
                human_action = stop_reason
                state["next_action"] = human_action
                state_path = save_run_state(repo_root, state)
                break

            if next_phase == "stop_platform_limit":
                state["status"] = "RESOURCE_OR_PLATFORM_LIMIT"
                stop_reason = (
                    audit_result.get("human_decision_reason")
                    or "Auditor reported an environment or platform blocker."
                )
                human_action = "Resolve the platform blocker and resume with resume_run_id."
                state["next_action"] = human_action
                state_path = save_run_state(repo_root, state)
                break

            last_triage = triage
            last_audit = audit_result
            state["next_action"] = (
                f"Proceed to iteration {iteration + 1} ({next_phase}) with prioritized prompt."
            )
            state_path = save_run_state(repo_root, state)
            effective_rt.log(
                f"Iteration {iteration} complete -> verdict={audit_result.get('verdict')}, "
                f"open_p0_p1_p2={triage['open_p0_p1_p2_count']}, next={next_phase}"
            )

    except Exception as exc:
        state["status"] = "RESOURCE_OR_PLATFORM_LIMIT"
        stop_reason = f"Workflow interrupted by runtime/platform error: {exc!r}"
        human_action = (
            "Inspect the error/quota state and resume using `resume_run_id` in `.agent-state/`."
        )
        state["next_action"] = human_action
        state_path = save_run_state(repo_root, state)
    finally:
        if dev_agent is not None:
            del dev_agent
        if persistent_auditor is not None:
            del persistent_auditor

    report = _build_final_report(state, stop_reason, human_action, state_path)
    effective_rt.log(json.dumps(report, indent=2))
    return report
