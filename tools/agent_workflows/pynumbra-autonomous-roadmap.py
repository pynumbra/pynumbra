# SPDX-License-Identifier: Apache-2.0
"""Iterative guidance-driven Pynumbra autonomous roadmap dynamic workflow.

Accepts high-level goals (``north_star``) and starting guidance artifacts
(Notion exports, architecture HTML, chat transcripts, screenshots, or zip
archives), iteratively selects one bounded milestone via a persistent read-only
planner agent, executes each milestone through the sequential
``pynumbra-developer`` <-> ``pynumbra-auditor`` verification gate, tracks
cross-milestone state in ``.agent-state/``, and stops cleanly when goals are
met, stagnation occurs, or human judgment is required.

Nothing in this workflow automatically pushes, merges, or releases changes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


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
   - Previously completed milestones, open/deferred findings, and seed findings.
3. Choose AT MOST ONE bounded, coherent, high-value milestone per turn that
   meaningfully advances `north_star` without speculative scope expansion:
   - Priority 1: Confirmed correctness, scientific integrity, privacy, or UI/data
     fidelity defects (e.g., visible in screenshots, seed findings, or tests).
   - Priority 2: Concrete vertical slices linking existing contracts to real
     public datasets, model adapters, or documented `ROADMAP.md` capabilities.
   - Priority 3: End-to-end verification, documentation/ADR alignment, or
     reproducibility hardening on active subsystems.
4. Provide explicit, testable `acceptance_criteria` so the downstream developer
   and independent `pynumbra-auditor` can verify every criterion objectively.
   Include `AGENTS.md` and relevant `docs/adr/` references in `project_context`.
5. If no justified in-scope milestone remains under `north_star`, return
   `decision="ROADMAP_COMPLETE"`. If a critical scientific, architectural, or
   product tradeoff cannot be resolved from the repo and guidance files, return
   `decision="HUMAN_DECISION_REQUIRED"` and explain why in `reason`.
6. Never repeat a `milestone_id` or task already listed in `completed_milestones`
   or `attempted_milestone_ids`. Always conclude by calling `finish`.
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


def _build_planner_prompt(state: dict[str, Any], duplicate_warning: str = "") -> str:
    """Build the next-milestone planning prompt from current roadmap state."""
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
    warn_block = f"\nWARNING (must resolve): {duplicate_warning}\n" if duplicate_warning else ""
    return (
        "Select the next single bounded Pynumbra milestone (or stop if complete/blocked).\n\n"
        f"Repository root: {state['repo_root']}\n"
        f"Feature branch: {state['feature_branch']}\n"
        f"Roadmap baseline SHA: {state['roadmap_base_sha']}\n"
        f"Current HEAD SHA: {state['latest_sha']}\n"
        f"{warn_block}\n"
        f"User North Star / Priority Guidance:\n{state['north_star']}\n\n"
        f"Guidance files to inspect (markdown, HTML, JSON, screenshots):\n{guidance_block}\n\n"
        f"Initial seed findings / known issues:\n{seeds_block}\n\n"
        f"Previously attempted/completed milestones:\n{json.dumps(completed_summary, indent=2)}\n\n"
        f"Already used milestone IDs (do NOT reuse): {state['attempted_milestone_ids']}\n\n"
        "Inspect the current repo state and guidance files directly (read screenshots with "
        "`read_file` if image files are listed) before deciding. Return your decision via `finish`."
    )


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
        post_snap = engine.git_snapshot(repo_root)
        tree_ok = (
            post_snap["head_sha"] == snap["head_sha"]
            and post_snap["branch"] == snap["branch"]
            and post_snap["status_lines"] == snap["status_lines"]
        )
        ok = (
            engine_report.get("final_status") == "VALIDATED"
            and tree_ok
            and not staged["missing_paths"]
        )
        summary = {
            "final_status": "VALIDATED" if ok else "HUMAN_INPUT_REQUIRED",
            "guidance_resolved_count": len(staged["resolved_files"]),
            "missing_guidance_paths": staged["missing_paths"],
            "working_tree_preserved": tree_ok,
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

    planner_agent: Any = None

    stop_reason = ""
    human_action = ""
    duplicate_warning = ""
    should_continue = True

    try:
        if (
            resume_id
            and state["milestones"]
            and state["milestones"][-1].get("final_status") != "COMPLETE"
            and state["milestones"][-1].get("run_id")
        ):
            last_m = state["milestones"][-1]
            rt.phase(
                f"Milestone {last_m['index']} ({last_m['milestone_id']}): "
                "Resume Dev & Independent Audit"
            )
            milestone_report = await engine.run_single_task(
                rt,
                overrides={
                    "resume_run_id": last_m["run_id"],
                    "allow_dirty_paths": state["allow_dirty_paths"],
                    "validate_only": False,
                },
            )
            post_m_snap = engine.git_snapshot(repo_root)
            state["latest_sha"] = post_m_snap["head_sha"]
            findings = milestone_report.get("findings_summary", {})
            last_m.update(
                {
                    "final_status": milestone_report.get("final_status"),
                    "base_sha": milestone_report.get("base_sha"),
                    "final_sha": milestone_report.get("final_sha"),
                    "iterations_count": milestone_report.get("iterations_count"),
                    "open_findings": findings.get("open_ids", []),
                    "resolved_findings": findings.get("resolved_ids", []),
                    "deferred_out_of_scope": findings.get("deferred_out_of_scope_ids", []),
                    "stop_reason": milestone_report.get("stop_reason"),
                    "state_file": milestone_report.get("state_file"),
                }
            )
            state_path = _save_roadmap_state(engine, repo_root, state)

            m_status = milestone_report.get("final_status")
            if m_status != "COMPLETE" and stop_on_failure:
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
                _planner: Any = planner_agent,
            ) -> dict[str, Any]:
                return await _planner(
                    _build_planner_prompt(state, _warn),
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
                    "validate_only": False,
                    "resume_run_id": None,
                },
            )

            post_m_snap = engine.git_snapshot(repo_root)
            state["latest_sha"] = post_m_snap["head_sha"]
            findings = milestone_report.get("findings_summary", {})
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
                    "stop_reason": milestone_report.get("stop_reason"),
                    "state_file": milestone_report.get("state_file"),
                }
            )
            state_path = _save_roadmap_state(engine, repo_root, state)

            m_status = milestone_report.get("final_status")
            if m_status != "COMPLETE" and stop_on_failure:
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

    report = _build_roadmap_report(state, stop_reason, human_action, state_path)
    rt.log(json.dumps(report, indent=2))
    return report


await main()  # noqa: F704
