# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ast
import asyncio
import importlib.util
import re
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_PATH = REPO_ROOT / "tools" / "agent_workflows" / "_pynumbra_engine.py"
ROADMAP_PATH = REPO_ROOT / "tools" / "agent_workflows" / "pynumbra-autonomous-roadmap.py"

M05_LEGACY_BLOCKER_REASON = (
    "Zero actionable code defects remain (triaged_actionable_defects=[]). The sole "
    "remaining unverified acceptance criterion is live browser screenshot inspection for "
    "UI-016 / UR-001 (plus browser DOM flow verification UR-002), which cannot be "
    "executed inside this CLI developer environment because playwright, selenium, "
    "chromium, and google-chrome are not installed."
)


@pytest.fixture(scope="module")
def engine_mod() -> Any:
    spec = importlib.util.spec_from_file_location("_pynumbra_engine_test", ENGINE_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def roadmap_ns() -> dict[str, Any]:
    source = ROADMAP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(ROADMAP_PATH))
    tree.body = [
        node
        for node in tree.body
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Await))
    ]
    code = compile(tree, str(ROADMAP_PATH), "exec")
    ns: dict[str, Any] = {"__name__": "pynumbra_roadmap_test"}
    exec(code, ns)
    return ns


def test_remediation_slugs_do_not_nest(engine_mod: Any) -> None:
    mid = engine_mod.remediation_milestone_id("m04-m04-m03-m03-studio-tabular-multi")
    assert not re.match(r"^m\d+-", mid)
    stage = engine_mod.stage_label_for(5, mid)
    assert stage.startswith("m05-")
    assert len(re.findall(r"(?:^|-)m\d{2}-", stage)) == 1

    # Three generations of chaining never nest prefixes.
    cur_stage = "m03-studio-tabular-multi"
    for idx in (4, 5, 6):
        rem_mid = engine_mod.remediation_milestone_id(cur_stage)
        cur_stage = engine_mod.stage_label_for(idx, rem_mid)
        assert cur_stage.startswith(f"m{idx:02d}-")
        assert len(re.findall(r"(?:^|-)m\d{2}-", cur_stage)) == 1

    assert engine_mod.stage_label_for(1, "m01-studio-u0-honesty") == "m01-studio-u0-honesty"
    assert engine_mod.strip_milestone_prefixes("m01-") == "m01-"
    assert engine_mod.strip_milestone_prefixes("m01-fix") == "fix"


def test_trailing_remediation_chain_depth(engine_mod: Any) -> None:
    planned = {"title": "Add tabular cohort loader"}
    rem_new = {"kind": "critic_remediation", "title": "Fix findings"}
    rem_legacy = {"title": "Remediate 22 critic findings from m03-studio"}

    assert engine_mod.trailing_remediation_chain_depth([planned, rem_new, rem_legacy]) == 2
    assert engine_mod.trailing_remediation_chain_depth([rem_legacy, planned]) == 0
    assert engine_mod.is_critic_remediation_milestone(rem_legacy) is True
    assert engine_mod.is_critic_remediation_milestone(planned) is False


def test_discover_chrome_executable_priority(engine_mod: Any) -> None:
    mac_chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

    # Env var wins over PATH and macOS bundle.
    assert (
        engine_mod.discover_chrome_executable(
            env={"PYNUMBRA_CHROME_PATH": "/custom/chrome"},
            platform="darwin",
            which=lambda _n: "/usr/bin/google-chrome",
            is_file=lambda p: p in {"/custom/chrome", mac_chrome},
        )
        == "/custom/chrome"
    )

    # PATH result wins over macOS bundle when no env var is set.
    assert (
        engine_mod.discover_chrome_executable(
            env={},
            platform="darwin",
            which=lambda n: "/usr/bin/chromium" if n == "chromium" else None,
            is_file=lambda p: p == mac_chrome,
        )
        == "/usr/bin/chromium"
    )

    # On darwin, /Applications Google Chrome bundle is discovered.
    assert (
        engine_mod.discover_chrome_executable(
            env={},
            platform="darwin",
            which=lambda _n: None,
            is_file=lambda p: p == mac_chrome,
        )
        == mac_chrome
    )

    # On linux, macOS bundle is not checked.
    assert (
        engine_mod.discover_chrome_executable(
            env={},
            platform="linux",
            which=lambda _n: None,
            is_file=lambda p: p == mac_chrome,
        )
        is None
    )

    # Returns None when nothing matches.
    assert (
        engine_mod.discover_chrome_executable(
            env={},
            platform="darwin",
            which=lambda _n: None,
            is_file=lambda _p: False,
        )
        is None
    )


def test_triage_defers_browser_only_items_when_browser_critic_follows(engine_mod: Any) -> None:
    # Verify exact auditor schema keys referenced by triage test.
    auditor_props = engine_mod.AUDITOR_REPORT_SCHEMA["properties"]
    assert "verified_checks" in auditor_props
    assert "acceptance_criteria_coverage" in auditor_props
    assert "unverified_risks" in auditor_props

    audit = {
        "verdict": "PASS WITH NON-BLOCKING NOTES",
        "next_action_recommendation": "PASS_COMPLETE",
        "confirmed_defects": [],
        "resolved_finding_ids": [],
        "reopened_finding_ids": [],
        "verified_checks": [{"command": "pytest", "result": "PASS", "evidence": "219 passed"}],
        "acceptance_criteria_coverage": [
            {"criterion": "[U0 UC-022] Blocking works", "status": "Met"},
            {
                "criterion": "[U2 UI-016] At 1280px and 1440px viewports check layout",
                "status": "Unverified",
            },
        ],
        "unverified_risks": [
            {
                "id": "UR-001",
                "title": "No live browser screenshot verification at 1280px/1440px",
                "concern": "Browser tooling absent in CLI environment.",
                "verification_needed": "Inspect screenshots in browser-enabled critic pass.",
                "location": "src/pynumbra/studio/_static/index.html",
            }
        ],
    }

    state_follows = {
        "findings_ledger": {},
        "remediation_attempts_by_root_cause": {},
        "browser_critic_follows": True,
    }
    triage_follows = engine_mod._triage_audit_result(state_follows, audit, "sha2", "sha1")
    assert triage_follows["next_phase"] == "stop_complete"
    assert any("UI-016" in item for item in triage_follows["browser_deferred_criteria"])
    assert "UR-001" in triage_follows["browser_deferred_criteria"]
    assert state_follows["findings_ledger"]["UR-001"]["status"] == "deferred_to_browser_critic"

    state_no_follows = {
        "findings_ledger": {},
        "remediation_attempts_by_root_cause": {},
        "browser_critic_follows": False,
    }
    triage_no_follows = engine_mod._triage_audit_result(state_no_follows, audit, "sha2", "sha1")
    assert triage_no_follows["next_phase"] == "remediation"

    # A Partial UI criterion still forces remediation even when browser critic follows.
    audit_partial = {
        **audit,
        "acceptance_criteria_coverage": [
            {"criterion": "[U2 UI-016] At 1280px viewports check layout", "status": "Partial"}
        ],
    }
    state_partial = {
        "findings_ledger": {},
        "remediation_attempts_by_root_cause": {},
        "browser_critic_follows": True,
    }
    triage_partial = engine_mod._triage_audit_result(state_partial, audit_partial, "sha2", "sha1")
    assert triage_partial["next_phase"] == "remediation"


def test_browser_only_developer_block_and_legacy_milestone(engine_mod: Any) -> None:
    assert engine_mod.is_browser_only_developer_block(
        {
            "status": "BLOCKED",
            "browser_only_pending_criteria": ["UI-016"],
            "blocker_reason": "no chrome",
        },
        {"actionable_defects": []},
    )
    assert not engine_mod.is_browser_only_developer_block(
        {
            "status": "BLOCKED",
            "browser_only_pending_criteria": ["UI-016"],
            "blocker_reason": "no chrome",
        },
        {"actionable_defects": [{"id": "CA-001"}]},
    )
    assert engine_mod.is_browser_only_developer_block(
        {
            "status": "BLOCKED",
            "browser_only_pending_criteria": [],
            "blocker_reason": M05_LEGACY_BLOCKER_REASON,
        },
        {"actionable_defects": []},
    )
    assert not engine_mod.is_browser_only_developer_block(
        {
            "status": "BLOCKED",
            "browser_only_pending_criteria": [],
            "blocker_reason": "uv lock network failure",
        },
        {"actionable_defects": []},
    )

    legacy_m05 = {
        "final_status": "RESOURCE_OR_PLATFORM_LIMIT",
        "open_findings": [],
        "stop_reason": f"Developer blocked: {M05_LEGACY_BLOCKER_REASON}",
    }
    assert engine_mod.is_browser_pending_milestone(legacy_m05) is True
    assert engine_mod.extract_browser_only_ids(legacy_m05["stop_reason"]) == [
        "UI-016",
        "UR-001",
        "UR-002",
    ]


def test_run_critic_remediation_pass_enforces_chain_cap(
    engine_mod: Any, roadmap_ns: dict[str, Any], tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_run_single_task(_rt: Any, overrides: dict[str, Any]) -> dict[str, Any]:
        calls.append(overrides)
        return {
            "final_status": "COMPLETE",
            "base_sha": "aaa",
            "final_sha": "bbb",
            "iterations_count": 1,
            "findings_summary": {"open_ids": [], "resolved_ids": ["UC-022"]},
            "browser_deferred_criteria": [],
            "stop_reason": "done",
            "state_file": str(tmp_path / "m.json"),
        }

    fake_engine = types.SimpleNamespace(**vars(engine_mod))
    fake_engine.run_single_task = fake_run_single_task
    fake_engine.git_snapshot = lambda _root: {"head_sha": "bbb"}
    rt = types.SimpleNamespace(log=lambda *_a, **_k: None, phase=lambda *_a, **_k: None)

    state: dict[str, Any] = {
        "roadmap_id": "roadmap-test",
        "status": "RUNNING",
        "feature_branch": "roadmap/test",
        "allow_dirty_paths": [],
        "milestones": [
            {"index": 1, "milestone_id": "rem-a", "kind": "critic_remediation"},
            {"index": 2, "milestone_id": "rem-b", "kind": "critic_remediation"},
        ],
        "attempted_milestone_ids": ["rem-a", "rem-b"],
    }
    critic_sum = {
        "open_findings": [{"id": "UC-022", "severity": "U0", "title": "test"}],
        "design_open_findings": [],
        "report_file": str(tmp_path / "critic.json"),
    }

    capped = asyncio.run(
        roadmap_ns["_run_critic_remediation_pass"](
            rt,
            fake_engine,
            tmp_path,
            state,
            stage_label="m04-m04-m03-studio-tabular",
            critic_summary=critic_sum,
            max_remediation_chains=2,
            browser_critic_follows=True,
        )
    )
    assert capped is not None
    assert capped["final_status"] == "REMEDIATION_CHAIN_LIMIT"
    assert len(calls) == 0

    ran = asyncio.run(
        roadmap_ns["_run_critic_remediation_pass"](
            rt,
            fake_engine,
            tmp_path,
            state,
            stage_label="m04-m04-m03-studio-tabular",
            critic_summary=critic_sum,
            max_remediation_chains=3,
            browser_critic_follows=True,
        )
    )
    assert ran is not None
    assert ran["final_status"] == "COMPLETE"
    assert len(calls) == 1
    assert calls[0]["browser_critic_follows"] is True
    appended = state["milestones"][-1]
    assert appended["kind"] == "critic_remediation"
    assert not re.match(r"^m\d+-", appended["milestone_id"])


def test_post_milestone_critic_cycle_browser_handoff_and_limit(
    engine_mod: Any, roadmap_ns: dict[str, Any], tmp_path: Path
) -> None:
    critic_calls: list[tuple[str, list[str] | None]] = []
    rem_responses = iter(
        [
            {
                "final_status": "BROWSER_VERIFICATION_PENDING",
                "browser_deferred_criteria": ["UI-016"],
                "stop_reason": "deferred",
            },
            {"final_status": "COMPLETE", "browser_deferred_criteria": []},
        ]
    )

    async def fake_critic_stage(
        _rt: Any,
        _eng: Any,
        _root: Path,
        _state: dict[str, Any],
        *,
        stage_label: str,
        pending_browser_criteria: list[str] | None = None,
        **_kwargs: Any,
    ) -> tuple[Any, Any, dict[str, Any], str | None]:
        critic_calls.append((stage_label, pending_browser_criteria))
        return None, None, {"open_findings": [{"id": "UC-1"}], "design_open_findings": []}, None

    async def fake_rem_pass(
        _rt: Any,
        _eng: Any,
        _root: Path,
        state: dict[str, Any],
        **_kwargs: Any,
    ) -> dict[str, Any]:
        resp = next(rem_responses)
        if resp["final_status"] == "BROWSER_VERIFICATION_PENDING":
            state["milestones"].append(
                {
                    "index": 5,
                    "milestone_id": "studio-tabular-fix",
                    "kind": "critic_remediation",
                }
            )
        return resp

    roadmap_ns["_run_user_critic_stage"] = fake_critic_stage
    roadmap_ns["_run_critic_remediation_pass"] = fake_rem_pass
    rt = types.SimpleNamespace(log=lambda *_a, **_k: None, phase=lambda *_a, **_k: None)
    state: dict[str, Any] = {"roadmap_id": "roadmap-test", "status": "RUNNING", "milestones": []}

    result = asyncio.run(
        roadmap_ns["_run_post_milestone_critic_cycle"](
            rt,
            engine_mod,
            tmp_path,
            state,
            stage_label="m04-studio-tabular",
            critic_agent=None,
            design_critic_agent=None,
            critic_model="pro",
            enable_browser_critic=True,
            enable_design_critic=True,
            auto_remediate_critic=True,
            stop_on_failure=True,
            max_remediation_chains=2,
            browser_critic_follows=True,
        )
    )
    assert result["halt"] is False
    assert critic_calls == [
        ("m04-studio-tabular", None),
        ("m05-studio-tabular", ["UI-016"]),
    ]

    # REMEDIATION_CHAIN_LIMIT always halts with HUMAN_INPUT_REQUIRED.
    async def fake_rem_limit(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {
            "final_status": "REMEDIATION_CHAIN_LIMIT",
            "stop_reason": "chain cap hit",
            "human_action_required": "review critic report",
        }

    roadmap_ns["_run_critic_remediation_pass"] = fake_rem_limit
    limited = asyncio.run(
        roadmap_ns["_run_post_milestone_critic_cycle"](
            rt,
            engine_mod,
            tmp_path,
            state,
            stage_label="m05-studio-tabular-fix",
            critic_agent=None,
            design_critic_agent=None,
            critic_model="pro",
            enable_browser_critic=True,
            enable_design_critic=True,
            auto_remediate_critic=True,
            stop_on_failure=False,
            max_remediation_chains=2,
            browser_critic_follows=True,
        )
    )
    assert limited["halt"] is True
    assert limited["status"] == "HUMAN_INPUT_REQUIRED"
    assert limited["stop_reason"] == "chain cap hit"
