# SPDX-License-Identifier: Apache-2.0
"""Single-task autonomous Pynumbra development-audit dynamic workflow.

Delegates execution to ``_pynumbra_engine.py`` in the same directory so the
single-task and iterative-roadmap workflows share identical Git safety checks,
persistent ``.agent-state/`` storage, structured handoffs, and stagnation rules.
"""

from __future__ import annotations

import importlib.util
import sys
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


async def main() -> dict[str, Any]:
    """Run one autonomous Pynumbra development-audit task."""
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
    return await engine.run_single_task(rt)


await main()  # noqa: F704
