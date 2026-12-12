# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pynumbra.artifacts import (
    RUN_MANIFEST_SCHEMA,
    RUN_MANIFEST_SCHEMA_VERSION,
    build_run_manifest,
    write_run_manifest,
)
from pynumbra.core import Finding
from pynumbra.errors import ContractViolationError, InputError


def test_run_manifest_determinism_cache_key_and_atomic_write(tmp_path: Path) -> None:
    m1 = build_run_manifest(
        run_id="run_001",
        workflow="evaluation.segmentation",
        status="completed",
        seed=42,
        split_digest="a" * 64,
        model={"name": "unet3d", "adapter": "pytorch"},
        parameters={"tolerance_mm": 2.0, "n_bootstrap": 500},
        input_digests={"cohort": "b" * 64},
        outputs={"mean_dice": 0.87},
        findings=(Finding(code="info_note", severity="info", message="Nominal run."),),
    )
    m2 = build_run_manifest(
        run_id="run_001",
        workflow="evaluation.segmentation",
        status="completed",
        seed=42,
        split_digest="a" * 64,
        model={"name": "unet3d", "adapter": "pytorch"},
        parameters={"n_bootstrap": 500, "tolerance_mm": 2.0},
        input_digests={"cohort": "b" * 64},
        outputs={"mean_dice": 0.91},  # Outputs do not alter input cache_key
    )
    m_diff_seed = build_run_manifest(
        run_id="run_001",
        workflow="evaluation.segmentation",
        status="failed",
        seed=7,
        split_digest="a" * 64,
        model={"name": "unet3d", "adapter": "pytorch"},
        parameters={"tolerance_mm": 2.0, "n_bootstrap": 500},
        input_digests={"cohort": "b" * 64},
        outputs={},
    )

    assert m1.cache_key() == m2.cache_key()
    assert m1.cache_key() != m_diff_seed.cache_key()
    assert m1.to_dict()["schema"] == RUN_MANIFEST_SCHEMA
    assert m1.to_dict()["schema_version"] == RUN_MANIFEST_SCHEMA_VERSION
    assert m_diff_seed.to_dict()["status"] == "failed"

    out_path = tmp_path / "run.manifest.json"
    write_run_manifest(m1, out_path)
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed["run_id"] == "run_001"
    assert parsed["cache_key"] == m1.cache_key()
    assert parsed["outputs"]["mean_dice"] == pytest.approx(0.87)

    with pytest.raises(InputError, match="already exists"):
        write_run_manifest(m1, out_path)
    write_run_manifest(m2, out_path, overwrite=True)
    assert json.loads(out_path.read_text(encoding="utf-8"))["outputs"][
        "mean_dice"
    ] == pytest.approx(0.91)


def test_run_manifest_rejections() -> None:
    with pytest.raises(ContractViolationError, match="run_id"):
        build_run_manifest(run_id="invalid space", workflow="x")
    with pytest.raises(ContractViolationError, match="workflow"):
        build_run_manifest(run_id="run_1", workflow="  ")
    with pytest.raises(ContractViolationError, match="status"):
        build_run_manifest(run_id="run_1", workflow="x", status="unknown")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="seed"):
        build_run_manifest(run_id="run_1", workflow="x", seed=True)  # type: ignore[arg-type]
    m_nan = build_run_manifest(run_id="run_nan", workflow="x", outputs={"bad": float("nan")})
    with pytest.raises(ValueError, match="Out of range float values"):
        m_nan.to_json()
