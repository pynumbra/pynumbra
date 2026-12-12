# SPDX-License-Identifier: Apache-2.0
"""Reproducible experiment run manifest and cache-key provenance contract."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pynumbra.artifacts.environment import software_environment
from pynumbra.artifacts.manifest import write_json_atomic
from pynumbra.core.findings import Finding
from pynumbra.core.identity import validate_identifier
from pynumbra.errors import ContractViolationError

__all__ = [
    "RUN_MANIFEST_SCHEMA",
    "RUN_MANIFEST_SCHEMA_VERSION",
    "RunManifest",
    "RunStatus",
    "build_run_manifest",
    "write_run_manifest",
]

RUN_MANIFEST_SCHEMA = "pynumbra.run_manifest"
RUN_MANIFEST_SCHEMA_VERSION = "0.1.0"
RunStatus = Literal["completed", "failed", "empty"]


def _empty_dict() -> dict[str, Any]:
    return {}


@dataclass(frozen=True)
class RunManifest:
    """Deterministic, privacy-conscious manifest for an analysis or evaluation run.

    Links exact data/split digests, model specification, parameters, random seed,
    derived output digests, runtime environment, warnings, and run status so
    failed runs remain distinguishable from valid empty outputs.

    Parameters
    ----------
    run_id : str
        Pseudonymous run identifier matching ``^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$``.
    workflow : str
        Namespaced workflow or method identifier (e.g., ``"evaluation.segmentation"``).
    status : Literal["completed", "failed", "empty"]
        Explicit terminal status of the run.
    seed : int | None
        Random seed used by the run, if stochastic or bootstrapped.
    split_digest : str | None
        Optional SHA-256 digest of the :class:`~pynumbra.core.splits.SplitAssignment`.
    model : Mapping[str, Any] | None
        Optional serialized :class:`~pynumbra.models.contracts.ModelSpec`.
    parameters : Mapping[str, Any]
        JSON-serializable configuration parameters.
    input_digests : Mapping[str, str]
        Content-addressed SHA-256 digests of inputs (never raw paths or PHI).
    outputs : Mapping[str, Any]
        Summary metrics and SHA-256 digests of derived artifacts.
    environment : Mapping[str, Any]
        Runtime software versions captured via :func:`software_environment`.
    findings : tuple[Finding, ...], optional
        Non-fatal findings or caveats raised during execution.
    limitations : tuple[str, ...], optional
        Explicit research-use-only and scientific caveats.
    """

    run_id: str
    workflow: str
    status: RunStatus
    seed: int | None
    split_digest: str | None
    model: Mapping[str, Any] | None
    parameters: Mapping[str, Any] = field(default_factory=_empty_dict)
    input_digests: Mapping[str, str] = field(default_factory=_empty_dict)
    outputs: Mapping[str, Any] = field(default_factory=_empty_dict)
    environment: Mapping[str, Any] = field(default_factory=_empty_dict)
    findings: tuple[Finding, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate run identifier, workflow, status, and normalize immutable fields."""
        validate_identifier("run_id", self.run_id)
        if type(self.workflow) is not str or not self.workflow.strip():
            raise ContractViolationError("RunManifest.workflow must be a non-empty string.")
        if self.status not in ("completed", "failed", "empty"):
            raise ContractViolationError(f"Unsupported RunManifest.status: {self.status!r}.")
        if self.seed is not None and (isinstance(self.seed, bool) or type(self.seed) is not int):
            raise ContractViolationError("RunManifest.seed must be an integer or None.")
        object.__setattr__(self, "findings", tuple(self.findings))
        object.__setattr__(self, "limitations", tuple(self.limitations))

    def cache_key(self) -> str:
        """Compute deterministic SHA-256 cache key over all scientifically relevant inputs."""
        payload = {
            "schema": RUN_MANIFEST_SCHEMA,
            "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
            "workflow": self.workflow,
            "seed": self.seed,
            "split_digest": self.split_digest,
            "model": dict(self.model) if self.model is not None else None,
            "parameters": dict(self.parameters),
            "input_digests": dict(self.input_digests),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the run manifest deterministically without wall-clock timestamps."""
        return {
            "schema": RUN_MANIFEST_SCHEMA,
            "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
            "run_id": self.run_id,
            "workflow": self.workflow,
            "status": self.status,
            "cache_key": self.cache_key(),
            "seed": self.seed,
            "split_digest": self.split_digest,
            "model": dict(self.model) if self.model is not None else None,
            "parameters": dict(self.parameters),
            "input_digests": dict(self.input_digests),
            "outputs": dict(self.outputs),
            "environment": dict(self.environment),
            "findings": [f.to_dict() for f in self.findings],
            "limitations": list(self.limitations),
        }

    def to_json(self) -> str:
        """Serialize the run manifest to canonical, ASCII-safe JSON text."""
        return (
            json.dumps(
                self.to_dict(),
                sort_keys=True,
                indent=2,
                ensure_ascii=True,
                allow_nan=False,
            )
            + "\n"
        )


def build_run_manifest(
    *,
    run_id: str,
    workflow: str,
    status: RunStatus = "completed",
    seed: int | None = None,
    split_digest: str | None = None,
    model: Mapping[str, Any] | None = None,
    parameters: Mapping[str, Any] | None = None,
    input_digests: Mapping[str, str] | None = None,
    outputs: Mapping[str, Any] | None = None,
    findings: Sequence[Finding] = (),
    limitations: Sequence[str] = (
        "Research use only; not a medical device or clinical decision-support tool.",
    ),
) -> RunManifest:
    """Construct a :class:`RunManifest` capturing the current runtime environment."""
    return RunManifest(
        run_id=run_id,
        workflow=workflow,
        status=status,
        seed=seed,
        split_digest=split_digest,
        model=dict(model) if model is not None else None,
        parameters=dict(parameters) if parameters is not None else {},
        input_digests=dict(input_digests) if input_digests is not None else {},
        outputs=dict(outputs) if outputs is not None else {},
        environment=software_environment(),
        findings=tuple(findings),
        limitations=tuple(limitations),
    )


def write_run_manifest(manifest: RunManifest, path: str | Path, *, overwrite: bool = False) -> Path:
    """Atomically write a :class:`RunManifest` as UTF-8 JSON."""
    return write_json_atomic(manifest.to_json(), path, overwrite=overwrite)
