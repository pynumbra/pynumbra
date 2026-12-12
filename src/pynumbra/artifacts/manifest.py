# SPDX-License-Identifier: Apache-2.0
"""Reproducible, privacy-conscious case manifest contract and writer."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pynumbra.core.findings import Finding
from pynumbra.core.identity import CaseRef
from pynumbra.errors import InputError

__all__ = [
    "MANIFEST_SCHEMA",
    "MANIFEST_SCHEMA_VERSION",
    "CaseManifest",
    "write_json_atomic",
    "write_manifest",
]

MANIFEST_SCHEMA = "pynumbra.case_manifest"
MANIFEST_SCHEMA_VERSION = "0.1.0"


@dataclass(frozen=True)
class CaseManifest:
    """Reproducible JSON-serializable manifest describing an ingested case artifact.

    Parameters
    ----------
    case : CaseRef | None
        Optional pseudonymous case reference.
    inputs : Mapping[str, Any]
        Content-addressed input summary without patient identifiers or file paths.
    outputs : Mapping[str, Any]
        Summary and cryptographic fingerprints of derived outputs.
    processing : Mapping[str, Any]
        Processing lineage and numerical tolerances applied.
    environment : Mapping[str, Any]
        Runtime software versions and platform summary.
    findings : tuple[Finding, ...], optional
        Non-fatal findings raised during processing.
    limitations : tuple[str, ...], optional
        Explicit scientific, privacy, and research-use-only caveats.
    """

    case: CaseRef | None
    inputs: Mapping[str, Any]
    outputs: Mapping[str, Any]
    processing: Mapping[str, Any]
    environment: Mapping[str, Any]
    findings: tuple[Finding, ...] = ()
    limitations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the manifest to a JSON-compatible dictionary."""
        return {
            "schema": MANIFEST_SCHEMA,
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "case": self.case.to_dict() if self.case is not None else None,
            "inputs": dict(self.inputs),
            "outputs": dict(self.outputs),
            "processing": dict(self.processing),
            "environment": dict(self.environment),
            "findings": [finding.to_dict() for finding in self.findings],
            "limitations": list(self.limitations),
        }

    def to_json(self) -> str:
        """Serialize the manifest to deterministic, ASCII-safe JSON text."""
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


def write_json_atomic(payload: str, path: str | Path, *, overwrite: bool = False) -> Path:
    """Atomically write UTF-8 JSON text to ``path`` using ``os.fsync`` and ``os.replace``."""
    target = Path(path)
    if target.exists():
        if target.is_dir():
            raise InputError(f"Manifest destination is a directory: {target}")
        if not overwrite:
            raise InputError(f"Manifest file already exists (pass overwrite=True): {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def write_manifest(manifest: CaseManifest, path: str | Path, *, overwrite: bool = False) -> Path:
    """Atomically write a :class:`CaseManifest` as UTF-8 JSON.

    Parameters
    ----------
    manifest : CaseManifest
        Manifest instance to serialize.
    path : str | pathlib.Path
        Destination file path.
    overwrite : bool, optional
        Whether to overwrite an existing file. Defaults to ``False``.

    Returns
    -------
    pathlib.Path
        Resolved destination path written.

    Raises
    ------
    InputError
        If ``path`` already exists and ``overwrite`` is ``False``, or if ``path``
        is a directory.
    """
    return write_json_atomic(manifest.to_json(), path, overwrite=overwrite)
