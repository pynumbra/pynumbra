# SPDX-License-Identifier: Apache-2.0
"""Structured informational and warning findings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = ["Finding", "FindingSeverity"]

FindingSeverity = Literal["info", "warning", "error", "critical"]


@dataclass(frozen=True)
class Finding:
    """Non-fatal diagnostic finding produced during ingestion or validation.

    Parameters
    ----------
    code : str
        Machine-readable snake_case identifier for the finding.
    message : str
        Human-readable summary without sensitive metadata or raw identifiers.
    severity : Literal["info", "warning", "error", "critical"], optional
        Severity level (``"info"``, ``"warning"``, ``"error"``, or ``"critical"``).
        Defaults to ``"warning"``.
    """

    code: str
    message: str
    severity: FindingSeverity = "warning"

    def to_dict(self) -> dict[str, str]:
        """Serialize the finding to a JSON-compatible dictionary."""
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }
