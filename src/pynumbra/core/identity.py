# SPDX-License-Identifier: Apache-2.0
"""Case and specimen identity contracts."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from pynumbra.errors import ContractViolationError

__all__ = ["CaseRef", "sanitize_identifiers"]

_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_PREFIX_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_identifier(name: str, value: str) -> str:
    """Validate a pseudonymous identifier matching the PyNumbra ID pattern."""
    if not _ID_PATTERN.match(value):
        raise ContractViolationError(
            f"{name} must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$; "
            "use pseudonymous identifiers without spaces or sensitive characters."
        )
    return value


def sanitize_identifiers(
    raw_ids: Sequence[str],
    *,
    prefix: str = "ID_",
) -> dict[str, str]:
    """Deterministically map raw strings to valid PyNumbra identifiers, rejecting collisions.

    Parameters
    ----------
    raw_ids : Sequence[str]
        Input identifier strings (duplicates are mapped identically).
    prefix : str, optional
        Fallback prefix used when a sanitized string is empty or starts with a
        non-alphanumeric character. Defaults to ``"ID_"``.

    Returns
    -------
    dict[str, str]
        Mapping from each unique raw string to a validated pseudonymous identifier
        matching ``^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$``.
    """
    if type(prefix) is not str or not _PREFIX_PATTERN.match(prefix):
        raise ContractViolationError(
            "prefix must start with an alphanumeric character and use only [A-Za-z0-9._-]."
        )

    mapping: dict[str, str] = {}
    reverse: dict[str, str] = {}
    for raw in raw_ids:
        raw_s = str(raw)
        if raw_s in mapping:
            continue
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_s.strip()).strip("._-")
        if not cleaned or not cleaned[0].isalnum():
            cleaned = f"{prefix}{cleaned}" if cleaned else f"{prefix}item"
        cleaned = cleaned[:64]
        validate_identifier("sanitized_id", cleaned)
        existing = reverse.get(cleaned)
        if existing is not None and existing != raw_s:
            raise ContractViolationError(
                f"Sanitization collision: both {existing!r} and {raw_s!r} map to {cleaned!r}."
            )
        mapping[raw_s] = cleaned
        reverse[cleaned] = raw_s
    return mapping


@dataclass(frozen=True)
class CaseRef:
    """Pseudonymous reference to a research case, timepoint, and optional lesion.

    All fields must contain pseudonymous study identifiers only. Never supply
    medical record numbers (MRNs), patient names, dates of birth, or raw clinical dates.

    Parameters
    ----------
    case_id : str
        Pseudonymous case identifier matching ``^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$``.
    timepoint : str | None, optional
        Optional pseudonymous timepoint label (e.g., ``"baseline"``, ``"tp01"``).
    lesion_id : str | None, optional
        Optional pseudonymous lesion identifier within the case.
    """

    case_id: str
    timepoint: str | None = None
    lesion_id: str | None = None

    def __post_init__(self) -> None:
        """Validate that all provided identifiers match the pseudonymous ID pattern."""
        validate_identifier("case_id", self.case_id)
        if self.timepoint is not None:
            validate_identifier("timepoint", self.timepoint)
        if self.lesion_id is not None:
            validate_identifier("lesion_id", self.lesion_id)

    def to_dict(self) -> dict[str, str | None]:
        """Serialize the case reference to a JSON-compatible dictionary."""
        return {
            "case_id": self.case_id,
            "timepoint": self.timepoint,
            "lesion_id": self.lesion_id,
        }
