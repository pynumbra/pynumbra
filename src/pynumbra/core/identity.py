# SPDX-License-Identifier: Apache-2.0
"""Case and specimen identity contracts."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pynumbra.errors import ContractViolationError

__all__ = ["CaseRef"]

_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_identifier(name: str, value: str) -> str:
    """Validate a pseudonymous identifier matching the PyNumbra ID pattern."""
    if not _ID_PATTERN.match(value):
        raise ContractViolationError(
            f"{name} must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$; "
            "use pseudonymous identifiers without spaces or sensitive characters."
        )
    return value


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
