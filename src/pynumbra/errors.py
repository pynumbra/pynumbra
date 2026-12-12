# SPDX-License-Identifier: Apache-2.0
"""Exception hierarchy for PyNumbra."""

from __future__ import annotations

__all__ = [
    "CapabilityError",
    "ContractViolationError",
    "GeometryError",
    "InputError",
    "MissingMetadataError",
    "PyNumbraError",
    "SeriesSelectionError",
    "UnsupportedInputError",
]


class PyNumbraError(Exception):
    """Base exception for all PyNumbra errors."""


class InputError(PyNumbraError):
    """Raised when input files or directories cannot be read or validated."""


class MissingMetadataError(InputError):
    """Raised when required metadata attributes are missing or empty.

    Parameters
    ----------
    attribute : str
        Name or DICOM keyword of the missing metadata attribute.
    n_files : int
        Number of files missing the attribute.
    message : str | None, optional
        Optional human-readable error message.
    """

    def __init__(self, attribute: str, n_files: int = 1, message: str | None = None) -> None:
        self.attribute = attribute
        self.n_files = n_files
        detail = message or f"Missing required metadata '{attribute}' in {n_files} file(s)."
        super().__init__(detail)


class UnsupportedInputError(InputError):
    """Raised when an input is valid in principle but outside the supported subset."""


class CapabilityError(UnsupportedInputError):
    """Raised when a model adapter lacks a capability required by an operation.

    Parameters
    ----------
    capability : str
        Name of the required capability (e.g., ``"activations"``, ``"gradients"``).
    adapter : str
        Adapter identifier that failed capability negotiation.
    message : str | None, optional
        Optional human-readable error message.
    """

    def __init__(self, capability: str, adapter: str, message: str | None = None) -> None:
        self.capability = capability
        self.adapter = adapter
        detail = message or (
            f"Adapter '{adapter}' does not support required capability '{capability}'."
        )
        super().__init__(detail)


class GeometryError(InputError):
    """Raised when spatial metadata are inconsistent, singular, or geometrically invalid."""


class SeriesSelectionError(InputError):
    """Raised when DICOM series selection fails or is ambiguous.

    Parameters
    ----------
    message : str
        Explanation of why series selection failed.
    candidates : tuple[str, ...], optional
        Candidate series keys discovered in the input directory.
    """

    def __init__(self, message: str, candidates: tuple[str, ...] = ()) -> None:
        self.candidates = candidates
        super().__init__(message)


class ContractViolationError(PyNumbraError, ValueError):
    """Raised when a core data contract invariant is violated."""
