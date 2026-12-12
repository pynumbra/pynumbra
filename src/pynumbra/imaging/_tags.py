# SPDX-License-Identifier: Apache-2.0
"""Private typed DICOM tag accessors with explicit validation."""

from __future__ import annotations

from math import isfinite
from pathlib import Path
from typing import Any

import pydicom
from pydicom.dataset import Dataset, FileDataset

from pynumbra.errors import InputError, MissingMetadataError


def read_dicom_file(path: Path, *, stop_before_pixels: bool = False) -> FileDataset:
    """Read a DICOM Part-10 file with ``force=False``."""
    return pydicom.dcmread(  # pyright: ignore[reportUnknownMemberType]  # pydicom dcmread PathLike[Unknown]
        path, stop_before_pixels=stop_before_pixels, force=False
    )


def _has_value(ds: Dataset, keyword: str) -> Any:
    if keyword not in ds:
        return None
    elem = ds.data_element(keyword)
    if elem is None or elem.value is None:
        return None
    if isinstance(elem.value, str) and elem.value.strip() == "":
        return None
    if isinstance(elem.value, bytes) and len(elem.value) == 0:
        return None
    return elem.value


def optional_str(ds: Dataset, keyword: str) -> str | None:
    """Return a stripped string tag value, or ``None`` if absent or empty."""
    val = _has_value(ds, keyword)
    if val is None:
        return None
    text = str(val).strip()
    return text or None


def require_str(ds: Dataset, keyword: str) -> str:
    """Return a required non-empty string tag value."""
    val = optional_str(ds, keyword)
    if val is None:
        raise MissingMetadataError(keyword, n_files=1)
    return val


def optional_int(ds: Dataset, keyword: str) -> int | None:
    """Return an integer tag value, or ``None`` if absent or empty."""
    val = _has_value(ds, keyword)
    if val is None:
        return None
    if isinstance(val, bool):
        raise InputError(f"DICOM attribute '{keyword}' must be an integer.")
    try:
        if isinstance(val, float) and not val.is_integer():
            raise ValueError("non-integer float")
        return int(val)
    except (TypeError, ValueError) as exc:
        raise InputError(f"DICOM attribute '{keyword}' could not be parsed as an integer.") from exc


def require_int(ds: Dataset, keyword: str) -> int:
    """Return a required integer tag value."""
    val = optional_int(ds, keyword)
    if val is None:
        raise MissingMetadataError(keyword, n_files=1)
    return val


def optional_float(ds: Dataset, keyword: str) -> float | None:
    """Return a finite float tag value, or ``None`` if absent or empty."""
    val = _has_value(ds, keyword)
    if val is None:
        return None
    if isinstance(val, bool):
        raise InputError(f"DICOM attribute '{keyword}' must be a finite float.")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise InputError(f"DICOM attribute '{keyword}' could not be parsed as a float.") from exc
    if not isfinite(num):
        raise InputError(f"DICOM attribute '{keyword}' must be finite.")
    return num


def require_float(ds: Dataset, keyword: str) -> float:
    """Return a required finite float tag value."""
    val = optional_float(ds, keyword)
    if val is None:
        raise MissingMetadataError(keyword, n_files=1)
    return val


def require_float_seq(ds: Dataset, keyword: str, length: int) -> tuple[float, ...]:
    """Return a required sequence of ``length`` finite floats."""
    val = _has_value(ds, keyword)
    if val is None:
        raise MissingMetadataError(keyword, n_files=1)
    if isinstance(val, str | bytes):
        raise InputError(
            f"DICOM attribute '{keyword}' must be a numeric sequence of length {length}."
        )
    try:
        items = list(val)
    except TypeError as exc:
        raise InputError(
            f"DICOM attribute '{keyword}' must be a numeric sequence of length {length}."
        ) from exc
    if len(items) != length:
        raise InputError(
            f"DICOM attribute '{keyword}' must have {length} elements, got {len(items)}."
        )
    out: list[float] = []
    for item in items:
        try:
            num = float(item)
        except (TypeError, ValueError) as exc:
            raise InputError(
                f"DICOM attribute '{keyword}' contains a non-numeric element."
            ) from exc
        if not isfinite(num):
            raise InputError(f"DICOM attribute '{keyword}' contains a non-finite element.")
        out.append(num)
    return tuple(out)


def optional_transfer_syntax_uid(ds: Dataset) -> str | None:
    """Return TransferSyntaxUID from file_meta as a string, or ``None`` if missing."""
    file_meta = getattr(ds, "file_meta", None)
    if file_meta is None:
        return None
    return optional_str(file_meta, "TransferSyntaxUID")
