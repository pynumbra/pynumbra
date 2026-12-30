# SPDX-License-Identifier: Apache-2.0
"""Deterministic cryptographic hashing helpers for files and arrays."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["aggregate_sha256", "sha256_array", "sha256_file"]

_CHUNK_SIZE = 1024 * 1024


def sha256_file(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file using chunked reads.

    Parameters
    ----------
    path : str | pathlib.Path
        Path to the input file.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest.
    """
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_array(array: ArrayLike) -> str:
    """Compute a canonical SHA-256 hex digest for a numeric NumPy array.

    The digest commits to the canonical little-endian dtype string, array shape,
    and C-contiguous little-endian byte representation.

    Parameters
    ----------
    array : array_like
        Numeric array to hash.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest.
    """
    arr = np.asarray(array)
    le_dtype = arr.dtype.newbyteorder("<")
    canonical = np.ascontiguousarray(arr, dtype=le_dtype)
    shape_str = ",".join(str(dim) for dim in canonical.shape)

    hasher = hashlib.sha256()
    hasher.update(b"pynumbra-array-v1\0")
    hasher.update(f"{le_dtype.str}\0{shape_str}\0".encode("ascii"))
    if canonical.nbytes > 0:
        # NumPy ndarray implements the C buffer protocol; Python 3.11 stubs omit __buffer__.
        hasher.update(memoryview(cast(Any, canonical)).cast("B"))
    return hasher.hexdigest()


def aggregate_sha256(digests: Iterable[str]) -> str:
    """Compute an order-independent aggregate SHA-256 digest over hex digests.

    Parameters
    ----------
    digests : Iterable[str]
        Collection of individual hex digests.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest of the sorted newline-delimited list.
    """
    payload = "\n".join(sorted(digests)) + "\n"
    return hashlib.sha256(payload.encode("ascii")).hexdigest()
