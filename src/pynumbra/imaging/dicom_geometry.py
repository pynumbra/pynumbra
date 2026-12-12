# SPDX-License-Identifier: Apache-2.0
"""Pure NumPy DICOM slice orientation, ordering, and affine construction."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pynumbra.core.geometry import GeometryTolerance
from pynumbra.errors import GeometryError

__all__ = [
    "slice_normal",
    "sort_and_validate_positions",
    "stack_affine",
    "validate_orientation",
]


def validate_orientation(
    iop: Sequence[float] | ArrayLike,
    tolerance: GeometryTolerance,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate DICOM ImageOrientationPatient and return ``(row_dir, col_dir)``.

    Parameters
    ----------
    iop : Sequence[float] | array_like
        6-element DICOM ``ImageOrientationPatient`` ``[Xx, Xy, Xz, Yx, Yy, Yz]``.
        ``X`` is the row direction (increasing column index ``i``) and ``Y`` is
        the column direction (increasing row index ``j``).
    tolerance : GeometryTolerance
        Tolerance for unit-length and orthogonality checks.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Exact ``(X, Y)`` float64 direction vectors without silent renormalization.

    Raises
    ------
    GeometryError
        If ``iop`` does not contain 6 finite elements or fails unit-length /
        orthogonality checks.
    """
    arr = np.asarray(iop, dtype=np.float64)
    if arr.shape != (6,) or not np.all(np.isfinite(arr)):
        raise GeometryError(
            f"ImageOrientationPatient must have 6 finite values, got shape {arr.shape}."
        )

    row_dir = arr[:3].copy()
    col_dir = arr[3:6].copy()

    norm_x = float(np.linalg.norm(row_dir))
    norm_y = float(np.linalg.norm(col_dir))
    dot_xy = float(np.dot(row_dir, col_dir))

    if (
        abs(norm_x - 1.0) > tolerance.orientation
        or abs(norm_y - 1.0) > tolerance.orientation
        or abs(dot_xy) > tolerance.orientation
    ):
        raise GeometryError(
            "ImageOrientationPatient vectors are not orthonormal within tolerance "
            f"(|X|={norm_x:.6g}, |Y|={norm_y:.6g}, X.Y={dot_xy:.6g}, "
            f"tol={tolerance.orientation:.2e})."
        )
    return row_dir, col_dir


def slice_normal(row_dir: NDArray[np.float64], col_dir: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute the right-handed slice normal ``X x Y``."""
    return np.cross(row_dir, col_dir)


def sort_and_validate_positions(
    ipps: ArrayLike,
    normal: NDArray[np.float64],
    tolerance: GeometryTolerance,
) -> tuple[NDArray[np.intp], float, float]:
    """Sort slices along ``normal`` and validate uniform collinear spacing.

    Parameters
    ----------
    ipps : array_like
        ``(N, 3)`` array of ``ImagePositionPatient`` vectors in mm (LPS).
    normal : numpy.ndarray
        Unit slice normal vector ``X x Y``.
    tolerance : GeometryTolerance
        Positional tolerance in mm.

    Returns
    -------
    tuple[numpy.ndarray, float, float]
        ``(order, slice_spacing_mm, max_deviation_mm)`` where ``order`` sorts
        slices in ascending projection along ``normal``.

    Raises
    ------
    GeometryError
        If fewer than 2 slices are provided, duplicate slice positions exist,
        spacing is irregular (e.g., missing interior slice), or slice origins are
        non-collinear (e.g., gantry tilt shear).
    """
    arr = np.asarray(ipps, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or not np.all(np.isfinite(arr)):
        raise GeometryError("ImagePositionPatient array must have finite shape (N, 3).")
    n_slices = arr.shape[0]
    if n_slices < 2:
        raise GeometryError(
            "At least two slices are required to determine slice spacing from geometry."
        )

    proj = arr @ normal
    order = np.argsort(proj, kind="stable")
    sorted_proj = proj[order]
    sorted_ipps = arr[order]

    diffs = np.diff(sorted_proj)
    min_diff = float(np.min(diffs))
    if min_diff <= tolerance.position_mm:
        raise GeometryError(
            "Duplicate or overlapping slice positions detected along the slice normal "
            f"(minimum spacing {min_diff:.4f} mm <= {tolerance.position_mm} mm; "
            "multi-phase, 4D, or repeated acquisitions are unsupported)."
        )

    spacing = float((sorted_proj[-1] - sorted_proj[0]) / (n_slices - 1))
    expected_proj = sorted_proj[0] + np.arange(n_slices, dtype=np.float64) * spacing
    max_dev = float(np.max(np.abs(sorted_proj - expected_proj)))
    if max_dev > tolerance.position_mm:
        raise GeometryError(
            "Irregular slice spacing or missing interior slice(s) detected "
            f"(mean step {spacing:.4f} mm, max deviation {max_dev:.4f} mm > "
            f"{tolerance.position_mm} mm)."
        )

    n_hat = normal / np.linalg.norm(normal)
    deltas = sorted_ipps - sorted_ipps[0]
    along_normal = deltas @ n_hat
    perp = deltas - np.outer(along_normal, n_hat)
    max_perp = float(np.max(np.linalg.norm(perp, axis=1)))
    if max_perp > tolerance.position_mm:
        raise GeometryError(
            "Non-collinear slice stack detected (for example, gantry tilt shear); "
            f"perpendicular offset {max_perp:.4f} mm > {tolerance.position_mm} mm "
            "is unsupported without explicit resampling."
        )

    return order, spacing, max_dev


def stack_affine(
    row_dir: NDArray[np.float64],
    col_dir: NDArray[np.float64],
    pixel_spacing_rc: tuple[float, float],
    first_ipp: NDArray[np.float64],
    slice_spacing: float,
    normal: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Construct the 4x4 ``("slice", "row", "column")`` voxel-to-LPS affine (mm).

    Note that in ``("slice", "row", "column")`` array order, the 3x3 linear matrix
    columns are ``[slice_spacing * normal, row_spacing * col_dir, col_spacing * row_dir]``,
    which has negative determinant (left-handed) because ``normal = row_dir x col_dir``.
    """
    affine = np.eye(4, dtype=np.float64)
    affine[:3, 0] = slice_spacing * normal
    affine[:3, 1] = float(pixel_spacing_rc[0]) * col_dir
    affine[:3, 2] = float(pixel_spacing_rc[1]) * row_dir
    affine[:3, 3] = np.asarray(first_ipp, dtype=np.float64)
    return affine
