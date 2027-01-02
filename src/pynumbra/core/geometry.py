# SPDX-License-Identifier: Apache-2.0
"""Spatial coordinate geometry contracts.

PyNumbra represents 3D volumetric arrays in ``("slice", "row", "column")``
axis order, where voxel index ``(k, j, i)`` maps to physical world coordinates
in millimeters via a 4x4 homogeneous affine matrix. The canonical physical
coordinate system is DICOM patient LPS (+Left, +Posterior, +Superior).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import acos, ceil, degrees, isfinite
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pynumbra.errors import ContractViolationError

__all__ = [
    "CoordinateSystem",
    "GeometryTolerance",
    "SpatialGeometry",
    "lps_to_ras_points",
]

CoordinateSystem = Literal["LPS", "RAS"]

_LPS_POS_CODES = ("L", "P", "S")
_LPS_NEG_CODES = ("R", "A", "I")
_RAS_POS_CODES = ("R", "A", "S")
_RAS_NEG_CODES = ("L", "P", "I")
_LPS_RAS_FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])


@dataclass(frozen=True)
class GeometryTolerance:
    """Numerical tolerances for validating DICOM and spatial geometry.

    Parameters
    ----------
    position_mm : float, optional
        Maximum allowed slice-position deviation in millimeters from an ideal
        uniformly spaced stack along the slice normal, and minimum separation
        between distinct slices. Defaults to ``0.01`` mm.
    orientation : float, optional
        Maximum allowed deviation in direction-cosine unit lengths, mutual
        orthogonality dot products, and slice-to-slice orientation consistency.
        Defaults to ``1e-4``.
    """

    position_mm: float = 0.01
    orientation: float = 1e-4

    def __post_init__(self) -> None:
        """Validate that tolerances are positive finite floats."""
        if (
            isinstance(self.position_mm, bool)
            or not isfinite(self.position_mm)
            or self.position_mm <= 0.0
        ):
            raise ContractViolationError("position_mm must be a positive finite float.")
        if (
            isinstance(self.orientation, bool)
            or not isfinite(self.orientation)
            or self.orientation <= 0.0
        ):
            raise ContractViolationError("orientation must be a positive finite float.")

    def to_dict(self) -> dict[str, float]:
        """Serialize tolerances to a JSON-compatible dictionary."""
        return {
            "position_mm": float(self.position_mm),
            "orientation": float(self.orientation),
        }


def _validate_point_array(points: ArrayLike, name: str) -> tuple[NDArray[np.float64], bool]:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (3,):
            raise ContractViolationError(f"{name} of shape {arr.shape} must have shape (3,).")
        return arr[np.newaxis, :], True
    if arr.ndim == 2 and arr.shape[1] == 3:
        return arr, False
    raise ContractViolationError(f"{name} must have shape (3,) or (N, 3), got {arr.shape}.")


def lps_to_ras_points(points: ArrayLike) -> NDArray[np.float64]:
    """Convert 3D world coordinates (mm) between DICOM LPS and NIfTI/Slicer RAS.

    The transformation negates the first two coordinates ``(x, y, z) -> (-x, -y, z)``
    and is self-inverse (the same function converts RAS back to LPS).

    Parameters
    ----------
    points : array_like
        Point or array of points with shape ``(3,)`` or ``(N, 3)`` in mm.

    Returns
    -------
    numpy.ndarray
        Float64 array with the same shape in the converted coordinate system (mm).
    """
    arr, is_single = _validate_point_array(points, "points")
    out = arr.copy()
    out[:, 0] = -out[:, 0]
    out[:, 1] = -out[:, 1]
    return out[0] if is_single else out


@dataclass(frozen=True, eq=False)
class SpatialGeometry:
    """Explicit 3D voxel-to-world spatial geometry contract.

    Parameters
    ----------
    shape : tuple[int, int, int]
        Volume shape in ``axes`` order (3 positive integers).
    affine : array_like
        4x4 homogeneous affine matrix mapping ``[a0, a1, a2, 1]^T`` in ``axes``
        index order to world coordinates in millimeters within ``coordinate_system``.
        Column ``n`` corresponds to array axis ``n``.
    axes : tuple[str, str, str], optional
        Ordered names of the 3 array axes. Defaults to ``("slice", "row", "column")``.
    coordinate_system : Literal["LPS", "RAS"], optional
        Physical world coordinate convention in millimeters. Defaults to ``"LPS"``.
    frame_of_reference_uid : str | None, optional
        Optional DICOM Frame of Reference UID linking co-registered objects.
    """

    shape: tuple[int, int, int]
    affine: NDArray[np.float64]
    axes: tuple[str, str, str] = ("slice", "row", "column")
    coordinate_system: CoordinateSystem = "LPS"
    frame_of_reference_uid: str | None = None

    def __post_init__(self) -> None:
        """Validate shape, axis names, coordinate system, and 4x4 affine invariants."""
        if len(self.shape) != 3 or any(type(dim) is not int or dim <= 0 for dim in self.shape):
            raise ContractViolationError(
                f"shape must be a 3-tuple of positive integers, got {self.shape!r}."
            )
        shape_tuple = (int(self.shape[0]), int(self.shape[1]), int(self.shape[2]))
        object.__setattr__(self, "shape", shape_tuple)

        if len(self.axes) != 3 or any(type(a) is not str or not a for a in self.axes):
            raise ContractViolationError(
                f"axes must be a 3-tuple of non-empty strings, got {self.axes!r}."
            )
        if len(set(self.axes)) != 3:
            raise ContractViolationError(f"axes names must be unique, got {self.axes!r}.")
        object.__setattr__(self, "axes", (self.axes[0], self.axes[1], self.axes[2]))

        if self.coordinate_system not in ("LPS", "RAS"):
            raise ContractViolationError(
                f"coordinate_system must be 'LPS' or 'RAS', got {self.coordinate_system!r}."
            )

        aff = np.array(self.affine, dtype=np.float64, copy=True)
        if aff.shape != (4, 4) or not np.all(np.isfinite(aff)):
            raise ContractViolationError(
                f"affine must be a finite (4, 4) matrix, got shape {aff.shape}."
            )
        if not np.allclose(aff[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-12, rtol=0.0):
            raise ContractViolationError(
                f"affine last row must be [0, 0, 0, 1], got {aff[3, :].tolist()}."
            )
        aff[3, :] = [0.0, 0.0, 0.0, 1.0]
        det = float(np.linalg.det(aff[:3, :3]))
        if not isfinite(det) or abs(det) <= 1e-12:
            raise ContractViolationError(
                f"affine 3x3 linear submatrix is singular or near-singular (det={det:.3e})."
            )
        aff.flags.writeable = False
        object.__setattr__(self, "affine", aff)

    @property
    def spacing(self) -> tuple[float, float, float]:
        """Voxel spacing in millimeters along each array axis."""
        linear = self.affine[:3, :3]
        norms = np.linalg.norm(linear, axis=0)
        return (float(norms[0]), float(norms[1]), float(norms[2]))

    @property
    def origin(self) -> NDArray[np.float64]:
        """World coordinates (mm) of voxel index ``(0, 0, 0)``."""
        orig = self.affine[:3, 3].copy()
        orig.flags.writeable = False
        return orig

    @property
    def direction(self) -> NDArray[np.float64]:
        """3x3 matrix whose columns are unit direction vectors for each array axis."""
        norms = np.linalg.norm(self.affine[:3, :3], axis=0)
        dir_mat = (self.affine[:3, :3] / norms).copy()
        dir_mat.flags.writeable = False
        return dir_mat

    @property
    def orientation_codes(self) -> str:
        """Dominant anatomical direction letter for each array axis.

        For ``coordinate_system="LPS"``, positive world axes map to ``L, P, S``
        and negative axes map to ``R, A, I``. For ``"RAS"``, positive axes map
        to ``R, A, S`` and negative axes map to ``L, P, I``.
        """
        if self.coordinate_system == "LPS":
            pos_codes, neg_codes = _LPS_POS_CODES, _LPS_NEG_CODES
        else:
            pos_codes, neg_codes = _RAS_POS_CODES, _RAS_NEG_CODES

        dir_mat = self.direction
        letters: list[str] = []
        for col in range(3):
            vec = dir_mat[:, col]
            dom = int(np.argmax(np.abs(vec)))
            letters.append(pos_codes[dom] if vec[dom] >= 0.0 else neg_codes[dom])
        return "".join(letters)

    @property
    def max_obliquity_deg(self) -> float:
        """Maximum angle (degrees) between any axis direction and its nearest world axis."""
        dir_mat = self.direction
        angles: list[float] = []
        for col in range(3):
            max_cos = float(np.max(np.abs(dir_mat[:, col])))
            clamped = min(1.0, max(-1.0, max_cos))
            angles.append(degrees(acos(clamped)))
        return max(angles)

    def index_to_world(self, indices: ArrayLike) -> NDArray[np.float64]:
        """Map array-order voxel indices ``(a0, a1, a2)`` to world coordinates (mm).

        Parameters
        ----------
        indices : array_like
            Voxel indices with shape ``(3,)`` or ``(N, 3)`` in ``self.axes`` order.

        Returns
        -------
        numpy.ndarray
            Float64 physical coordinates (mm) in ``self.coordinate_system``.
        """
        arr, is_single = _validate_point_array(indices, "indices")
        world = arr @ self.affine[:3, :3].T + self.affine[:3, 3]
        return world[0] if is_single else world

    def world_to_index(self, points: ArrayLike) -> NDArray[np.float64]:
        """Map world coordinates (mm) in ``self.coordinate_system`` to voxel indices.

        Parameters
        ----------
        points : array_like
            World coordinates (mm) with shape ``(3,)`` or ``(N, 3)``.

        Returns
        -------
        numpy.ndarray
            Continuous float64 voxel indices in ``self.axes`` order.
        """
        arr, is_single = _validate_point_array(points, "points")
        shifted = (arr - self.affine[:3, 3]).T
        idx = np.asarray(np.linalg.solve(self.affine[:3, :3], shifted).T, dtype=np.float64)
        return idx[0] if is_single else idx

    def to_coordinate_system(self, target: CoordinateSystem) -> SpatialGeometry:
        """Return an equivalent geometry expressed in ``target`` (``"LPS"`` or ``"RAS"``).

        The voxel array axis order and shape are preserved; only the world-space
        affine is transformed via ``diag(-1, -1, 1, 1) @ affine``.
        """
        if target not in ("LPS", "RAS"):
            raise ContractViolationError(f"target must be 'LPS' or 'RAS', got {target!r}.")
        if target == self.coordinate_system:
            return SpatialGeometry(
                shape=self.shape,
                affine=self.affine.copy(),
                axes=self.axes,
                coordinate_system=self.coordinate_system,
                frame_of_reference_uid=self.frame_of_reference_uid,
            )
        flipped_affine = _LPS_RAS_FLIP @ self.affine
        return SpatialGeometry(
            shape=self.shape,
            affine=flipped_affine,
            axes=self.axes,
            coordinate_system=target,
            frame_of_reference_uid=self.frame_of_reference_uid,
        )

    def with_spacing(
        self,
        spacing_mm: float | Sequence[float],
        *,
        shape_rounding: Literal["round", "ceil"] = "round",
    ) -> SpatialGeometry:
        """Return a target grid preserving world origin, axis cosines, and extent in mm.

        Constructs a new :class:`SpatialGeometry` whose columns retain the unit
        direction vectors of :attr:`direction`, whose voxel ``(0, 0, 0)`` origin
        equals :attr:`origin` in millimeters, and whose axis names, coordinate
        system (``"LPS"`` or ``"RAS"``), and optional ``frame_of_reference_uid``
        match ``self``.

        Parameters
        ----------
        spacing_mm : float | Sequence[float]
            Strictly positive finite target voxel spacing in millimeters. A
            scalar applies isotropically to all three axes; a 3-element sequence
            is interpreted in ``self.axes`` order.
        shape_rounding : Literal["round", "ceil"], optional
            Rule converting continuous extent ``shape[k] * spacing[k] / new_spacing[k]``
            to integer output voxels (minimum ``1`` per axis). ``"ceil"`` subtracts
            a ``1e-12`` floating-point tolerance before ceiling so exact multiples
            do not gain a spurious extra voxel. Defaults to ``"round"``.

        Returns
        -------
        SpatialGeometry
            Target geometry ready for :func:`pynumbra.core.resampling.resample_image`.

        Notes
        -----
        Grid construction is **origin-anchored**: voxel center ``(0, 0, 0)`` stays
        fixed at :attr:`origin` in world millimeters rather than shifting by
        ``0.5 * (new_spacing - old_spacing)`` to align outer voxel faces. When
        upsampling to a finer spacing (``new_spacing < old_spacing``), the final
        target voxel center ``(new_shape[k] - 1)`` can therefore lie slightly past
        the original final voxel center ``(old_shape[k] - 1)`` (still within the
        trailing half-voxel physical extent of the original grid), so downstream
        resampling with a constant fill value may pad those trailing boundary
        voxel centers.
        """
        if shape_rounding not in ("round", "ceil"):
            raise ContractViolationError(
                f"shape_rounding must be 'round' or 'ceil', got {shape_rounding!r}."
            )

        raw_spacing: Any = spacing_mm
        if isinstance(raw_spacing, bool | np.bool_):
            raise ContractViolationError("spacing_mm must be positive finite numeric, not bool.")
        if isinstance(raw_spacing, int | float | np.integer | np.floating):
            val = float(raw_spacing.item() if isinstance(raw_spacing, np.generic) else raw_spacing)
            if not isfinite(val) or val <= 0.0:
                raise ContractViolationError(
                    f"spacing_mm must be finite and strictly positive, got {spacing_mm!r}."
                )
            new_spacing = (val, val, val)
        elif isinstance(raw_spacing, Sequence) and not isinstance(
            raw_spacing, str | bytes | bytearray
        ):
            seq: list[Any] = list(cast(Sequence[Any], raw_spacing))
            if len(seq) != 3:
                raise ContractViolationError(
                    f"spacing_mm sequence must have length 3, got length {len(seq)}."
                )
            parsed: list[float] = []
            for idx, entry in enumerate(seq):
                if isinstance(entry, bool | np.bool_) or not isinstance(
                    entry, int | float | np.integer | np.floating
                ):
                    raise ContractViolationError(
                        f"spacing_mm[{idx}] must be a positive finite number, got {entry!r}."
                    )
                fval = float(entry.item() if isinstance(entry, np.generic) else entry)
                if not isfinite(fval) or fval <= 0.0:
                    raise ContractViolationError(
                        f"spacing_mm[{idx}] must be finite and strictly positive, got {entry!r}."
                    )
                parsed.append(fval)
            new_spacing = (parsed[0], parsed[1], parsed[2])
        else:
            raise ContractViolationError(
                f"spacing_mm must be a positive float or length-3 sequence, got {spacing_mm!r}."
            )

        old_spacing = self.spacing
        dims: list[int] = []
        for axis in range(3):
            raw_dim = (self.shape[axis] * old_spacing[axis]) / new_spacing[axis]
            if shape_rounding == "ceil":
                dims.append(max(1, ceil(raw_dim - 1e-12)))
            else:
                dims.append(max(1, round(raw_dim)))

        dir_mat = self.direction
        new_affine = self.affine.copy()
        for axis in range(3):
            new_affine[:3, axis] = dir_mat[:, axis] * new_spacing[axis]
        new_affine[:3, 3] = self.origin

        return SpatialGeometry(
            shape=(dims[0], dims[1], dims[2]),
            affine=new_affine,
            axes=self.axes,
            coordinate_system=self.coordinate_system,
            frame_of_reference_uid=self.frame_of_reference_uid,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize physical geometry (without UIDs) to a JSON-compatible dictionary."""
        return {
            "shape": list(self.shape),
            "axes": list(self.axes),
            "coordinate_system": self.coordinate_system,
            "units": "mm",
            "spacing_mm": list(self.spacing),
            "origin_mm": [float(v) for v in self.origin],
            "direction": [[float(v) for v in row] for row in self.direction],
            "affine": [[float(v) for v in row] for row in self.affine],
            "orientation_codes": self.orientation_codes,
            "max_obliquity_deg": float(self.max_obliquity_deg),
        }
