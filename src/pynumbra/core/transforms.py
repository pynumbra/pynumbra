# SPDX-License-Identifier: Apache-2.0
"""Framework-independent 3D physical affine and rigid spatial transforms.

All transforms operate in physical world coordinates (millimeters) within an
explicit coordinate system (``"LPS"`` or ``"RAS"``) and map source (moving)
world points to target (fixed) world points.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, isfinite, radians, sin
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pynumbra.core.geometry import CoordinateSystem
from pynumbra.errors import ContractViolationError, GeometryError

__all__ = ["AffineTransform"]


@dataclass(frozen=True, eq=False)
class AffineTransform:
    """Invertible 4x4 homogeneous transform in physical world space (mm).

    Parameters
    ----------
    matrix : array_like
        Finite 4x4 homogeneous matrix with last row ``[0, 0, 0, 1]`` and
        non-singular 3x3 linear submatrix, mapping source world coordinates
        ``(x, y, z)`` in mm to target world coordinates in mm.
    coordinate_system : Literal["LPS", "RAS"], optional
        World coordinate basis in which ``matrix`` is defined. Defaults to ``"LPS"``.
    name : str, optional
        Descriptive label stored in processing lineage. Defaults to ``"affine"``.
    """

    matrix: NDArray[np.float64]
    coordinate_system: CoordinateSystem = "LPS"
    name: str = "affine"

    def __post_init__(self) -> None:
        """Validate 4x4 homogeneous transform invariants and freeze matrix."""
        if self.coordinate_system not in ("LPS", "RAS"):
            raise ContractViolationError(
                f"coordinate_system must be 'LPS' or 'RAS', got {self.coordinate_system!r}."
            )
        if not self.name:
            raise ContractViolationError("AffineTransform.name must be a non-empty string.")

        mat = np.array(self.matrix, dtype=np.float64, copy=True)
        if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
            raise ContractViolationError(
                f"matrix must be a finite (4, 4) array, got shape {mat.shape}."
            )
        if not np.allclose(mat[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-12, rtol=0.0):
            raise ContractViolationError(
                f"matrix last row must be [0, 0, 0, 1], got {mat[3, :].tolist()}."
            )
        mat[3, :] = [0.0, 0.0, 0.0, 1.0]
        det = float(np.linalg.det(mat[:3, :3]))
        if not isfinite(det) or abs(det) <= 1e-12:
            raise ContractViolationError(
                f"AffineTransform linear submatrix is singular (det={det:.3e})."
            )
        mat.flags.writeable = False
        object.__setattr__(self, "matrix", mat)

    @classmethod
    def identity(cls, *, coordinate_system: CoordinateSystem = "LPS") -> AffineTransform:
        """Return the 4x4 identity transform in ``coordinate_system``."""
        return cls(
            matrix=np.eye(4, dtype=np.float64),
            coordinate_system=coordinate_system,
            name="identity",
        )

    @classmethod
    def translation(
        cls,
        dx_mm: float,
        dy_mm: float,
        dz_mm: float,
        *,
        coordinate_system: CoordinateSystem = "LPS",
    ) -> AffineTransform:
        """Return a pure world-space translation ``(dx, dy, dz)`` in mm."""
        mat = np.eye(4, dtype=np.float64)
        mat[:3, 3] = [float(dx_mm), float(dy_mm), float(dz_mm)]
        return cls(matrix=mat, coordinate_system=coordinate_system, name="translation")

    @classmethod
    def rigid(
        cls,
        *,
        translation_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation_deg_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
        coordinate_system: CoordinateSystem = "LPS",
    ) -> AffineTransform:
        """Return a 6-DOF rigid transform using extrinsic ``Rz @ Ry @ Rx`` Euler angles.

        Parameters
        ----------
        translation_mm : tuple[float, float, float], optional
            Translation ``(tx, ty, tz)`` in mm applied after rotation.
        rotation_deg_xyz : tuple[float, float, float], optional
            Counter-clockwise rotation angles ``(rx, ry, rz)`` in degrees about
            the world ``x``, ``y``, and ``z`` axes, composed as ``Rz @ Ry @ Rx``.
        coordinate_system : Literal["LPS", "RAS"], optional
            Physical coordinate system. Defaults to ``"LPS"``.
        """
        rx, ry, rz = (radians(float(a)) for a in rotation_deg_xyz)
        cx, sx = cos(rx), sin(rx)
        cy, sy = cos(ry), sin(ry)
        cz, sz = cos(rz), sin(rz)

        rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
        rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
        rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rot_z @ rot_y @ rot_x
        mat[:3, 3] = [float(v) for v in translation_mm]
        return cls(matrix=mat, coordinate_system=coordinate_system, name="rigid")

    @property
    def determinant(self) -> float:
        """Determinant of the 3x3 linear submatrix (volume scaling factor)."""
        return float(np.linalg.det(self.matrix[:3, :3]))

    def is_rigid(self, *, atol: float = 1e-6) -> bool:
        """Return ``True`` if the 3x3 linear submatrix is a proper rotation (SO(3))."""
        rot = self.matrix[:3, :3]
        return bool(
            np.allclose(rot.T @ rot, np.eye(3, dtype=np.float64), atol=atol, rtol=0.0)
            and abs(self.determinant - 1.0) <= atol
        )

    def inverse(self) -> AffineTransform:
        """Return the exact analytical inverse transform ``matrix^{-1}``."""
        inv_mat = np.asarray(np.linalg.inv(self.matrix), dtype=np.float64)
        inv_mat[3, :] = [0.0, 0.0, 0.0, 1.0]
        return AffineTransform(
            matrix=inv_mat,
            coordinate_system=self.coordinate_system,
            name=f"inverse({self.name})",
        )

    def compose(self, other: AffineTransform) -> AffineTransform:
        """Return the composed transform applying ``self`` first, then ``other``."""
        if self.coordinate_system != other.coordinate_system:
            raise GeometryError(
                f"Cannot compose transforms in different coordinate systems "
                f"({self.coordinate_system} vs {other.coordinate_system})."
            )
        return AffineTransform(
            matrix=other.matrix @ self.matrix,
            coordinate_system=self.coordinate_system,
            name=f"{other.name}({self.name})",
        )

    def apply_points(self, points: ArrayLike) -> NDArray[np.float64]:
        """Apply this world transform to 3D point(s) of shape ``(3,)`` or ``(N, 3)`` (mm)."""
        arr = np.asarray(points, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape != (3,):
                raise ContractViolationError(f"points of shape {arr.shape} must have shape (3,).")
            return np.asarray(self.matrix[:3, :3] @ arr + self.matrix[:3, 3], dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 3:
            return np.asarray(arr @ self.matrix[:3, :3].T + self.matrix[:3, 3], dtype=np.float64)
        raise ContractViolationError(f"points must have shape (3,) or (N, 3), got {arr.shape}.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize transform metadata to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "coordinate_system": self.coordinate_system,
            "is_rigid": self.is_rigid(),
            "determinant": self.determinant,
            "matrix": [[float(v) for v in row] for row in self.matrix],
        }
