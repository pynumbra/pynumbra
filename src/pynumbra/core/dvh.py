# SPDX-License-Identifier: Apache-2.0
"""Dose-Volume Histogram (DVH) contracts and analytical calculation.

All dose values are in Gray (``"Gy"``) and volumes are in cubic centimeters
(``"cc"``, where ``1 cc = 1000 mm^3``). Dose and mask images must share identical
3D spatial geometry (shape, coordinate system, and affine within tolerance).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.image import SpatialImage
from pynumbra.errors import ContractViolationError, GeometryError

__all__ = ["DVHResult", "compute_dvh"]


@dataclass(frozen=True, eq=False)
class DVHResult:
    """Cumulative Dose-Volume Histogram summary for a single ROI mask.

    Parameters
    ----------
    roi_name : str
        Structure or region-of-interest name.
    voxel_count : int
        Number of active voxels inside the mask.
    volume_cc : float
        Total masked volume in cubic centimeters (``cm^3``).
    min_gy : float
        Minimum voxel dose in Gy.
    max_gy : float
        Maximum voxel dose in Gy.
    mean_gy : float
        Mean voxel dose in Gy.
    d98_gy : float
        Near-minimum dose (Gy) received by at least 98% of the ROI volume.
    d95_gy : float
        Dose (Gy) received by at least 95% of the ROI volume.
    d50_gy : float
        Median dose (Gy) received by at least 50% of the ROI volume.
    d2_gy : float
        Near-maximum dose (Gy) received by at least 2% of the ROI volume.
    bin_width_gy : float
        Bin width (Gy) used for the cumulative histogram curve.
    dose_bins_gy : numpy.ndarray
        1D float64 array of dose thresholds (Gy) for the cumulative DVH curve.
    volume_fraction : numpy.ndarray
        1D float64 array of relative volume fractions ``[0, 1]`` receiving
        ``>= dose_bins_gy``.
    voxel_doses_gy : numpy.ndarray
        Read-only 1D sorted float64 array of masked voxel doses (Gy) used for
        exact ``dose_at_volume`` and ``volume_at_dose`` queries.
    """

    roi_name: str
    voxel_count: int
    volume_cc: float
    min_gy: float
    max_gy: float
    mean_gy: float
    d98_gy: float
    d95_gy: float
    d50_gy: float
    d2_gy: float
    bin_width_gy: float
    dose_bins_gy: NDArray[np.float64]
    volume_fraction: NDArray[np.float64]
    voxel_doses_gy: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Freeze internal NumPy arrays."""
        for field_name in ("dose_bins_gy", "volume_fraction", "voxel_doses_gy"):
            arr = np.array(getattr(self, field_name), dtype=np.float64, copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, field_name, arr)

    def dose_at_volume(self, volume_percent: float) -> float:
        """Return dose ``D_x`` (Gy) received by at least ``volume_percent``% of the ROI.

        Computed directly from the sorted ROI voxel doses via linear quantile
        interpolation at ``q = 1 - volume_percent / 100``.
        """
        if not isfinite(volume_percent) or volume_percent < 0.0 or volume_percent > 100.0:
            raise ContractViolationError(
                f"volume_percent must be in [0, 100], got {volume_percent}."
            )
        q = 1.0 - (volume_percent / 100.0)
        return float(np.quantile(self.voxel_doses_gy, q))

    def volume_at_dose(self, dose_gy: float, *, relative: bool = True) -> float:
        """Return volume ``V_d`` receiving at least ``dose_gy`` Gy.

        Parameters
        ----------
        dose_gy : float
            Dose threshold in Gy.
        relative : bool, optional
            If ``True`` (default), return volume percentage in ``[0, 100]``.
            If ``False``, return absolute volume in ``cc``.
        """
        if not isfinite(dose_gy):
            raise ContractViolationError(f"dose_gy must be finite, got {dose_gy}.")
        count = int(np.count_nonzero(self.voxel_doses_gy >= dose_gy))
        frac = count / float(self.voxel_count)
        return frac * 100.0 if relative else frac * self.volume_cc

    def to_dict(self) -> dict[str, Any]:
        """Serialize DVH summary metrics (without raw voxel array) to JSON-safe dict."""
        return {
            "roi_name": self.roi_name,
            "dose_unit": "Gy",
            "volume_unit": "cc",
            "voxel_count": self.voxel_count,
            "volume_cc": self.volume_cc,
            "min_gy": self.min_gy,
            "max_gy": self.max_gy,
            "mean_gy": self.mean_gy,
            "d98_gy": self.d98_gy,
            "d95_gy": self.d95_gy,
            "d50_gy": self.d50_gy,
            "d2_gy": self.d2_gy,
            "bin_width_gy": self.bin_width_gy,
            "n_bins": int(self.dose_bins_gy.size),
        }


def compute_dvh(
    dose: SpatialImage,
    mask: SpatialImage,
    *,
    roi_name: str = "ROI",
    bin_width_gy: float = 0.1,
    affine_atol: float = 1e-4,
) -> DVHResult:
    """Compute an analytical cumulative DVH from co-registered dose and boolean mask images.

    Parameters
    ----------
    dose : SpatialImage
        3D dose volume with ``intensity_unit == "Gy"``.
    mask : SpatialImage
        3D boolean mask volume with ``intensity_unit == "mask"`` and identical
        spatial grid to ``dose``.
    roi_name : str, optional
        Structure label attached to the returned :class:`DVHResult`.
    bin_width_gy : float, optional
        Positive dose bin width in Gy for the cumulative curve. Defaults to ``0.1``.
    affine_atol : float, optional
        Absolute tolerance for verifying affine agreement between ``dose`` and ``mask``.

    Returns
    -------
    DVHResult
        Exact DVH statistics and cumulative dose-volume curve.

    Raises
    ------
    ContractViolationError
        If units, mask dtype, ``bin_width_gy``, or non-empty mask invariants fail.
    GeometryError
        If ``dose`` and ``mask`` do not share the same shape, coordinate system,
        or affine matrix within ``affine_atol``.
    """
    if dose.intensity_unit != "Gy":
        raise ContractViolationError(
            f"compute_dvh requires dose.intensity_unit == 'Gy', got {dose.intensity_unit!r}."
        )
    if mask.intensity_unit != "mask" or mask.array.dtype != np.dtype(np.bool_):
        raise ContractViolationError(
            "compute_dvh requires a boolean mask SpatialImage with intensity_unit == 'mask'."
        )
    if not isfinite(bin_width_gy) or bin_width_gy <= 0.0:
        raise ContractViolationError(
            f"bin_width_gy must be positive and finite, got {bin_width_gy}."
        )
    if not roi_name:
        raise ContractViolationError("roi_name must be a non-empty string.")

    d_geom = dose.geometry
    m_geom = mask.geometry
    if d_geom.shape != m_geom.shape:
        raise GeometryError(
            f"Dose shape {d_geom.shape} does not match mask shape {m_geom.shape}; "
            "explicit resampling is required before DVH calculation."
        )
    if d_geom.coordinate_system != m_geom.coordinate_system:
        raise GeometryError(
            f"Dose coordinate system ({d_geom.coordinate_system}) does not match "
            f"mask coordinate system ({m_geom.coordinate_system})."
        )
    if not np.allclose(d_geom.affine, m_geom.affine, atol=affine_atol, rtol=0.0):
        raise GeometryError(
            "Dose and mask affines do not match within tolerance; "
            "refusing DVH calculation on misaligned spatial grids."
        )

    mask_bool = np.asarray(mask.array, dtype=np.bool_)
    voxel_count = int(np.count_nonzero(mask_bool))
    if voxel_count == 0:
        raise ContractViolationError(f"ROI mask '{roi_name}' is empty (0 active voxels).")

    doses = np.sort(np.asarray(dose.array[mask_bool], dtype=np.float64))
    if not np.all(np.isfinite(doses)):
        raise ContractViolationError(
            f"Dose values inside ROI '{roi_name}' contain non-finite data."
        )

    # Voxel volume in cc: |det(A[:3, :3])| mm^3 / 1000.0
    voxel_vol_mm3 = abs(float(np.linalg.det(d_geom.affine[:3, :3])))
    volume_cc = voxel_count * voxel_vol_mm3 / 1000.0

    min_gy = float(doses[0])
    max_gy = float(doses[-1])
    mean_gy = float(np.mean(doses))
    d98_gy = float(np.quantile(doses, 0.02))
    d95_gy = float(np.quantile(doses, 0.05))
    d50_gy = float(np.quantile(doses, 0.50))
    d2_gy = float(np.quantile(doses, 0.98))

    n_steps = max(1, int(np.ceil(max(0.0, max_gy) / bin_width_gy)))
    dose_bins = np.arange(n_steps + 1, dtype=np.float64) * bin_width_gy
    # Cumulative fraction receiving >= bin threshold
    idx_first_ge = np.searchsorted(doses, dose_bins, side="left")
    vol_frac = (voxel_count - idx_first_ge) / float(voxel_count)

    return DVHResult(
        roi_name=roi_name,
        voxel_count=voxel_count,
        volume_cc=volume_cc,
        min_gy=min_gy,
        max_gy=max_gy,
        mean_gy=mean_gy,
        d98_gy=d98_gy,
        d95_gy=d95_gy,
        d50_gy=d50_gy,
        d2_gy=d2_gy,
        bin_width_gy=float(bin_width_gy),
        dose_bins_gy=dose_bins,
        volume_fraction=vol_frac,
        voxel_doses_gy=doses,
    )
