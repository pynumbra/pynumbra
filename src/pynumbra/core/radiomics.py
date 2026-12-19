# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy IBSI-aligned 3D radiomics extraction with explicit provenance."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import ContractViolationError, GeometryError, InputError

__all__ = ["RadiomicsResult", "extract_radiomics_features"]

_FEATURE_UNITS: dict[str, str] = {
    "fo_mean": "intensity",
    "fo_std": "intensity",
    "fo_median": "intensity",
    "fo_p10": "intensity",
    "fo_p90": "intensity",
    "fo_iqr": "intensity",
    "fo_skewness": "dimensionless",
    "fo_kurtosis": "dimensionless",
    "fo_entropy": "bits",
    "fo_energy": "intensity^2*mm^3",
    "shape_volume_cc": "cc",
    "shape_surface_area_mm2": "mm^2",
    "shape_sphericity": "dimensionless",
    "shape_surface_to_volume_ratio": "mm^-1",
    "glcm_contrast": "dimensionless",
    "glcm_homogeneity": "dimensionless",
    "glcm_energy": "dimensionless",
    "glcm_correlation": "dimensionless",
}


@dataclass(frozen=True)
class RadiomicsResult:
    """Extracted 3D IBSI-aligned first-order, shape, and GLCM radiomic features."""

    roi_name: str
    voxel_count: int
    bin_width: float
    n_gray_levels: int
    features: dict[str, float]
    units: dict[str, str]
    lineage: tuple[ProcessingStep, ...]

    def to_feature_table(
        self,
        *,
        sample_id: str,
        patient_id: str,
        modality: str = "radiomics",
    ) -> FeatureTable:
        """Convert extracted radiomics into a single-row typed :class:`FeatureTable`."""
        names = tuple(sorted(self.features))
        vals = np.array([[self.features[n] for n in names]], dtype=np.float64)
        units = {n: self.units[n] for n in names if n in self.units}
        return FeatureTable(
            modality=modality,
            sample_ids=(sample_id,),
            patient_ids=(patient_id,),
            feature_names=names,
            values=vals,
            units=units,
            lineage=self.lineage,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize radiomic features and provenance to a JSON-compatible dictionary."""
        return {
            "roi_name": self.roi_name,
            "voxel_count": self.voxel_count,
            "bin_width": self.bin_width,
            "n_gray_levels": self.n_gray_levels,
            "features": dict(sorted(self.features.items())),
            "units": dict(sorted(self.units.items())),
            "lineage": [step.to_dict() for step in self.lineage],
        }


def extract_radiomics_features(
    image: SpatialImage,
    mask: SpatialImage,
    *,
    roi_name: str = "ROI",
    bin_width: float = 25.0,
    max_glcm_levels: int = 64,
    affine_atol: float = 1e-4,
) -> RadiomicsResult:
    """Extract pure-NumPy 3D first-order, voxel-mesh shape, and 3D GLCM features.

    Parameters
    ----------
    image : SpatialImage
        3D scalar volume in ``("slice", "row", "column")`` order (e.g., HU or MR signal).
    mask : SpatialImage
        Co-registered boolean 3D ROI mask with ``intensity_unit == "mask"``.
    roi_name : str, optional
        ROI label recorded in output metadata. Defaults to ``"ROI"``.
    bin_width : float, optional
        Fixed intensity bin width for discretized entropy and GLCM quantization.
        Defaults to ``25.0``.
    max_glcm_levels : int, optional
        Upper cap on GLCM quantization bins (clamped in ``[2, 256]``). Defaults to ``64``.
    affine_atol : float, optional
        Affine matching tolerance in mm. Defaults to ``1e-4``.

    Returns
    -------
    RadiomicsResult
        18 deterministic 3D radiomic features with units and ``ProcessingStep`` lineage.
    """
    if not isinstance(cast(Any, image), SpatialImage) or not isinstance(
        cast(Any, mask), SpatialImage
    ):
        raise ContractViolationError("image and mask must both be SpatialImage instances.")
    if mask.intensity_unit != "mask" or mask.array.dtype != np.dtype(np.bool_):
        raise ContractViolationError(
            "extract_radiomics_features requires a bool SpatialImage with intensity_unit='mask'."
        )
    if not roi_name.strip():
        raise ContractViolationError("roi_name must be a non-empty string.")
    if not math.isfinite(bin_width) or bin_width <= 0.0:
        raise ContractViolationError(f"bin_width must be finite and > 0, got {bin_width}.")
    if type(max_glcm_levels) is bool or max_glcm_levels < 2 or max_glcm_levels > 256:
        raise ContractViolationError(
            f"max_glcm_levels must be an integer in [2, 256], got {max_glcm_levels}."
        )

    ig = image.geometry
    mg = mask.geometry
    if ig.shape != mg.shape or ig.axes != mg.axes:
        raise GeometryError(
            f"image shape/axes {(ig.shape, ig.axes)} do not match mask {(mg.shape, mg.axes)}."
        )
    if ig.coordinate_system != mg.coordinate_system:
        raise GeometryError(
            f"image coordinate_system ({ig.coordinate_system}) does not match "
            f"mask ({mg.coordinate_system})."
        )
    if not np.allclose(ig.affine, mg.affine, atol=affine_atol, rtol=0.0):
        raise GeometryError("image and mask affines do not match within tolerance.")

    m = np.asarray(mask.array, dtype=np.bool_)
    n_vox = int(np.count_nonzero(m))
    if n_vox < 2:
        raise ContractViolationError(
            f"ROI mask {roi_name!r} must contain at least 2 active voxels, got {n_vox}."
        )

    vals = np.asarray(image.array[m], dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise InputError(f"Image values inside ROI {roi_name!r} contain non-finite entries.")

    sz, sy, sx = ig.spacing
    vox_vol_mm3 = sz * sy * sx
    vol_mm3 = n_vox * vox_vol_mm3

    area_z = float(
        np.count_nonzero(m[1:] != m[:-1]) + np.count_nonzero(m[0]) + np.count_nonzero(m[-1])
    ) * (sy * sx)
    area_y = float(
        np.count_nonzero(m[:, 1:] != m[:, :-1])
        + np.count_nonzero(m[:, 0])
        + np.count_nonzero(m[:, -1])
    ) * (sz * sx)
    area_x = float(
        np.count_nonzero(m[:, :, 1:] != m[:, :, :-1])
        + np.count_nonzero(m[:, :, 0])
        + np.count_nonzero(m[:, :, -1])
    ) * (sz * sy)
    surface_area_mm2 = area_z + area_y + area_x
    sphericity = (
        (math.pi ** (1.0 / 3.0)) * ((6.0 * vol_mm3) ** (2.0 / 3.0)) / max(surface_area_mm2, 1e-12)
    )

    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals, ddof=0))
    centered = vals - mean_v
    skew = float(np.mean(centered**3) / (std_v**3)) if std_v > 1e-12 else 0.0
    kurt = float(np.mean(centered**4) / (std_v**4)) if std_v > 1e-12 else 0.0
    p10, median_v, p75, p25, p90 = (
        float(v) for v in np.percentile(vals, [10.0, 50.0, 75.0, 25.0, 90.0])
    )

    lo = float(np.min(vals))
    bins = np.floor((vals - lo) / bin_width).astype(np.int64)
    n_bins = int(np.max(bins)) + 1
    counts = np.bincount(bins, minlength=n_bins).astype(np.float64)
    probs = counts[counts > 0] / np.sum(counts)
    entropy = float(-np.sum(probs * np.log2(probs)))

    coords = np.argwhere(m)
    z0, y0, x0 = coords.min(axis=0)
    z1, y1, x1 = coords.max(axis=0) + 1
    sub_m = m[z0:z1, y0:y1, x0:x1]
    sub_q = np.floor(
        (np.asarray(image.array[z0:z1, y0:y1, x0:x1], dtype=np.float64) - lo) / bin_width
    )
    sub_q = np.clip(np.nan_to_num(sub_q, nan=0.0).astype(np.int64), 0, max(n_bins - 1, 0))

    n_g = min(max(n_bins, 2), max_glcm_levels)
    if n_bins > n_g:
        sub_q = np.clip((sub_q * (n_g - 1)) // max(n_bins - 1, 1), 0, n_g - 1)

    glcm = np.zeros((n_g, n_g), dtype=np.float64)
    for dz, dy, dx in ((0, 0, 1), (0, 1, 0), (1, 0, 0)):
        if sub_m.shape[0] <= dz or sub_m.shape[1] <= dy or sub_m.shape[2] <= dx:
            continue
        sz_s, sz_t = slice(0, sub_m.shape[0] - dz), slice(dz, sub_m.shape[0])
        sy_s, sy_t = slice(0, sub_m.shape[1] - dy), slice(dy, sub_m.shape[1])
        sx_s, sx_t = slice(0, sub_m.shape[2] - dx), slice(dx, sub_m.shape[2])
        valid = sub_m[sz_s, sy_s, sx_s] & sub_m[sz_t, sy_t, sx_t]
        if np.any(valid):
            a = sub_q[sz_s, sy_s, sx_s][valid]
            b = sub_q[sz_t, sy_t, sx_t][valid]
            np.add.at(glcm, (a, b), 1.0)
            np.add.at(glcm, (b, a), 1.0)

    total_pairs = float(np.sum(glcm))
    if total_pairs > 0.0:
        p = glcm / total_pairs
        ii, jj = np.meshgrid(np.arange(n_g), np.arange(n_g), indexing="ij")
        glcm_contrast = float(np.sum(p * (ii - jj) ** 2))
        glcm_homogeneity = float(np.sum(p / (1.0 + np.abs(ii - jj))))
        glcm_energy = float(np.sum(p**2))
        mu_i = float(np.sum(ii * p))
        sig_i = math.sqrt(max(float(np.sum(((ii - mu_i) ** 2) * p)), 0.0))
        glcm_corr = (
            float(np.sum(((ii - mu_i) * (jj - mu_i)) * p) / (sig_i**2)) if sig_i > 1e-12 else 1.0
        )
    else:
        glcm_contrast = 0.0
        glcm_homogeneity = 1.0
        glcm_energy = 1.0
        glcm_corr = 1.0

    features = {
        "fo_mean": mean_v,
        "fo_std": std_v,
        "fo_median": median_v,
        "fo_p10": p10,
        "fo_p90": p90,
        "fo_iqr": p75 - p25,
        "fo_skewness": skew,
        "fo_kurtosis": kurt,
        "fo_entropy": entropy,
        "fo_energy": float(np.sum(vals**2) * vox_vol_mm3),
        "shape_volume_cc": vol_mm3 / 1000.0,
        "shape_surface_area_mm2": surface_area_mm2,
        "shape_sphericity": float(sphericity),
        "shape_surface_to_volume_ratio": surface_area_mm2 / max(vol_mm3, 1e-12),
        "glcm_contrast": glcm_contrast,
        "glcm_homogeneity": glcm_homogeneity,
        "glcm_energy": glcm_energy,
        "glcm_correlation": glcm_corr,
    }
    units = dict(_FEATURE_UNITS)
    for k in list(units):
        if units[k] == "intensity":
            units[k] = image.intensity_unit
        elif units[k] == "intensity^2*mm^3":
            units[k] = f"({image.intensity_unit})^2*mm^3"

    step = ProcessingStep(
        name="radiomics.extract_3d",
        parameters={
            "roi_name": roi_name,
            "bin_width": float(bin_width),
            "n_gray_levels": n_g,
            "spacing_mm": [float(sz), float(sy), float(sx)],
            "voxel_count": n_vox,
        },
    )
    return RadiomicsResult(
        roi_name=roi_name,
        voxel_count=n_vox,
        bin_width=float(bin_width),
        n_gray_levels=n_g,
        features=features,
        units=units,
        lineage=(*image.lineage, step),
    )
