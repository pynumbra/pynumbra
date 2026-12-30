# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy IBSI-aligned 3D radiomics extraction with explicit provenance."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from pynumbra.core.findings import Finding
from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import ContractViolationError, GeometryError, InputError

__all__ = [
    "MultimodalRadiomicsResult",
    "RadiomicsResult",
    "build_radiomics_feature_table",
    "extract_multimodal_radiomics",
    "extract_radiomics_features",
]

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
            pair_counts = np.bincount(a * n_g + b, minlength=n_g * n_g).reshape(n_g, n_g)
            glcm += pair_counts
            glcm += pair_counts.T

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


@dataclass(frozen=True, slots=True)
class MultimodalRadiomicsResult:
    """Single-case deduplicated multi-modal, multi-ROI radiomics bundle.

    Parameters
    ----------
    features : Mapping[str, float]
        Read-only mapping from namespaced feature name to scalar value.
    feature_groups : Mapping[str, tuple[str, ...]]
        Read-only mapping from group key (``family:*``, ``modality:*``, ``roi:*``)
        to ordered feature names.
    modalities : tuple[str, ...]
        Sorted modality names extracted for this case.
    roi_names : tuple[str, ...]
        Sorted ROI names evaluated for this case.
    skipped_rois : tuple[str, ...]
        ROIs skipped because voxel count fell below ``min_voxels``.
    findings : tuple[Finding, ...]
        Non-fatal findings (e.g., ``roi_below_min_voxels``).
    """

    features: Mapping[str, float]
    feature_groups: Mapping[str, tuple[str, ...]]
    modalities: tuple[str, ...]
    roi_names: tuple[str, ...]
    skipped_rois: tuple[str, ...]
    findings: tuple[Finding, ...]

    def __post_init__(self) -> None:
        """Freeze internal feature and group mappings."""
        object.__setattr__(
            self,
            "features",
            MappingProxyType({str(k): float(v) for k, v in self.features.items()}),
        )
        object.__setattr__(
            self,
            "feature_groups",
            MappingProxyType({str(k): tuple(v) for k, v in self.feature_groups.items()}),
        )
        object.__setattr__(self, "modalities", tuple(self.modalities))
        object.__setattr__(self, "roi_names", tuple(self.roi_names))
        object.__setattr__(self, "skipped_rois", tuple(self.skipped_rois))
        object.__setattr__(self, "findings", tuple(self.findings))

    def to_dict(self) -> dict[str, Any]:
        """Serialize multimodal radiomics features and groups to strict JSON."""
        return {
            "features": {
                k: (float(v) if math.isfinite(v) else None)
                for k, v in sorted(self.features.items())
            },
            "feature_groups": {k: list(v) for k, v in sorted(self.feature_groups.items())},
            "modalities": list(self.modalities),
            "roi_names": list(self.roi_names),
            "skipped_rois": list(self.skipped_rois),
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _check_geom_match(
    ref_img: SpatialImage,
    other_img: SpatialImage,
    label: str,
    *,
    affine_atol: float,
) -> None:
    rg = ref_img.geometry
    og = other_img.geometry
    if rg.shape != og.shape or rg.axes != og.axes:
        raise GeometryError(
            f"{label} shape/axes {(og.shape, og.axes)} do not match reference "
            f"{(rg.shape, rg.axes)}."
        )
    if rg.coordinate_system != og.coordinate_system:
        raise GeometryError(
            f"{label} coordinate_system ({og.coordinate_system}) does not match "
            f"reference ({rg.coordinate_system})."
        )
    if not np.allclose(rg.affine, og.affine, atol=affine_atol, rtol=0.0):
        raise GeometryError(
            f"{label} affine does not match reference within {affine_atol} mm tolerance."
        )


def extract_multimodal_radiomics(
    images: Mapping[str, SpatialImage],
    masks: Mapping[str, SpatialImage],
    *,
    bin_width: float = 25.0,
    max_glcm_levels: int = 64,
    min_voxels: int = 10,
    deduplicate_shape: bool = True,
    include_cross_modality_deltas: bool = False,
    affine_atol: float = 1e-4,
) -> MultimodalRadiomicsResult:
    """Extract deduplicated multi-modal, multi-ROI 3D radiomics features.

    When ``deduplicate_shape=True``, mask-only ``shape_*`` features are recorded
    once per ROI as ``{roi}__shape_*`` rather than repeated per modality.

    Parameters
    ----------
    images : Mapping[str, SpatialImage]
        Non-empty mapping from modality name to co-registered 3D scalar volume.
    masks : Mapping[str, SpatialImage]
        Non-empty mapping from ROI name to co-registered boolean mask
        (``intensity_unit == "mask"``).
    bin_width : float, optional
        Fixed intensity bin width forwarded to :func:`extract_radiomics_features`.
        Defaults to ``25.0``.
    max_glcm_levels : int, optional
        GLCM quantization cap forwarded to :func:`extract_radiomics_features`.
        Defaults to ``64``.
    min_voxels : int, optional
        Minimum active voxels required to extract an ROI (smaller ROIs are skipped
        with a ``roi_below_min_voxels`` warning). Defaults to ``10``.
    deduplicate_shape : bool, optional
        Extract mask-only ``shape_*`` features once per ROI when ``True``. Defaults to ``True``.
    include_cross_modality_deltas : bool, optional
        When ``True`` and ``len(images) >= 2``, append pairwise mean differences
        ``xmod__{roi}__{m2}_minus_{m1}_mean``. Defaults to ``False``.
    affine_atol : float, optional
        Affine matching tolerance in mm. Defaults to ``1e-4``.

    Returns
    -------
    MultimodalRadiomicsResult
        Deduplicated features, structured ``feature_groups``, skipped ROIs, and findings.
    """
    if not images:
        raise InputError("images mapping must be non-empty.")
    if not masks:
        raise InputError("masks mapping must be non-empty.")
    if isinstance(min_voxels, bool) or type(min_voxels) is not int or min_voxels < 2:
        raise ContractViolationError(f"min_voxels must be an integer >= 2, got {min_voxels!r}.")

    mod_names = tuple(sorted(str(k) for k in images))
    roi_names = tuple(sorted(str(k) for k in masks))
    ref_img = images[mod_names[0]]
    if not isinstance(cast(Any, ref_img), SpatialImage):
        raise ContractViolationError(f"images[{mod_names[0]!r}] must be a SpatialImage.")
    for mod in mod_names[1:]:
        img = images[mod]
        if not isinstance(cast(Any, img), SpatialImage):
            raise ContractViolationError(f"images[{mod!r}] must be a SpatialImage.")
        _check_geom_match(ref_img, img, f"Modality {mod!r}", affine_atol=affine_atol)
    for roi in roi_names:
        msk = masks[roi]
        if not isinstance(cast(Any, msk), SpatialImage):
            raise ContractViolationError(f"masks[{roi!r}] must be a SpatialImage.")
        if msk.array.dtype != np.dtype(np.bool_) or msk.intensity_unit != "mask":
            raise ContractViolationError(
                f"masks[{roi!r}] must be a boolean SpatialImage with intensity_unit='mask'."
            )
        _check_geom_match(ref_img, msk, f"Mask {roi!r}", affine_atol=affine_atol)

    features: dict[str, float] = {}
    groups: dict[str, list[str]] = {
        "family:shape": [],
        "family:first_order": [],
        "family:glcm": [],
    }
    for mod in mod_names:
        groups[f"modality:{mod}"] = []
    for roi in roi_names:
        groups[f"roi:{roi}"] = []
    if include_cross_modality_deltas and len(mod_names) >= 2:
        groups["family:cross_modality_delta"] = []

    skipped_rois: list[str] = []
    findings: list[Finding] = []

    def _register(
        feat_name: str,
        val: float,
        *,
        family: str,
        modality: str | None,
        roi: str,
    ) -> None:
        features[feat_name] = float(val)
        groups[family].append(feat_name)
        groups[f"roi:{roi}"].append(feat_name)
        if modality is not None:
            groups[f"modality:{modality}"].append(feat_name)

    for roi in roi_names:
        msk_img = masks[roi]
        m_arr = np.asarray(msk_img.array, dtype=np.bool_)
        n_vox = int(np.count_nonzero(m_arr))
        if n_vox < min_voxels:
            skipped_rois.append(roi)
            findings.append(
                Finding(
                    code="roi_below_min_voxels",
                    severity="warning",
                    message=(
                        f"ROI '{roi}' has {n_vox} voxel(s) (< min_voxels={min_voxels}); skipped."
                    ),
                )
            )
            continue

        shape_recorded = False
        mod_means: dict[str, float] = {}
        for mod in mod_names:
            img = images[mod]
            single = extract_radiomics_features(
                img,
                msk_img,
                roi_name=roi,
                bin_width=bin_width,
                max_glcm_levels=max_glcm_levels,
                affine_atol=affine_atol,
            )
            mod_means[mod] = single.features["fo_mean"]
            for fk, fv in sorted(single.features.items()):
                if fk.startswith("shape_"):
                    if deduplicate_shape:
                        if not shape_recorded:
                            _register(
                                f"{roi}__{fk}",
                                fv,
                                family="family:shape",
                                modality=None,
                                roi=roi,
                            )
                    else:
                        _register(
                            f"{mod}__{roi}__{fk}",
                            fv,
                            family="family:shape",
                            modality=mod,
                            roi=roi,
                        )
                elif fk.startswith("fo_"):
                    _register(
                        f"{mod}__{roi}__{fk}",
                        fv,
                        family="family:first_order",
                        modality=mod,
                        roi=roi,
                    )
                else:
                    _register(
                        f"{mod}__{roi}__{fk}",
                        fv,
                        family="family:glcm",
                        modality=mod,
                        roi=roi,
                    )
            shape_recorded = True

        if include_cross_modality_deltas and len(mod_names) >= 2:
            for i in range(len(mod_names)):
                for j in range(i + 1, len(mod_names)):
                    m1, m2 = mod_names[i], mod_names[j]
                    _register(
                        f"xmod__{roi}__{m2}_minus_{m1}_mean",
                        mod_means[m2] - mod_means[m1],
                        family="family:cross_modality_delta",
                        modality=None,
                        roi=roi,
                    )

    non_empty_groups = {k: tuple(v) for k, v in groups.items() if v}
    return MultimodalRadiomicsResult(
        features=features,
        feature_groups=non_empty_groups,
        modalities=mod_names,
        roi_names=roi_names,
        skipped_rois=tuple(skipped_rois),
        findings=tuple(findings),
    )


def build_radiomics_feature_table(
    records: Sequence[tuple[str, str, MultimodalRadiomicsResult]],
    *,
    modality_name: str = "multimodal_radiomics",
) -> tuple[FeatureTable, dict[str, tuple[str, ...]]]:
    """Assemble cohort-level :class:`FeatureTable` and merged ``feature_groups``.

    Aligns the sorted union of feature names across all records, filling skipped
    or absent ROI features explicitly with ``np.nan``.

    Parameters
    ----------
    records : Sequence[tuple[str, str, MultimodalRadiomicsResult]]
        Non-empty sequence of ``(sample_id, patient_id, result)`` tuples.
    modality_name : str, optional
        Modality label attached to the returned :class:`FeatureTable`.
        Defaults to ``"multimodal_radiomics"``.

    Returns
    -------
    tuple[FeatureTable, dict[str, tuple[str, ...]]]
        Pair ``(feature_table, merged_feature_groups)``.
    """
    if not records:
        raise InputError("records must contain at least one radiomics result.")

    sample_ids: list[str] = []
    patient_ids: list[str] = []
    all_features: set[str] = set()
    merged_groups: dict[str, set[str]] = {}
    seen_samples: set[str] = set()

    for sample_id, patient_id, res in records:
        if not isinstance(cast(Any, res), MultimodalRadiomicsResult):
            raise ContractViolationError(
                "All record payloads must be MultimodalRadiomicsResult instances."
            )
        if sample_id in seen_samples:
            raise ContractViolationError(f"Duplicate sample_id {sample_id!r} in radiomics records.")
        seen_samples.add(sample_id)
        sample_ids.append(sample_id)
        patient_ids.append(patient_id)
        all_features.update(res.features.keys())
        for gname, gcols in res.feature_groups.items():
            merged_groups.setdefault(gname, set()).update(gcols)

    feature_names = tuple(sorted(all_features))
    if not feature_names:
        raise InputError("No extracted radiomic features found across input records.")

    values = np.full((len(records), len(feature_names)), np.nan, dtype=np.float64)
    col_idx = {name: idx for idx, name in enumerate(feature_names)}
    for row_idx, (_sid, _pid, res) in enumerate(records):
        for fname, fval in res.features.items():
            values[row_idx, col_idx[fname]] = float(fval)

    table = FeatureTable(
        modality=modality_name,
        sample_ids=tuple(sample_ids),
        patient_ids=tuple(patient_ids),
        feature_names=feature_names,
        values=values,
    )
    groups_out = {k: tuple(sorted(v)) for k, v in sorted(merged_groups.items())}
    return table, groups_out
