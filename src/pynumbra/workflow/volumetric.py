# SPDX-License-Identifier: Apache-2.0
"""Immutable eager and streaming 3D volumetric cohort facade (ADR-0032 PR 2)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.analysis.interventions import (
    PerturbMode,
    perturb_mask_mm,
    summarize_feature_perturbation_stability,
)
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef, sanitize_identifiers, validate_identifier
from pynumbra.core.image import NormMethod, SpatialImage, crop_to_mask_mm, normalize_intensity
from pynumbra.core.radiomics import (
    MultimodalRadiomicsResult,
    build_radiomics_feature_table,
    extract_multimodal_radiomics,
)
from pynumbra.core.resampling import InterpolationMethod, resample_image
from pynumbra.core.tabular import FeatureTable, MultimodalCase
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.evaluation.survival import validate_survival_time_events
from pynumbra.imaging.pipeline import AlignedRTCase, AlignedRTVolume
from pynumbra.workflow.cohort import CohortDataset

__all__ = ["RadiomicsStudyResult", "VolumetricCohort"]

CaseLoaderFn: TypeAlias = Callable[[str], MultimodalCase]
NormalizeMode: TypeAlias = Literal["none", "zscore", "minmax", "window_clip"]
PerturbationInput: TypeAlias = (
    Mapping[str, Mapping[str, Any]]
    | Sequence[tuple[PerturbMode, float | tuple[float, float, float]]]
)
AlignedVolumeInput: TypeAlias = (
    Mapping[str, AlignedRTCase | AlignedRTVolume]
    | Sequence[AlignedRTCase | AlignedRTVolume]
    | Sequence[tuple[str, AlignedRTCase | AlignedRTVolume]]
    | Sequence[tuple[str, str, AlignedRTCase | AlignedRTVolume]]
)

_ALLOWED_PERTURB_KEYS: frozenset[str] = frozenset(
    {"mode", "radius_mm", "shift_mm", "preserve_non_empty"}
)


def _empty_provenance() -> Mapping[str, Any]:
    return MappingProxyType({})


def _resolve_identifiers(
    raw_values: list[Any],
    *,
    name: str,
    prefix: str,
    sanitize_ids: bool,
) -> tuple[tuple[str, ...], bool]:
    texts: list[str] = []
    for idx, entry in enumerate(raw_values):
        if entry is None or isinstance(entry, bool | np.bool_):
            raise ContractViolationError(f"{name} row {idx} must be a non-empty string.")
        text = str(entry).strip()
        if not text:
            raise ContractViolationError(f"{name} row {idx} must be a non-empty string.")
        texts.append(text)
    if sanitize_ids:
        mapping = sanitize_identifiers(texts, prefix=prefix)
        mapped = tuple(mapping[t] for t in texts)
        changed = mapped != tuple(texts)
        return mapped, changed
    for text in texts:
        validate_identifier(name, text)
    return tuple(texts), False


def _parse_binary_labels(
    raw_values: Sequence[Any] | NDArray[Any], *, name: str
) -> NDArray[np.int64]:
    raw = np.asarray(raw_values)
    if raw.ndim != 1 or raw.size == 0:
        raise ContractViolationError(f"{name} must be a non-empty 1D array.")
    if np.issubdtype(raw.dtype, np.bool_):
        return np.asarray(raw, dtype=np.int64)
    try:
        flt = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(f"{name} must contain binary {{0, 1}} values: {exc}") from exc
    if not np.all(np.isfinite(flt)) or not np.all((flt == 0.0) | (flt == 1.0)):
        raise InputError(f"{name} must contain only binary values {{0, 1}}.")
    return np.asarray(flt, dtype=np.int64)


def _dedupe_findings(findings: Sequence[Finding]) -> tuple[Finding, ...]:
    out: list[Finding] = []
    seen: set[tuple[str, str, str]] = set()
    for finding in findings:
        key = (finding.code, finding.severity, finding.message)
        if key not in seen:
            seen.add(key)
            out.append(finding)
    return tuple(out)


def _to_finite_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise InputError(f"{name} must be a finite real number, got {value!r}.")
    fval = float(value.item() if isinstance(value, np.generic) else value)
    if not math.isfinite(fval):
        raise InputError(f"{name} must be finite, got {value!r}.")
    return fval


def _validate_shift_tuple(raw: Any, *, name: str) -> tuple[float, float, float]:
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes | bytearray):
        raise InputError(f"{name} must be a 3-element sequence (dz_mm, dy_mm, dx_mm).")
    seq = list(cast(Sequence[Any], raw))
    if len(seq) != 3:
        raise InputError(f"{name} must have length 3, got {len(seq)}.")
    return (
        _to_finite_float(seq[0], name=f"{name}[0]"),
        _to_finite_float(seq[1], name=f"{name}[1]"),
        _to_finite_float(seq[2], name=f"{name}[2]"),
    )


def _validate_margin_mm(margin_mm: float | Sequence[float]) -> tuple[float, float, float]:
    raw: Any = margin_mm
    if isinstance(raw, bool | np.bool_):
        raise InputError(f"margin_mm must be a non-negative finite number, got {margin_mm!r}.")
    if isinstance(raw, int | float | np.integer | np.floating):
        val = _to_finite_float(raw, name="margin_mm")
        if val < 0.0:
            raise InputError(f"margin_mm must be >= 0, got {val!r}.")
        return (val, val, val)
    if isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray):
        seq = list(cast(Sequence[Any], raw))
        if len(seq) != 3:
            raise InputError(f"margin_mm sequence must have length 3, got {len(seq)}.")
        vals: list[float] = []
        for idx, item in enumerate(seq):
            fval = _to_finite_float(item, name=f"margin_mm[{idx}]")
            if fval < 0.0:
                raise InputError(f"margin_mm[{idx}] must be >= 0, got {fval!r}.")
            vals.append(fval)
        return (vals[0], vals[1], vals[2])
    raise InputError(f"margin_mm must be a non-negative float or 3-tuple, got {margin_mm!r}.")


def _validate_spacing_mm(
    spacing_mm: float | Sequence[float],
    shape_rounding: Literal["round", "ceil"],
) -> tuple[float, float, float]:
    """Delegate spacing validation to :meth:`SpatialGeometry.with_spacing`."""
    dummy = SpatialGeometry(shape=(2, 2, 2), affine=np.eye(4, dtype=np.float64))
    return dummy.with_spacing(spacing_mm, shape_rounding=shape_rounding).spacing


def _validate_pair(
    raw: Any,
    *,
    name: str,
    require_percent: bool = False,
) -> tuple[float, float]:
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes | bytearray):
        raise InputError(f"{name} must be a 2-tuple (low, high).")
    seq = list(cast(Sequence[Any], raw))
    if len(seq) != 2:
        raise InputError(f"{name} must have length 2, got {len(seq)}.")
    lo = _to_finite_float(seq[0], name=f"{name}[0]")
    hi = _to_finite_float(seq[1], name=f"{name}[1]")
    if require_percent:
        if not (0.0 <= lo < hi <= 100.0):
            raise InputError(f"{name} must satisfy 0 <= low < high <= 100, got ({lo}, {hi}).")
    elif lo >= hi:
        raise InputError(f"{name} must satisfy low < high, got ({lo}, {hi}).")
    return (lo, hi)


def _validate_name_sequence(values: Sequence[str], *, label: str) -> tuple[str, ...]:
    if isinstance(values, str | bytes | bytearray) or not isinstance(cast(Any, values), Sequence):
        raise ContractViolationError(f"{label} must be a sequence of non-empty strings.")
    items: list[str] = []
    for idx, entry in enumerate(values):
        if type(entry) is not str or not entry.strip():
            raise ContractViolationError(f"{label}[{idx}] must be a non-empty string.")
        items.append(entry)
    if not items:
        raise InputError(f"{label} must not be empty.")
    if len(set(items)) != len(items):
        raise ContractViolationError(f"{label} must not contain duplicate names: {items!r}.")
    return tuple(items)


def _partition_case_images(
    case: MultimodalCase,
) -> tuple[dict[str, SpatialImage], dict[str, SpatialImage]]:
    """Split ``case.images`` into ordered scalar modalities and boolean ROI masks."""
    scalars: dict[str, SpatialImage] = {}
    masks: dict[str, SpatialImage] = {}
    for mod in case.expected_modalities:
        img = case.images.get(mod)
        if img is None:
            continue
        is_mask_unit = img.intensity_unit == "mask"
        is_bool_dtype = img.array.dtype == np.dtype(np.bool_)
        if is_mask_unit != is_bool_dtype:
            raise ContractViolationError(
                f"Image {mod!r} has inconsistent mask contract "
                f"(intensity_unit={img.intensity_unit!r}, dtype={img.array.dtype}). "
                "Masks must be boolean arrays with intensity_unit='mask'."
            )
        if is_mask_unit:
            masks[mod] = img
        else:
            scalars[mod] = img
    return scalars, masks


@dataclass(frozen=True, slots=True)
class _PreprocessSpec:
    spacing_mm: tuple[float, float, float] | None = None
    shape_rounding: Literal["round", "ceil"] = "round"
    image_interpolation: InterpolationMethod = "linear"
    normalize: NormalizeMode = "none"
    norm_mask_roi: str | None = None
    clip_percentiles: tuple[float, float] | None = None
    window: tuple[float, float] | None = None
    zero_outside_mask: bool = False
    crop_roi: str | None = None
    margin_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        """Serialize preprocessing step parameters to strict JSON-safe primitives."""
        return {
            "spacing_mm": list(self.spacing_mm) if self.spacing_mm is not None else None,
            "shape_rounding": self.shape_rounding,
            "image_interpolation": self.image_interpolation,
            "normalize": self.normalize,
            "norm_mask_roi": self.norm_mask_roi,
            "clip_percentiles": (
                list(self.clip_percentiles) if self.clip_percentiles is not None else None
            ),
            "window": list(self.window) if self.window is not None else None,
            "zero_outside_mask": self.zero_outside_mask,
            "crop_roi": self.crop_roi,
            "margin_mm": list(self.margin_mm),
        }


@dataclass(frozen=True, slots=True)
class _PerturbationSpec:
    name: str
    mode: PerturbMode
    radius_mm: float = 2.0
    shift_mm: tuple[float, float, float] | None = None
    preserve_non_empty: bool = True


def _validate_preprocess_spec(
    *,
    spacing_mm: float | Sequence[float] | None,
    shape_rounding: Literal["round", "ceil"],
    image_interpolation: InterpolationMethod,
    normalize: NormalizeMode,
    norm_mask_roi: str | None,
    clip_percentiles: tuple[float, float] | None,
    window: tuple[float, float] | None,
    zero_outside_mask: bool,
    crop_roi: str | None,
    margin_mm: float | Sequence[float],
) -> _PreprocessSpec:
    if shape_rounding not in ("round", "ceil"):
        raise ContractViolationError(
            f"shape_rounding must be 'round' or 'ceil', got {shape_rounding!r}."
        )
    if image_interpolation not in ("linear", "nearest"):
        raise ContractViolationError(
            f"image_interpolation must be 'linear' or 'nearest', got {image_interpolation!r}."
        )
    if normalize not in ("none", "zscore", "minmax", "window_clip"):
        raise InputError(
            f"Unsupported normalize mode {normalize!r}; expected one of "
            "('none', 'zscore', 'minmax', 'window_clip')."
        )
    if type(zero_outside_mask) is not bool:
        raise ContractViolationError("zero_outside_mask must be a boolean.")

    norm_roi: str | None = None
    if norm_mask_roi is not None:
        if type(norm_mask_roi) is not str or not norm_mask_roi.strip():
            raise ContractViolationError("norm_mask_roi must be a non-empty string or None.")
        norm_roi = norm_mask_roi

    crop_name: str | None = None
    if crop_roi is not None:
        if type(crop_roi) is not str or not crop_roi.strip():
            raise ContractViolationError("crop_roi must be a non-empty string or None.")
        crop_name = crop_roi

    resolved_spacing: tuple[float, float, float] | None = None
    if spacing_mm is not None:
        resolved_spacing = _validate_spacing_mm(spacing_mm, shape_rounding)

    resolved_pct = (
        _validate_pair(clip_percentiles, name="clip_percentiles", require_percent=True)
        if clip_percentiles is not None
        else None
    )
    resolved_window = (
        _validate_pair(window, name="window", require_percent=False) if window is not None else None
    )
    resolved_margin = _validate_margin_mm(margin_mm)

    if normalize == "none" and (
        norm_roi is not None
        or resolved_pct is not None
        or resolved_window is not None
        or zero_outside_mask
    ):
        raise InputError(
            "norm_mask_roi, clip_percentiles, window, and zero_outside_mask require "
            "normalize != 'none'."
        )

    return _PreprocessSpec(
        spacing_mm=resolved_spacing,
        shape_rounding=shape_rounding,
        image_interpolation=image_interpolation,
        normalize=normalize,
        norm_mask_roi=norm_roi,
        clip_percentiles=resolved_pct,
        window=resolved_window,
        zero_outside_mask=zero_outside_mask,
        crop_roi=crop_name,
        margin_mm=resolved_margin,
    )


def _parse_perturbations(perturbations: PerturbationInput | None) -> tuple[_PerturbationSpec, ...]:
    if perturbations is None:
        return ()

    specs: list[_PerturbationSpec] = []
    seen_names: set[str] = set()

    raw_pert: Any = perturbations
    if isinstance(raw_pert, Mapping):
        for raw_name, raw_cfg in cast(Mapping[Any, Any], raw_pert).items():
            if type(raw_name) is not str or not raw_name.strip():
                raise ContractViolationError("Perturbation names must be non-empty strings.")
            name = raw_name.strip()
            if name in seen_names:
                raise ContractViolationError(f"Duplicate perturbation name {name!r}.")
            if not isinstance(raw_cfg, Mapping):
                raise ContractViolationError(
                    f"Perturbation spec {name!r} must be a mapping of parameters."
                )
            cfg = cast(Mapping[Any, Any], raw_cfg)
            unknown_keys = sorted(set(str(k) for k in cfg) - _ALLOWED_PERTURB_KEYS)
            if unknown_keys:
                raise InputError(
                    f"Perturbation spec {name!r} contains unknown parameter(s): {unknown_keys}."
                )
            if "mode" not in cfg:
                raise InputError(f"Perturbation spec {name!r} must specify 'mode'.")
            mode = cfg["mode"]
            if mode not in ("dilate", "erode", "shift"):
                raise InputError(f"Unsupported perturbation mode {mode!r} in {name!r}.")
            preserve = cfg.get("preserve_non_empty", True)
            if type(preserve) is not bool:
                raise ContractViolationError(
                    f"Perturbation spec {name!r} preserve_non_empty must be a boolean."
                )
            if mode in ("dilate", "erode"):
                if cfg.get("shift_mm") is not None:
                    raise InputError(
                        f"Perturbation spec {name!r} with mode={mode!r} cannot set shift_mm."
                    )
                raw_radius = cfg.get("radius_mm", 2.0)
                radius = _to_finite_float(raw_radius, name=f"perturbations[{name!r}].radius_mm")
                if radius < 0.0:
                    raise InputError(
                        f"Perturbation spec {name!r} radius_mm must be >= 0, got {radius!r}."
                    )
                specs.append(
                    _PerturbationSpec(
                        name=name,
                        mode=cast(PerturbMode, mode),
                        radius_mm=radius,
                        shift_mm=None,
                        preserve_non_empty=preserve,
                    )
                )
            else:
                if cfg.get("radius_mm") is not None:
                    raise InputError(
                        f"Perturbation spec {name!r} with mode='shift' cannot set radius_mm."
                    )
                if "shift_mm" not in cfg or cfg["shift_mm"] is None:
                    raise InputError(
                        f"Perturbation spec {name!r} with mode='shift' requires shift_mm."
                    )
                shift = _validate_shift_tuple(
                    cfg["shift_mm"], name=f"perturbations[{name!r}].shift_mm"
                )
                specs.append(
                    _PerturbationSpec(
                        name=name,
                        mode="shift",
                        shift_mm=shift,
                        preserve_non_empty=preserve,
                    )
                )
            seen_names.add(name)
        return tuple(specs)

    if isinstance(raw_pert, Sequence) and not isinstance(raw_pert, str | bytes | bytearray):
        for idx, entry in enumerate(cast(Sequence[Any], raw_pert)):
            if not isinstance(entry, tuple) or len(cast(tuple[Any, ...], entry)) != 2:
                raise ContractViolationError(
                    f"perturbations[{idx}] must be a (mode, param) 2-tuple."
                )
            mode, param = cast(tuple[Any, Any], entry)
            if mode not in ("dilate", "erode", "shift"):
                raise InputError(f"Unsupported perturbation mode {mode!r} at index {idx}.")
            if mode in ("dilate", "erode"):
                radius = _to_finite_float(param, name=f"perturbations[{idx}][1]")
                if radius < 0.0:
                    raise InputError(
                        f"perturbations[{idx}] radius_mm must be >= 0, got {radius!r}."
                    )
                auto_name = f"{mode}_{radius:g}mm"
                spec = _PerturbationSpec(
                    name=auto_name,
                    mode=cast(PerturbMode, mode),
                    radius_mm=radius,
                    shift_mm=None,
                    preserve_non_empty=True,
                )
            else:
                shift = _validate_shift_tuple(param, name=f"perturbations[{idx}][1]")
                auto_name = f"shift_{shift[0]:g}_{shift[1]:g}_{shift[2]:g}mm"
                spec = _PerturbationSpec(
                    name=auto_name,
                    mode="shift",
                    shift_mm=shift,
                    preserve_non_empty=True,
                )
            if spec.name in seen_names:
                raise ContractViolationError(f"Duplicate perturbation name {spec.name!r}.")
            seen_names.add(spec.name)
            specs.append(spec)
        return tuple(specs)

    raise ContractViolationError(
        "perturbations must be a mapping of specs, a sequence of (mode, param) tuples, or None."
    )


def _apply_preprocess_step(
    case: MultimodalCase,
    spec: _PreprocessSpec,
) -> tuple[MultimodalCase, tuple[Finding, ...]]:
    """Apply a single declarative preprocessing step to one ``MultimodalCase``."""
    scalars, masks = _partition_case_images(case)
    findings: list[Finding] = []

    if spec.spacing_mm is not None:
        if scalars:
            ref_img = next(iter(scalars.values()))
        elif masks:
            ref_img = next(iter(masks.values()))
        else:
            raise InputError("Cannot resample a MultimodalCase containing zero images.")
        target_geom = ref_img.geometry.with_spacing(
            spec.spacing_mm, shape_rounding=spec.shape_rounding
        )
        scalars = {
            mod: resample_image(img, target_geom, interpolation=spec.image_interpolation)
            for mod, img in scalars.items()
        }
        new_masks: dict[str, SpatialImage] = {}
        for roi_name, mask_img in masks.items():
            was_non_empty = bool(np.any(mask_img.array))
            resampled = resample_image(mask_img, target_geom, interpolation="nearest")
            if was_non_empty and not bool(np.any(resampled.array)):
                findings.append(
                    Finding(
                        code="empty_mask_after_resampling",
                        severity="warning",
                        message=(
                            f"ROI '{roi_name}' became empty after resampling to spacing "
                            f"({target_geom.spacing[0]:.3g}, {target_geom.spacing[1]:.3g}, "
                            f"{target_geom.spacing[2]:.3g}) mm."
                        ),
                    )
                )
            new_masks[roi_name] = resampled
        masks = new_masks

    if spec.normalize != "none":
        if not scalars:
            raise InputError("Cannot normalize intensities on a case with zero scalar images.")
        norm_mask: SpatialImage | None = None
        if spec.norm_mask_roi is not None:
            if spec.norm_mask_roi not in masks:
                raise InputError(
                    f"Unknown norm_mask_roi {spec.norm_mask_roi!r}; "
                    f"available ROIs: {sorted(masks)}."
                )
            norm_mask = masks[spec.norm_mask_roi]
        norm_method: NormMethod = spec.normalize
        scalars = {
            mod: normalize_intensity(
                img,
                method=norm_method,
                mask=norm_mask,
                clip_percentiles=spec.clip_percentiles,
                window=spec.window,
                zero_outside_mask=spec.zero_outside_mask,
            )
            for mod, img in scalars.items()
        }

    if spec.crop_roi is not None:
        if spec.crop_roi not in masks:
            raise InputError(
                f"Unknown crop_roi {spec.crop_roi!r}; available ROIs: {sorted(masks)}."
            )
        ref_mask = masks[spec.crop_roi]
        cropped_scalars: dict[str, SpatialImage] = {}
        cropped_ref: SpatialImage | None = None
        for mod, img in scalars.items():
            cropped_img, cropped_ref = crop_to_mask_mm(img, ref_mask, margin_mm=spec.margin_mm)
            cropped_scalars[mod] = cropped_img
        if cropped_ref is None:
            _, cropped_ref = crop_to_mask_mm(ref_mask, ref_mask, margin_mm=spec.margin_mm)
        cropped_masks: dict[str, SpatialImage] = {}
        for roi_name, mask_img in masks.items():
            if roi_name == spec.crop_roi:
                cropped_masks[roi_name] = cropped_ref
            else:
                cropped_m, _ = crop_to_mask_mm(mask_img, ref_mask, margin_mm=spec.margin_mm)
                cropped_masks[roi_name] = cropped_m
        scalars = cropped_scalars
        masks = cropped_masks

    merged_images: dict[str, SpatialImage] = {}
    for mod in case.expected_modalities:
        if mod in scalars:
            merged_images[mod] = scalars[mod]
        elif mod in masks:
            merged_images[mod] = masks[mod]

    updated = MultimodalCase(
        case=case.case,
        expected_modalities=case.expected_modalities,
        images=merged_images,
        tables=dict(case.tables),
    )
    return updated, tuple(findings)


def _adapt_aligned_record(
    record: AlignedRTCase | AlignedRTVolume,
    *,
    case_id: str,
    include_dose: bool,
) -> tuple[MultimodalCase, tuple[Finding, ...]]:
    raw_rec: Any = record
    images: dict[str, SpatialImage] = {}
    if isinstance(raw_rec, AlignedRTCase):
        primary_mod = "ct"
        images[primary_mod] = raw_rec.ct.image
    elif isinstance(raw_rec, AlignedRTVolume):
        primary_mod = raw_rec.modality.strip()
        if not primary_mod:
            raise ContractViolationError("AlignedRTVolume.modality must be a non-empty string.")
        images[primary_mod] = raw_rec.reference
    else:
        raise ContractViolationError(
            f"Expected AlignedRTCase or AlignedRTVolume instance, got {type(raw_rec).__name__}."
        )

    if include_dose and record.dose is not None:
        if "dose" in images:
            raise ContractViolationError(
                "Modality name collision: 'dose' is already present on aligned volume."
            )
        images["dose"] = record.dose

    for roi_name, mask_img in sorted(record.masks.items()):
        if type(roi_name) is not str or not roi_name.strip():
            raise ContractViolationError("Aligned volume ROI names must be non-empty strings.")
        if roi_name in images:
            raise ContractViolationError(
                f"ROI name {roi_name!r} collides with image modality name in aligned volume."
            )
        images[roi_name] = mask_img

    mm_case = MultimodalCase(
        case=CaseRef(case_id=case_id),
        expected_modalities=tuple(images.keys()),
        images=images,
    )
    _partition_case_images(mm_case)
    return mm_case, tuple(record.findings)


def _align_perturbed_table(
    baseline_table: FeatureTable,
    pert_records: Sequence[tuple[str, str, MultimodalRadiomicsResult]],
    pert_name: str,
) -> tuple[FeatureTable, tuple[Finding, ...]]:
    """Build a perturbed table aligned to ``baseline_table.feature_names``."""
    base_cols = baseline_table.feature_names
    has_any_feature = any(res.features for _sid, _pid, res in pert_records)
    if not has_any_feature:
        nan_mat = np.full(
            (len(pert_records), len(base_cols)),
            np.nan,
            dtype=np.float64,
        )
        aligned = FeatureTable(
            modality=baseline_table.modality,
            sample_ids=baseline_table.sample_ids,
            patient_ids=baseline_table.patient_ids,
            feature_names=base_cols,
            values=nan_mat,
            units=dict(baseline_table.units),
        )
        return aligned, (
            Finding(
                code="perturbed_features_aligned_with_nan",
                severity="warning",
                message=(
                    f"Perturbation '{pert_name}' yielded zero extractable features across "
                    f"all cases; aligned {len(base_cols)} baseline column(s) with NaN."
                ),
            ),
        )

    raw_table, _ = build_radiomics_feature_table(
        pert_records, modality_name=baseline_table.modality
    )
    if raw_table.feature_names == base_cols:
        return raw_table, ()

    raw_idx = {name: idx for idx, name in enumerate(raw_table.feature_names)}
    aligned_vals = np.full((raw_table.n_samples, len(base_cols)), np.nan, dtype=np.float64)
    missing_count = 0
    for col_i, col_name in enumerate(base_cols):
        src_i = raw_idx.get(col_name)
        if src_i is not None:
            aligned_vals[:, col_i] = raw_table.values[:, src_i]
        else:
            missing_count += 1
    extra_count = len(set(raw_table.feature_names) - set(base_cols))
    aligned = FeatureTable(
        modality=raw_table.modality,
        sample_ids=raw_table.sample_ids,
        patient_ids=raw_table.patient_ids,
        feature_names=base_cols,
        values=aligned_vals,
        units={k: v for k, v in raw_table.units.items() if k in set(base_cols)},
        lineage=raw_table.lineage,
    )
    return aligned, (
        Finding(
            code="perturbed_features_aligned_with_nan",
            severity="warning",
            message=(
                f"Perturbation '{pert_name}' column set differed from baseline "
                f"(missing={missing_count}, extra_dropped={extra_count}); "
                "aligned to baseline feature columns with NaN."
            ),
        ),
    )


def _resolve_cohort_metadata(
    raw_case_ids: list[str],
    *,
    patient_ids: Sequence[str] | None,
    site_ids: Sequence[str] | None,
    labels: Sequence[int] | Sequence[bool] | NDArray[Any] | None,
    event_times: Sequence[float] | NDArray[Any] | None,
    event_observed: Sequence[int | bool] | NDArray[Any] | None,
    time_unit: str,
    sanitize_ids: bool,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...] | None,
    NDArray[np.int64] | None,
    NDArray[np.float64] | None,
    NDArray[np.bool_] | None,
    str,
    tuple[Finding, ...],
    dict[str, Any],
]:
    if type(sanitize_ids) is not bool:
        raise ContractViolationError("sanitize_ids must be a boolean.")
    if not raw_case_ids:
        raise ContractViolationError("At least one case is required.")
    if len(set(raw_case_ids)) != len(raw_case_ids):
        raise ContractViolationError("case_ids must be unique.")

    n_cases = len(raw_case_ids)
    case_ids, case_sanitized = _resolve_identifiers(
        list(raw_case_ids), name="case_id", prefix="CASE_", sanitize_ids=sanitize_ids
    )
    if len(set(case_ids)) != len(case_ids):
        raise ContractViolationError("Sanitized case_ids must remain unique.")

    findings: list[Finding] = []
    any_sanitized = case_sanitized

    if patient_ids is None:
        resolved_patients = case_ids
        patient_id_source = "case_id_fallback"
        findings.append(
            Finding(
                code="patient_id_defaulted_to_case_id",
                severity="warning",
                message=(
                    "patient_ids was omitted; treating each case_id as an independent "
                    "patient cluster. Supply patient_ids for multi-sample patients."
                ),
            )
        )
    else:
        if isinstance(patient_ids, str | bytes | bytearray) or not isinstance(
            cast(Any, patient_ids), Sequence
        ):
            raise ContractViolationError("patient_ids must be a sequence of non-empty strings.")
        pat_list = list(patient_ids)
        if len(pat_list) != n_cases:
            raise ContractViolationError(
                f"patient_ids length ({len(pat_list)}) must match number of cases ({n_cases})."
            )
        resolved_patients, pat_sanitized = _resolve_identifiers(
            pat_list, name="patient_id", prefix="PAT_", sanitize_ids=sanitize_ids
        )
        any_sanitized = any_sanitized or pat_sanitized
        patient_id_source = "explicit_sequence"

    resolved_sites: tuple[str, ...] | None = None
    if site_ids is not None:
        if isinstance(site_ids, str | bytes | bytearray) or not isinstance(
            cast(Any, site_ids), Sequence
        ):
            raise ContractViolationError("site_ids must be a sequence of non-empty strings.")
        site_list = list(site_ids)
        if len(site_list) != n_cases:
            raise ContractViolationError(
                f"site_ids length ({len(site_list)}) must match number of cases ({n_cases})."
            )
        resolved_sites, site_sanitized = _resolve_identifiers(
            site_list, name="site_id", prefix="SITE_", sanitize_ids=sanitize_ids
        )
        any_sanitized = any_sanitized or site_sanitized

    if sanitize_ids:
        detail = (
            "Raw identifiers were sanitized via sanitize_identifiers."
            if any_sanitized
            else "sanitize_ids=True was enabled; all identifiers already passed validation."
        )
        findings.append(
            Finding(
                code="cohort_identifiers_sanitized",
                severity="info",
                message=detail,
            )
        )

    resolved_labels: NDArray[np.int64] | None = None
    if labels is not None:
        resolved_labels = _parse_binary_labels(labels, name="labels")
        if resolved_labels.shape[0] != n_cases:
            raise ContractViolationError(
                f"labels length ({resolved_labels.shape[0]}) must match "
                f"number of cases ({n_cases})."
            )

    if (event_times is None) != (event_observed is None):
        raise ContractViolationError("event_times and event_observed must be provided together.")
    if type(time_unit) is not str or not time_unit.strip():
        raise ContractViolationError("time_unit must be a non-empty string.")
    clean_unit = time_unit.strip()

    resolved_times: NDArray[np.float64] | None = None
    resolved_events: NDArray[np.bool_] | None = None
    if event_times is not None and event_observed is not None:
        resolved_times, resolved_events = validate_survival_time_events(event_times, event_observed)
        if resolved_times.shape[0] != n_cases:
            raise ContractViolationError(
                f"Survival array length ({resolved_times.shape[0]}) must match "
                f"number of cases ({n_cases})."
            )

    prov: dict[str, Any] = {
        "identifier_policy": "sanitized" if sanitize_ids else "strict_validated",
        "patient_id_source": patient_id_source,
    }
    return (
        case_ids,
        resolved_patients,
        resolved_sites,
        resolved_labels,
        resolved_times,
        resolved_events,
        clean_unit,
        tuple(findings),
        prov,
    )


@dataclass(frozen=True, eq=False)
class RadiomicsStudyResult:
    """Immutable multimodal radiomics extraction bundle bridged to :class:`CohortDataset`.

    Parameters
    ----------
    cohort : CohortDataset
        Baseline radiomic feature table paired with aligned sites, outcomes, and findings.
    perturbed_tables : Mapping[str, FeatureTable]
        Read-only mapping from perturbation name to aligned perturbed :class:`FeatureTable`.
    feature_groups : Mapping[str, tuple[str, ...]]
        Read-only merged feature-group map (``family:*``, ``modality:*``, ``roi:*``).
    feature_stability : Mapping[str, float]
        Read-only per-feature worst-case Spearman ``rho`` across perturbations.
    findings : tuple[Finding, ...]
        Structured preprocessing, perturbation, and extraction diagnostics.
    """

    cohort: CohortDataset
    perturbed_tables: Mapping[str, FeatureTable]
    feature_groups: Mapping[str, tuple[str, ...]]
    feature_stability: Mapping[str, float]
    findings: tuple[Finding, ...]

    def __post_init__(self) -> None:
        """Validate types and freeze all mappings and finding tuples."""
        if not isinstance(cast(Any, self.cohort), CohortDataset):
            raise ContractViolationError(
                "RadiomicsStudyResult.cohort must be a CohortDataset instance."
            )
        frozen_pert: dict[str, FeatureTable] = {}
        for name, table in self.perturbed_tables.items():
            if type(name) is not str or not name.strip():
                raise ContractViolationError("perturbed_tables keys must be non-empty strings.")
            if not isinstance(cast(Any, table), FeatureTable):
                raise ContractViolationError(
                    f"perturbed_tables[{name!r}] must be a FeatureTable instance."
                )
            frozen_pert[name] = table
        object.__setattr__(self, "perturbed_tables", MappingProxyType(frozen_pert))

        frozen_groups = {str(k): tuple(v) for k, v in self.feature_groups.items()}
        object.__setattr__(self, "feature_groups", MappingProxyType(frozen_groups))

        frozen_stab = {str(k): float(v) for k, v in self.feature_stability.items()}
        object.__setattr__(self, "feature_stability", MappingProxyType(frozen_stab))
        object.__setattr__(self, "findings", tuple(self.findings))


@dataclass(frozen=True, eq=False)
class VolumetricCohort:
    """Immutable 3D multimodal cohort supporting eager and streaming preprocessing/radiomics.

    Volumes remain in PyNumbra's ``("slice", "row", "column")`` axis order with
    explicit physical geometry in millimeters (``"LPS"`` or ``"RAS"``). When
    constructed with :meth:`from_case_loader`, preprocessing steps are stored
    declaratively and executed one case at a time during :meth:`iter_cases` or
    :meth:`extract_radiomics` so full 3D cohorts need not fit in memory.
    """

    case_ids: tuple[str, ...]
    patient_ids: tuple[str, ...]
    site_ids: tuple[str, ...] | None = None
    labels: NDArray[np.int64] | None = None
    event_times: NDArray[np.float64] | None = None
    event_observed: NDArray[np.bool_] | None = None
    time_unit: str = "months"
    findings: tuple[Finding, ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=_empty_provenance)
    _cases: tuple[MultimodalCase, ...] | None = field(default=None, repr=False)
    _loader_fn: CaseLoaderFn | None = field(default=None, repr=False)
    _loader_keys: tuple[str, ...] | None = field(default=None, repr=False)
    _preprocess_steps: tuple[_PreprocessSpec, ...] = field(default=(), repr=False)
    _sanitize_ids: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        """Validate cohort backing mode, identifier alignment, and immutable array flags."""
        has_cases = self._cases is not None
        has_loader = self._loader_fn is not None
        if has_cases == has_loader:
            raise ContractViolationError(
                "VolumetricCohort requires exactly one of _cases or _loader_fn."
            )

        c_ids = tuple(self.case_ids)
        if not c_ids:
            raise ContractViolationError("VolumetricCohort.case_ids must not be empty.")
        if len(set(c_ids)) != len(c_ids):
            raise ContractViolationError("VolumetricCohort.case_ids must be unique.")
        for cid in c_ids:
            validate_identifier("case_id", cid)
        object.__setattr__(self, "case_ids", c_ids)
        n_cases = len(c_ids)

        p_ids = tuple(self.patient_ids)
        if len(p_ids) != n_cases:
            raise ContractViolationError(
                f"VolumetricCohort.patient_ids length ({len(p_ids)}) must match "
                f"n_cases ({n_cases})."
            )
        for pid in p_ids:
            validate_identifier("patient_id", pid)
        object.__setattr__(self, "patient_ids", p_ids)

        if self.site_ids is not None:
            s_ids = tuple(self.site_ids)
            if len(s_ids) != n_cases:
                raise ContractViolationError(
                    f"VolumetricCohort.site_ids length ({len(s_ids)}) must match "
                    f"n_cases ({n_cases})."
                )
            for sid in s_ids:
                validate_identifier("site_id", sid)
            object.__setattr__(self, "site_ids", s_ids)

        if self.labels is not None:
            lbl_arr = _parse_binary_labels(self.labels, name="VolumetricCohort.labels")
            if lbl_arr.shape[0] != n_cases:
                raise ContractViolationError(
                    f"VolumetricCohort.labels length ({lbl_arr.shape[0]}) must match "
                    f"n_cases ({n_cases})."
                )
            lbl_ro = lbl_arr.copy()
            lbl_ro.flags.writeable = False
            object.__setattr__(self, "labels", lbl_ro)

        if (self.event_times is None) != (self.event_observed is None):
            raise ContractViolationError(
                "VolumetricCohort.event_times and event_observed must be provided together."
            )
        if type(self.time_unit) is not str or not self.time_unit.strip():
            raise ContractViolationError("VolumetricCohort.time_unit must be a non-empty string.")
        object.__setattr__(self, "time_unit", self.time_unit.strip())

        if self.event_times is not None and self.event_observed is not None:
            t_arr, e_arr = validate_survival_time_events(self.event_times, self.event_observed)
            if t_arr.shape[0] != n_cases:
                raise ContractViolationError(
                    f"Survival array length ({t_arr.shape[0]}) must match n_cases ({n_cases})."
                )
            t_ro = t_arr.copy()
            e_ro = e_arr.copy()
            t_ro.flags.writeable = False
            e_ro.flags.writeable = False
            object.__setattr__(self, "event_times", t_ro)
            object.__setattr__(self, "event_observed", e_ro)

        if self._cases is not None:
            case_tuple = tuple(self._cases)
            if len(case_tuple) != n_cases:
                raise ContractViolationError(
                    f"VolumetricCohort._cases length ({len(case_tuple)}) must match "
                    f"n_cases ({n_cases})."
                )
            for idx, item in enumerate(case_tuple):
                if not isinstance(cast(Any, item), MultimodalCase):
                    raise ContractViolationError(
                        f"Expected MultimodalCase at index {idx}, got {type(item).__name__}."
                    )
                if item.case.case_id != c_ids[idx]:
                    raise ContractViolationError(
                        f"Case ID mismatch at index {idx}: {item.case.case_id!r} != {c_ids[idx]!r}."
                    )
                _partition_case_images(item)
            object.__setattr__(self, "_cases", case_tuple)
        else:
            if not callable(self._loader_fn):
                raise ContractViolationError("loader_fn must be callable.")
            if self._loader_keys is None or len(self._loader_keys) != n_cases:
                raise ContractViolationError(
                    "Streaming VolumetricCohort requires _loader_keys aligned with case_ids."
                )
            object.__setattr__(self, "_loader_keys", tuple(self._loader_keys))

        object.__setattr__(self, "findings", tuple(self.findings))
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))
        object.__setattr__(self, "_preprocess_steps", tuple(self._preprocess_steps))

    @property
    def n_cases(self) -> int:
        """Number of cases registered in this volumetric cohort."""
        return len(self.case_ids)

    @property
    def is_streaming(self) -> bool:
        """Return ``True`` when cases are loaded lazily via ``from_case_loader``."""
        return self._loader_fn is not None

    @property
    def cases(self) -> tuple[MultimodalCase, ...] | None:
        """Materialized cases for eager cohorts, or ``None`` for streaming cohorts."""
        return self._cases

    def __len__(self) -> int:
        """Return the number of cases in this cohort."""
        return len(self.case_ids)

    @classmethod
    def from_multimodal_cases(
        cls,
        cases: Sequence[MultimodalCase],
        *,
        patient_ids: Sequence[str] | None = None,
        site_ids: Sequence[str] | None = None,
        labels: Sequence[int] | Sequence[bool] | NDArray[Any] | None = None,
        event_times: Sequence[float] | NDArray[Any] | None = None,
        event_observed: Sequence[int | bool] | NDArray[Any] | None = None,
        time_unit: str = "months",
        sanitize_ids: bool = False,
    ) -> VolumetricCohort:
        """Construct an eager :class:`VolumetricCohort` from :class:`MultimodalCase` items."""
        if isinstance(cases, str | bytes | bytearray) or not isinstance(cast(Any, cases), Sequence):
            raise ContractViolationError("cases must be a sequence of MultimodalCase instances.")
        case_list = list(cases)
        if not case_list:
            raise ContractViolationError("cases must contain at least one MultimodalCase.")
        for idx, item in enumerate(case_list):
            if not isinstance(cast(Any, item), MultimodalCase):
                raise ContractViolationError(
                    f"cases[{idx}] must be a MultimodalCase instance, got {type(item).__name__}."
                )
            _partition_case_images(item)

        raw_case_ids = [item.case.case_id for item in case_list]
        (
            c_ids,
            p_ids,
            s_ids,
            lbl_arr,
            t_arr,
            e_arr,
            unit,
            findings,
            prov,
        ) = _resolve_cohort_metadata(
            raw_case_ids,
            patient_ids=patient_ids,
            site_ids=site_ids,
            labels=labels,
            event_times=event_times,
            event_observed=event_observed,
            time_unit=time_unit,
            sanitize_ids=sanitize_ids,
        )

        normalized_cases: list[MultimodalCase] = []
        for idx, item in enumerate(case_list):
            if item.case.case_id != c_ids[idx]:
                rebound_ref = CaseRef(
                    case_id=c_ids[idx],
                    timepoint=item.case.timepoint,
                    lesion_id=item.case.lesion_id,
                )
                normalized_cases.append(
                    MultimodalCase(
                        case=rebound_ref,
                        expected_modalities=item.expected_modalities,
                        images=dict(item.images),
                        tables=dict(item.tables),
                    )
                )
            else:
                normalized_cases.append(item)

        prov["source_kind"] = "multimodal_cases"
        prov["execution_mode"] = "eager"
        return cls(
            case_ids=c_ids,
            patient_ids=p_ids,
            site_ids=s_ids,
            labels=lbl_arr,
            event_times=t_arr,
            event_observed=e_arr,
            time_unit=unit,
            findings=findings,
            provenance=prov,
            _cases=tuple(normalized_cases),
            _sanitize_ids=sanitize_ids,
        )

    @classmethod
    def from_aligned_volumes(
        cls,
        records: AlignedVolumeInput,
        *,
        case_ids: Sequence[str] | None = None,
        patient_ids: Sequence[str] | None = None,
        site_ids: Sequence[str] | None = None,
        labels: Sequence[int] | Sequence[bool] | NDArray[Any] | None = None,
        event_times: Sequence[float] | NDArray[Any] | None = None,
        event_observed: Sequence[int | bool] | NDArray[Any] | None = None,
        time_unit: str = "months",
        include_dose: bool = False,
        sanitize_ids: bool = False,
    ) -> VolumetricCohort:
        """Adapt :class:`AlignedRTCase` or :class:`AlignedRTVolume` bundles into a cohort.

        Accepts a mapping ``{case_id: record}``, a bare sequence of records (with
        optional ``case_ids``), a sequence of ``(case_id, record)`` pairs, or a
        sequence of ``(case_id, patient_id, record)`` triples.
        """
        if type(include_dose) is not bool:
            raise ContractViolationError("include_dose must be a boolean.")
        if type(sanitize_ids) is not bool:
            raise ContractViolationError("sanitize_ids must be a boolean.")

        raw_case_ids: list[str] = []
        raw_patient_ids: list[str] | None = list(patient_ids) if patient_ids is not None else None
        raw_records: list[AlignedRTCase | AlignedRTVolume] = []

        raw_records_in: Any = records
        if isinstance(raw_records_in, Mapping):
            if case_ids is not None:
                raise ContractViolationError(
                    "Do not pass case_ids when records is a {case_id: record} mapping."
                )
            mapping = cast(Mapping[Any, Any], raw_records_in)
            if not mapping:
                raise ContractViolationError("records mapping must not be empty.")
            for raw_cid, rec in mapping.items():
                if type(raw_cid) is not str or not raw_cid.strip():
                    raise ContractViolationError("records mapping keys must be non-empty strings.")
                raw_case_ids.append(raw_cid.strip())
                raw_records.append(cast(AlignedRTCase | AlignedRTVolume, rec))
        elif isinstance(raw_records_in, Sequence) and not isinstance(
            raw_records_in, str | bytes | bytearray
        ):
            seq = list(cast(Sequence[Any], raw_records_in))
            if not seq:
                raise ContractViolationError("records sequence must not be empty.")
            first = seq[0]
            if isinstance(first, tuple):
                first_tup = cast(tuple[Any, ...], first)
                if len(first_tup) == 2:
                    if case_ids is not None:
                        raise ContractViolationError(
                            "Do not pass case_ids when records are (case_id, record) tuples."
                        )
                    for idx, item in enumerate(seq):
                        if not isinstance(item, tuple) or len(cast(tuple[Any, ...], item)) != 2:
                            raise ContractViolationError(
                                f"records[{idx}] must be a (case_id, record) 2-tuple."
                            )
                        cid, rec = cast(tuple[Any, Any], item)
                        if type(cid) is not str or not cid.strip():
                            raise ContractViolationError(
                                f"records[{idx}][0] must be a non-empty string case_id."
                            )
                        raw_case_ids.append(cid.strip())
                        raw_records.append(cast(AlignedRTCase | AlignedRTVolume, rec))
                elif len(first_tup) == 3:
                    if case_ids is not None or patient_ids is not None:
                        raise ContractViolationError(
                            "Do not pass case_ids or patient_ids when records are "
                            "(case_id, patient_id, record) tuples."
                        )
                    raw_patient_ids = []
                    for idx, item in enumerate(seq):
                        if not isinstance(item, tuple) or len(cast(tuple[Any, ...], item)) != 3:
                            raise ContractViolationError(
                                f"records[{idx}] must be a (case_id, patient_id, record) 3-tuple."
                            )
                        cid, pid, rec = cast(tuple[Any, Any, Any], item)
                        if type(cid) is not str or not cid.strip():
                            raise ContractViolationError(
                                f"records[{idx}][0] must be a non-empty string case_id."
                            )
                        if type(pid) is not str or not pid.strip():
                            raise ContractViolationError(
                                f"records[{idx}][1] must be a non-empty string patient_id."
                            )
                        raw_case_ids.append(cid.strip())
                        raw_patient_ids.append(pid.strip())
                        raw_records.append(cast(AlignedRTCase | AlignedRTVolume, rec))
                else:
                    raise ContractViolationError(
                        "Tuple entries in records must have length 2 or 3."
                    )
            else:
                if case_ids is not None:
                    raw_case_ids = list(_validate_name_sequence(case_ids, label="case_ids"))
                    if len(raw_case_ids) != len(seq):
                        raise ContractViolationError(
                            f"case_ids length ({len(raw_case_ids)}) must match "
                            f"records length ({len(seq)})."
                        )
                else:
                    raw_case_ids = [f"CASE_{i:04d}" for i in range(len(seq))]
                raw_records = [cast(AlignedRTCase | AlignedRTVolume, rec) for rec in seq]
        else:
            raise ContractViolationError(
                "records must be a mapping or sequence of AlignedRTCase/AlignedRTVolume objects."
            )

        (
            c_ids,
            p_ids,
            s_ids,
            lbl_arr,
            t_arr,
            e_arr,
            unit,
            meta_findings,
            prov,
        ) = _resolve_cohort_metadata(
            raw_case_ids,
            patient_ids=raw_patient_ids,
            site_ids=site_ids,
            labels=labels,
            event_times=event_times,
            event_observed=event_observed,
            time_unit=time_unit,
            sanitize_ids=sanitize_ids,
        )

        adapted_cases: list[MultimodalCase] = []
        rec_findings: list[Finding] = []
        for cid, rec in zip(c_ids, raw_records, strict=True):
            mm_case, rf = _adapt_aligned_record(rec, case_id=cid, include_dose=include_dose)
            adapted_cases.append(mm_case)
            rec_findings.extend(rf)

        prov["source_kind"] = "aligned_volumes"
        prov["execution_mode"] = "eager"
        prov["include_dose"] = include_dose
        return cls(
            case_ids=c_ids,
            patient_ids=p_ids,
            site_ids=s_ids,
            labels=lbl_arr,
            event_times=t_arr,
            event_observed=e_arr,
            time_unit=unit,
            findings=_dedupe_findings((*meta_findings, *rec_findings)),
            provenance=prov,
            _cases=tuple(adapted_cases),
            _sanitize_ids=sanitize_ids,
        )

    @classmethod
    def from_case_loader(
        cls,
        case_ids: Sequence[str],
        loader_fn: CaseLoaderFn,
        *,
        patient_ids: Sequence[str] | None = None,
        site_ids: Sequence[str] | None = None,
        labels: Sequence[int] | Sequence[bool] | NDArray[Any] | None = None,
        event_times: Sequence[float] | NDArray[Any] | None = None,
        event_observed: Sequence[int | bool] | NDArray[Any] | None = None,
        time_unit: str = "months",
        sanitize_ids: bool = False,
    ) -> VolumetricCohort:
        """Construct a lazy, memory-bounded streaming :class:`VolumetricCohort`.

        ``loader_fn(case_id) -> MultimodalCase`` is **never** invoked during
        construction or :meth:`preprocess`. It runs one case at a time during
        :meth:`iter_cases` or :meth:`extract_radiomics`.
        """
        if not callable(loader_fn):
            raise ContractViolationError("loader_fn must be callable.")
        if isinstance(case_ids, str | bytes | bytearray) or not isinstance(
            cast(Any, case_ids), Sequence
        ):
            raise ContractViolationError("case_ids must be a sequence of non-empty strings.")
        raw_keys: list[str] = []
        for idx, entry in enumerate(case_ids):
            if type(entry) is not str or not entry.strip():
                raise ContractViolationError(f"case_ids[{idx}] must be a non-empty string.")
            raw_keys.append(entry)

        (
            c_ids,
            p_ids,
            s_ids,
            lbl_arr,
            t_arr,
            e_arr,
            unit,
            findings,
            prov,
        ) = _resolve_cohort_metadata(
            raw_keys,
            patient_ids=patient_ids,
            site_ids=site_ids,
            labels=labels,
            event_times=event_times,
            event_observed=event_observed,
            time_unit=time_unit,
            sanitize_ids=sanitize_ids,
        )

        prov["source_kind"] = "case_loader"
        prov["execution_mode"] = "streaming"
        return cls(
            case_ids=c_ids,
            patient_ids=p_ids,
            site_ids=s_ids,
            labels=lbl_arr,
            event_times=t_arr,
            event_observed=e_arr,
            time_unit=unit,
            findings=findings,
            provenance=prov,
            _loader_fn=loader_fn,
            _loader_keys=tuple(raw_keys),
            _sanitize_ids=sanitize_ids,
        )

    def _iter_cases_with_findings(
        self,
    ) -> Iterator[tuple[int, MultimodalCase, tuple[Finding, ...]]]:
        if self._cases is not None:
            for idx, case in enumerate(self._cases):
                yield idx, case, ()
            return

        assert self._loader_fn is not None
        assert self._loader_keys is not None
        for idx, (cid, raw_key) in enumerate(zip(self.case_ids, self._loader_keys, strict=True)):
            loaded = self._loader_fn(raw_key)
            if not isinstance(cast(Any, loaded), MultimodalCase):
                raise ContractViolationError(
                    f"loader_fn returned {type(loaded).__name__} at index {idx}; "
                    "expected MultimodalCase."
                )
            _partition_case_images(loaded)
            if loaded.case.case_id != cid:
                if not self._sanitize_ids:
                    raise ContractViolationError(
                        f"Loaded case_id {loaded.case.case_id!r} at index {idx} does not match "
                        f"expected {cid!r}."
                    )
                loaded = MultimodalCase(
                    case=CaseRef(
                        case_id=cid,
                        timepoint=loaded.case.timepoint,
                        lesion_id=loaded.case.lesion_id,
                    ),
                    expected_modalities=loaded.expected_modalities,
                    images=dict(loaded.images),
                    tables=dict(loaded.tables),
                )
            step_findings: list[Finding] = []
            current = loaded
            for spec in self._preprocess_steps:
                current, sf = _apply_preprocess_step(current, spec)
                step_findings.extend(sf)
            yield idx, current, tuple(step_findings)

    def iter_cases(self) -> Iterator[MultimodalCase]:
        """Yield preprocessed :class:`MultimodalCase` items one at a time."""
        for _idx, case, _findings in self._iter_cases_with_findings():
            yield case

    def preprocess(
        self,
        *,
        spacing_mm: float | Sequence[float] | None = None,
        shape_rounding: Literal["round", "ceil"] = "round",
        image_interpolation: InterpolationMethod = "linear",
        normalize: NormalizeMode = "none",
        norm_mask_roi: str | None = None,
        clip_percentiles: tuple[float, float] | None = None,
        window: tuple[float, float] | None = None,
        zero_outside_mask: bool = False,
        crop_roi: str | None = None,
        margin_mm: float | Sequence[float] = 0.0,
    ) -> VolumetricCohort:
        """Return a new :class:`VolumetricCohort` with an appended preprocessing step.

        On eager cohorts, resampling, normalization, and ROI cropping execute
        immediately. On streaming cohorts, the step is recorded declaratively
        and applied lazily one case at a time without invoking ``loader_fn``.

        All spatial parameters use millimeters in ``("slice", "row", "column")``
        axis order, preserving physical coordinate systems (``"LPS"`` or ``"RAS"``).
        """
        spec = _validate_preprocess_spec(
            spacing_mm=spacing_mm,
            shape_rounding=shape_rounding,
            image_interpolation=image_interpolation,
            normalize=normalize,
            norm_mask_roi=norm_mask_roi,
            clip_percentiles=clip_percentiles,
            window=window,
            zero_outside_mask=zero_outside_mask,
            crop_roi=crop_roi,
            margin_mm=margin_mm,
        )
        new_steps = (*self._preprocess_steps, spec)
        new_prov = {
            **self.provenance,
            "preprocess_steps": [s.to_dict() for s in new_steps],
        }

        if self._cases is not None:
            transformed: list[MultimodalCase] = []
            step_findings: list[Finding] = []
            for case in self._cases:
                t_case, cf = _apply_preprocess_step(case, spec)
                transformed.append(t_case)
                step_findings.extend(cf)
            return VolumetricCohort(
                case_ids=self.case_ids,
                patient_ids=self.patient_ids,
                site_ids=self.site_ids,
                labels=self.labels,
                event_times=self.event_times,
                event_observed=self.event_observed,
                time_unit=self.time_unit,
                findings=_dedupe_findings((*self.findings, *step_findings)),
                provenance=new_prov,
                _cases=tuple(transformed),
                _preprocess_steps=new_steps,
                _sanitize_ids=self._sanitize_ids,
            )

        return VolumetricCohort(
            case_ids=self.case_ids,
            patient_ids=self.patient_ids,
            site_ids=self.site_ids,
            labels=self.labels,
            event_times=self.event_times,
            event_observed=self.event_observed,
            time_unit=self.time_unit,
            findings=self.findings,
            provenance=new_prov,
            _loader_fn=self._loader_fn,
            _loader_keys=self._loader_keys,
            _preprocess_steps=new_steps,
            _sanitize_ids=self._sanitize_ids,
        )

    def extract_radiomics(
        self,
        *,
        rois: Sequence[str] | None = None,
        modalities: Sequence[str] | None = None,
        perturbations: PerturbationInput | None = None,
        bin_width: float = 25.0,
        max_glcm_levels: int = 64,
        min_voxels: int = 8,
        deduplicate_shape: bool = True,
        include_cross_modality_deltas: bool = False,
        seed: int = 0,
    ) -> RadiomicsStudyResult:
        """Stream cases through mask perturbation and deduplicated multimodal radiomics.

        Returns a :class:`RadiomicsStudyResult` whose ``cohort`` attribute is a
        ready-to-audit :class:`CohortDataset` carrying aligned ``site_ids``,
        ``labels``, survival vectors, and propagated diagnostics.
        """
        req_rois = _validate_name_sequence(rois, label="rois") if rois is not None else None
        req_mods = (
            _validate_name_sequence(modalities, label="modalities")
            if modalities is not None
            else None
        )
        pert_specs = _parse_perturbations(perturbations)
        bw = _to_finite_float(bin_width, name="bin_width")
        if bw <= 0.0:
            raise ContractViolationError(f"bin_width must be > 0, got {bw!r}.")
        if (
            isinstance(max_glcm_levels, bool)
            or type(max_glcm_levels) is not int
            or not (2 <= max_glcm_levels <= 256)
        ):
            raise ContractViolationError(
                f"max_glcm_levels must be an integer in [2, 256], got {max_glcm_levels!r}."
            )
        if isinstance(min_voxels, bool) or type(min_voxels) is not int or min_voxels < 2:
            raise ContractViolationError(f"min_voxels must be an integer >= 2, got {min_voxels!r}.")
        if type(deduplicate_shape) is not bool:
            raise ContractViolationError("deduplicate_shape must be a boolean.")
        if type(include_cross_modality_deltas) is not bool:
            raise ContractViolationError("include_cross_modality_deltas must be a boolean.")
        if isinstance(seed, bool) or type(seed) is not int or seed < 0:
            raise ContractViolationError(f"seed must be a non-negative integer, got {seed!r}.")

        base_records: list[tuple[str, str, MultimodalRadiomicsResult]] = []
        pert_records: dict[str, list[tuple[str, str, MultimodalRadiomicsResult]]] = {
            p.name: [] for p in pert_specs
        }
        stream_preprocess_findings: list[Finding] = []
        extract_findings: list[Finding] = []

        for idx, case, pre_findings in self._iter_cases_with_findings():
            stream_preprocess_findings.extend(pre_findings)
            cid = self.case_ids[idx]
            pid = self.patient_ids[idx]
            scalars, masks = _partition_case_images(case)

            if req_mods is not None:
                missing_mods = [m for m in req_mods if m not in scalars]
                if missing_mods:
                    raise InputError(
                        f"Requested modality/modalities {missing_mods!r} not present; "
                        f"available modalities: {sorted(scalars)}."
                    )
                sel_scalars = {m: scalars[m] for m in req_mods}
            else:
                sel_scalars = scalars
            if not sel_scalars:
                raise InputError("No scalar image modalities available for radiomics extraction.")

            if req_rois is not None:
                missing_rois = [r for r in req_rois if r not in masks]
                if missing_rois:
                    raise InputError(
                        f"Requested ROI(s) {missing_rois!r} not present; "
                        f"available ROIs: {sorted(masks)}."
                    )
                sel_masks = {r: masks[r] for r in req_rois}
            else:
                sel_masks = masks
            if not sel_masks:
                raise InputError("No ROI masks available for radiomics extraction.")

            base_res = extract_multimodal_radiomics(
                sel_scalars,
                sel_masks,
                bin_width=bw,
                max_glcm_levels=max_glcm_levels,
                min_voxels=min_voxels,
                deduplicate_shape=deduplicate_shape,
                include_cross_modality_deltas=include_cross_modality_deltas,
            )
            base_records.append((cid, pid, base_res))
            extract_findings.extend(base_res.findings)

            for p_spec in pert_specs:
                perturbed_masks: dict[str, SpatialImage] = {}
                for roi_name, mask_img in sel_masks.items():
                    if p_spec.mode == "shift":
                        p_out = perturb_mask_mm(
                            mask_img,
                            mode="shift",
                            shift_mm=p_spec.shift_mm,
                            preserve_non_empty=p_spec.preserve_non_empty,
                        )
                    else:
                        p_out = perturb_mask_mm(
                            mask_img,
                            mode=p_spec.mode,
                            radius_mm=p_spec.radius_mm,
                            preserve_non_empty=p_spec.preserve_non_empty,
                        )
                    perturbed_masks[roi_name] = p_out.perturbed_mask
                    extract_findings.extend(p_out.findings)

                p_rad = extract_multimodal_radiomics(
                    sel_scalars,
                    perturbed_masks,
                    bin_width=bw,
                    max_glcm_levels=max_glcm_levels,
                    min_voxels=min_voxels,
                    deduplicate_shape=deduplicate_shape,
                    include_cross_modality_deltas=include_cross_modality_deltas,
                )
                pert_records[p_spec.name].append((cid, pid, p_rad))
                extract_findings.extend(p_rad.findings)

        baseline_table, feature_groups = build_radiomics_feature_table(base_records)

        perturbed_tables: dict[str, FeatureTable] = {}
        align_findings: list[Finding] = []
        for p_spec in pert_specs:
            p_table, p_align_f = _align_perturbed_table(
                baseline_table, pert_records[p_spec.name], p_spec.name
            )
            perturbed_tables[p_spec.name] = p_table
            align_findings.extend(p_align_f)

        feature_stability: dict[str, float] = (
            summarize_feature_perturbation_stability(baseline_table, perturbed_tables)
            if perturbed_tables
            else {}
        )

        all_findings = _dedupe_findings(
            (*self.findings, *stream_preprocess_findings, *extract_findings, *align_findings)
        )
        merged_provenance: dict[str, Any] = {
            **self.provenance,
            "radiomics_bin_width": bw,
            "radiomics_max_glcm_levels": max_glcm_levels,
            "radiomics_min_voxels": min_voxels,
            "radiomics_deduplicate_shape": deduplicate_shape,
            "radiomics_include_cross_modality_deltas": include_cross_modality_deltas,
            "radiomics_perturbations": [p.name for p in pert_specs],
            "radiomics_seed": seed,
        }
        cohort = CohortDataset(
            table=baseline_table,
            site_ids=self.site_ids,
            labels=self.labels,
            event_times=self.event_times,
            event_observed=self.event_observed,
            time_unit=self.time_unit,
            findings=all_findings,
            provenance=merged_provenance,
        )
        return RadiomicsStudyResult(
            cohort=cohort,
            perturbed_tables=perturbed_tables,
            feature_groups=feature_groups,
            feature_stability=feature_stability,
            findings=all_findings,
        )
