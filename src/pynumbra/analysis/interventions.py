# SPDX-License-Identifier: Apache-2.0
"""Controlled occlusion interventions with matched random spatial controls."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.analysis.channels import resolve_channel_axis
from pynumbra.analysis.contracts import AnalysisRequest, AnalysisResult
from pynumbra.core._metrics import icc_absolute_agreement, spearman_rank_correlation
from pynumbra.core.findings import Finding
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import CapabilityError, ContractViolationError, GeometryError, InputError
from pynumbra.models._helpers import is_spatial_channel_collection, stack_spatial_image_channels
from pynumbra.models.contracts import ModelAdapter, ModelCapability, PredictionBundle, TargetSpec

__all__ = [
    "MaskPerturbationResult",
    "OcclusionInterventionPlugin",
    "PerturbMode",
    "PerturbationStabilityResult",
    "evaluate_perturbation_stability",
    "perturb_mask_mm",
    "run_occlusion_intervention",
    "summarize_feature_perturbation_stability",
]

PerturbMode = Literal["dilate", "erode", "shift"]


def _json_opt_float(value: float | None) -> float | None:
    if value is None:
        return None
    return float(value) if math.isfinite(value) else None


def _extract_target_scalar(
    bundle: PredictionBundle,
    target: TargetSpec,
    *,
    has_channel_axis: bool = True,
) -> float:
    """Extract the scalar target defined by ``target`` from a :class:`PredictionBundle`."""
    if target.source == "logits":
        bucket = bundle.logits
    elif target.source == "probabilities":
        bucket = bundle.probabilities
    else:
        bucket = bundle.continuous_maps

    if target.output_name not in bucket:
        raise CapabilityError(
            target.source,
            bundle.model_name,
            f"PredictionBundle has no output {target.output_name!r} under '{target.source}'.",
        )

    selected = np.asarray(bucket[target.output_name], dtype=np.float64)
    ch_axis = resolve_channel_axis(
        bundle, target.output_name, selected, has_channel_axis=has_channel_axis
    )
    if target.class_index is not None:
        if ch_axis is None:
            raise InputError(
                f"TargetSpec.class_index={target.class_index} requires a known channel axis, "
                f"got shape {selected.shape}."
            )
        if target.class_index >= selected.shape[ch_axis]:
            raise InputError(
                f"TargetSpec.class_index={target.class_index} out of bounds for "
                f"channel count {selected.shape[ch_axis]}."
            )
        selected = np.take(selected, target.class_index, axis=ch_axis)
    elif ch_axis is not None and selected.shape[ch_axis] > 1:
        raise InputError(
            f"Ambiguous multi-channel output shape {selected.shape}: "
            "specify TargetSpec.class_index."
        )
    elif ch_axis is not None and selected.shape[ch_axis] == 1:
        selected = np.take(selected, 0, axis=ch_axis)

    if target.reduction == "voxel":
        spatial = selected[0] if selected.ndim == 4 and selected.shape[0] == 1 else selected
        if spatial.ndim != 3:
            raise InputError(
                f"TargetSpec.reduction='voxel' requires 3D spatial shape, got {spatial.shape}."
            )
        assert target.voxel_index is not None
        si, ri, ci = target.voxel_index
        if not (
            0 <= si < spatial.shape[0] and 0 <= ri < spatial.shape[1] and 0 <= ci < spatial.shape[2]
        ):
            raise InputError(
                f"TargetSpec.voxel_index={target.voxel_index} out of bounds for {spatial.shape}."
            )
        return float(spatial[si, ri, ci])

    if target.roi_mask is not None:
        spatial = selected[0] if selected.ndim == 4 and selected.shape[0] == 1 else selected
        if spatial.shape != target.roi_mask.shape:
            raise InputError(
                f"TargetSpec.roi_mask shape {target.roi_mask.shape} does not match "
                f"spatial output shape {spatial.shape}."
            )
        vals = spatial[target.roi_mask]
        return float(np.mean(vals) if target.reduction == "mean" else np.sum(vals))

    return float(np.mean(selected) if target.reduction == "mean" else np.sum(selected))


def _rebuild_spatial_collection(
    arr: NDArray[Any],
    keys: Sequence[str] | None,
    templates: Sequence[SpatialImage],
) -> list[SpatialImage] | dict[str, SpatialImage]:
    """Rebuild a ``Sequence`` or ``Mapping`` of ``SpatialImage`` from a ``(C, D, H, W)`` array."""
    images = [
        SpatialImage(
            array=arr[idx],
            geometry=tmpl.geometry,
            intensity_unit=tmpl.intensity_unit,
            lineage=tmpl.lineage,
        )
        for idx, tmpl in enumerate(templates)
    ]
    if keys is not None:
        return dict(zip(keys, images, strict=True))
    return images


def _parse_fill_value(
    fill_value: float | Sequence[float],
    base_arr: NDArray[Any],
) -> tuple[float | None, tuple[float, ...] | None, float | list[float], str]:
    """Validate scalar or per-channel ``fill_value`` against input array dimensions."""
    raw: Any = fill_value
    if isinstance(raw, bool | np.bool_):
        raise ContractViolationError(f"fill_value must be finite numeric, got {fill_value!r}.")
    if isinstance(raw, int | float | np.integer | np.floating):
        scalar = float(raw.item() if isinstance(raw, np.generic) else raw)
        if not math.isfinite(scalar):
            raise ContractViolationError(f"fill_value must be finite, got {fill_value}.")
        return scalar, None, scalar, f"constant:{scalar}"
    if isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray):
        entries = list(cast(Sequence[Any], raw))
        if not entries:
            raise ContractViolationError("fill_value sequence must not be empty.")
        vals: list[float] = []
        for idx, entry in enumerate(entries):
            if isinstance(entry, bool | np.bool_) or not isinstance(
                entry, int | float | np.integer | np.floating
            ):
                raise ContractViolationError(
                    f"fill_value[{idx}] must be a finite float, got {entry!r}."
                )
            fval = float(entry.item() if isinstance(entry, np.generic) else entry)
            if not math.isfinite(fval):
                raise ContractViolationError(f"fill_value[{idx}] must be finite, got {entry!r}.")
            vals.append(fval)
        if base_arr.ndim == 3:
            expected_channels = 1
        elif base_arr.ndim == 4:
            expected_channels = int(base_arr.shape[0])
        elif base_arr.ndim == 5:
            expected_channels = int(base_arr.shape[1])
        else:
            raise InputError(
                f"Per-channel fill_value requires 3D, 4D, or 5D input, got shape {base_arr.shape}."
            )
        if len(vals) != expected_channels:
            raise ContractViolationError(
                f"Per-channel fill_value length ({len(vals)}) does not match input channel "
                f"count ({expected_channels})."
            )
        vals_tuple = tuple(vals)
        return None, vals_tuple, vals, f"per_channel:{vals}"
    raise ContractViolationError(
        f"fill_value must be a finite float or sequence of finite floats, got {fill_value!r}."
    )


def _apply_mask(
    image: SpatialImage | NDArray[Any] | Sequence[SpatialImage] | Mapping[str, SpatialImage],
    base_arr: NDArray[Any],
    mask: NDArray[np.bool_],
    scalar_fill: float | None,
    channel_fills: tuple[float, ...] | None,
    *,
    collection_keys: Sequence[str] | None = None,
    collection_templates: Sequence[SpatialImage] | None = None,
) -> SpatialImage | NDArray[Any] | list[SpatialImage] | dict[str, SpatialImage]:
    target_dtype = np.float64 if base_arr.dtype == np.dtype(np.float64) else np.float32
    perturbed = np.array(base_arr, dtype=target_dtype, copy=True)
    if channel_fills is not None:
        if perturbed.ndim == 3:
            perturbed[mask] = channel_fills[0]
        elif perturbed.ndim == 4:
            for ch_idx, ch_fill in enumerate(channel_fills):
                if mask.shape == perturbed.shape:
                    perturbed[ch_idx][mask[ch_idx]] = ch_fill
                else:
                    perturbed[ch_idx][mask] = ch_fill
        elif perturbed.ndim == 5:
            for ch_idx, ch_fill in enumerate(channel_fills):
                if mask.shape == perturbed.shape:
                    perturbed[:, ch_idx][mask[:, ch_idx]] = ch_fill
                else:
                    perturbed[:, ch_idx, mask] = ch_fill
    else:
        assert scalar_fill is not None
        if perturbed.shape == mask.shape:
            perturbed[mask] = scalar_fill
        else:
            perturbed[..., mask] = scalar_fill

    if isinstance(image, SpatialImage):
        return SpatialImage(
            array=perturbed,
            geometry=image.geometry,
            intensity_unit=image.intensity_unit,
            lineage=image.lineage,
        )
    if collection_templates is not None:
        return _rebuild_spatial_collection(perturbed, collection_keys, collection_templates)
    return perturbed


def run_occlusion_intervention(
    adapter: ModelAdapter,
    image: SpatialImage | NDArray[Any] | Sequence[SpatialImage] | Mapping[str, SpatialImage],
    target: TargetSpec,
    occlusion_mask: NDArray[np.bool_],
    *,
    fill_value: float | Sequence[float] = 0.0,
    matched_random_controls: int = 0,
    seed: int = 0,
    case_ref: CaseRef | None = None,
) -> AnalysisResult:
    """Run controlled spatial occlusion with optional size-matched random controls.

    Works uniformly across black-box (`CallableModelAdapter`) and white-box
    (`PyTorchModelAdapter`) models because only forward prediction is required.

    Parameters
    ----------
    adapter : ModelAdapter
        Model adapter supporting ``ModelCapability.PREDICT``.
    image : SpatialImage | ndarray | Sequence[SpatialImage] | Mapping[str, SpatialImage]
        Baseline volumetric input or aligned multi-channel ``SpatialImage`` collection.
    target : TargetSpec
        Explicit target scalar to compare between baseline and occluded runs.
    occlusion_mask : ndarray
        Boolean mask selecting voxels replaced by ``fill_value``. Must be non-empty and
        match the spatial dimensions (or full shape) of ``image``.
    fill_value : float | Sequence[float], optional
        Constant intensity (or per-channel intensities matching the channel axis)
        replacing occluded voxels. Defaults to ``0.0``.
    matched_random_controls : int, optional
        Number of equal-cardinality random spatial masks evaluated as negative controls.
        Defaults to ``0``.
    seed : int, optional
        Deterministic NumPy RNG seed for control sampling. Defaults to ``0``.
    case_ref : CaseRef | None, optional
        Optional pseudonymous case reference.
    """
    adapter.spec.require(ModelCapability.PREDICT)
    if target.source == "logits":
        adapter.spec.require(ModelCapability.LOGITS)
    elif target.source == "probabilities":
        adapter.spec.require(ModelCapability.PROBABILITIES)

    if matched_random_controls < 0:
        raise ContractViolationError(
            f"matched_random_controls must be >= 0, got {matched_random_controls}."
        )

    mask = np.asarray(occlusion_mask)
    if mask.dtype != np.dtype(np.bool_):
        raise ContractViolationError(f"occlusion_mask must have bool dtype, got {mask.dtype}.")
    k_voxels = int(np.count_nonzero(mask))
    if k_voxels == 0:
        raise ContractViolationError("occlusion_mask must contain at least one True voxel.")

    collection_keys: list[str] | None = None
    collection_templates: list[SpatialImage] | None = None
    base_input: Any = image
    if isinstance(image, SpatialImage):
        base_arr = np.asarray(image.array)
    elif is_spatial_channel_collection(image):
        base_arr, _shared_geom, _mode = stack_spatial_image_channels(
            cast(Sequence[SpatialImage] | Mapping[str, SpatialImage], image),
            dtype=np.float32,
        )
        if isinstance(cast(Any, image), Mapping):
            mapping = cast(Mapping[str, SpatialImage], image)
            collection_keys = list(mapping.keys())
            collection_templates = list(mapping.values())
            base_input = dict(zip(collection_keys, collection_templates, strict=True))
        else:
            collection_templates = list(cast(Sequence[SpatialImage], image))
            base_input = list(collection_templates)
    else:
        base_arr = np.asarray(image)

    scalar_fill, channel_fills, fill_param, baseline_desc = _parse_fill_value(fill_value, base_arr)

    if base_arr.ndim < 3 or (mask.shape != base_arr.shape and mask.shape != base_arr.shape[-3:]):
        raise InputError(
            f"occlusion_mask shape {mask.shape} is incompatible with input shape {base_arr.shape}."
        )

    has_ch = "channel" in adapter.spec.input_axes
    base_bundle = adapter.predict(base_input, case_ref=case_ref)
    s_base = _extract_target_scalar(base_bundle, target, has_channel_axis=has_ch)

    occ_input = _apply_mask(
        image,
        base_arr,
        mask,
        scalar_fill,
        channel_fills,
        collection_keys=collection_keys,
        collection_templates=collection_templates,
    )
    # Cast keeps ModelAdapter protocol backward-compatible for single-volume adapters.
    occ_bundle = adapter.predict(cast(Any, occ_input), case_ref=case_ref)
    s_occ = _extract_target_scalar(occ_bundle, target, has_channel_axis=has_ch)
    delta = s_occ - s_base

    metrics: dict[str, float] = {
        "baseline_target": s_base,
        "occluded_target": s_occ,
        "target_delta": delta,
        "abs_target_delta": abs(delta),
        "occluded_voxels": float(k_voxels),
    }

    if matched_random_controls > 0:
        rng = np.random.default_rng(seed)
        flat_mask = mask.ravel()
        outside_idx = np.flatnonzero(~flat_mask)
        pool = outside_idx if len(outside_idx) >= k_voxels else np.arange(flat_mask.size)
        ctrl_deltas = np.empty(matched_random_controls, dtype=np.float64)

        for idx in range(matched_random_controls):
            chosen = rng.choice(pool, size=k_voxels, replace=False)
            ctrl_mask = np.zeros(flat_mask.size, dtype=np.bool_)
            ctrl_mask[chosen] = True
            ctrl_input = _apply_mask(
                image,
                base_arr,
                ctrl_mask.reshape(mask.shape),
                scalar_fill,
                channel_fills,
                collection_keys=collection_keys,
                collection_templates=collection_templates,
            )
            ctrl_bundle = adapter.predict(cast(Any, ctrl_input), case_ref=case_ref)
            s_ctrl = _extract_target_scalar(ctrl_bundle, target, has_channel_axis=has_ch)
            ctrl_deltas[idx] = s_ctrl - s_base

        ctrl_mean = float(np.mean(ctrl_deltas))
        ctrl_std = float(np.std(ctrl_deltas))
        metrics["control_delta_mean"] = ctrl_mean
        metrics["control_delta_std"] = ctrl_std
        metrics["delta_vs_control"] = delta - ctrl_mean

    request = AnalysisRequest(
        method="intervention.occlusion",
        target=target,
        parameters={
            "fill_value": cast(Any, fill_param),
            "matched_random_controls": matched_random_controls,
            "occluded_voxels": k_voxels,
        },
        seed=seed,
        case_ref=case_ref,
        baseline_description=baseline_desc,
    )
    return AnalysisResult(
        request=request,
        metrics=metrics,
        units=f"delta_{target.source}",
        assumptions=(
            "Constant-fill occlusion can push perturbed inputs outside the training distribution.",
            "Compare target_delta against matched random spatial controls before "
            "inferring specificity.",
        ),
        metadata={"model_name": adapter.spec.name, "adapter": adapter.spec.adapter},
    )


class OcclusionInterventionPlugin:
    """Plugin wrapper exposing :func:`run_occlusion_intervention` as an :class:`AnalysisPlugin`."""

    @property
    def name(self) -> str:
        """Canonical method identifier."""
        return "intervention.occlusion"

    def required_capabilities(self) -> frozenset[ModelCapability]:
        """Require only forward prediction capability."""
        return frozenset({ModelCapability.PREDICT})

    def run(
        self,
        adapter: ModelAdapter,
        image: SpatialImage | NDArray[Any] | Sequence[SpatialImage] | Mapping[str, SpatialImage],
        request: AnalysisRequest,
        *,
        occlusion_mask: NDArray[np.bool_] | None = None,
    ) -> AnalysisResult:
        """Execute occlusion intervention using ``occlusion_mask`` and ``request.parameters``."""
        if occlusion_mask is None:
            raise ContractViolationError(
                "OcclusionInterventionPlugin.run requires an explicit boolean occlusion_mask."
            )
        raw_fill: Any = request.parameters.get("fill_value", 0.0)
        raw_ctrls = request.parameters.get("matched_random_controls", 0)
        fill: float | Sequence[float]
        if isinstance(raw_fill, list | tuple):
            fill = cast(Sequence[float], raw_fill)
        elif isinstance(raw_fill, bool):
            raise ContractViolationError(f"fill_value must be finite numeric, got {raw_fill!r}.")
        elif isinstance(raw_fill, int | float):
            fill = float(raw_fill)
        else:
            fill = 0.0
        ctrls = int(raw_ctrls) if isinstance(raw_ctrls, int | float) else 0
        return run_occlusion_intervention(
            adapter,
            image,
            request.target,
            occlusion_mask,
            fill_value=fill,
            matched_random_controls=ctrls,
            seed=request.seed,
            case_ref=request.case_ref,
        )


def _edt_1d_plane(dist_sq: NDArray[np.float64], axis: int, spacing: float) -> None:
    """In-place exact 1D squared EDT vectorized across the perpendicular 2D plane."""
    n = int(dist_sq.shape[axis])
    if n <= 1:
        return
    s_sq = spacing * spacing
    src = dist_sq.copy()
    min_src = float(np.min(src))
    if not math.isfinite(min_src):
        return
    buf = np.empty_like(src)

    def _sl(start: int, stop: int) -> tuple[slice, ...]:
        slices = [slice(None), slice(None), slice(None)]
        slices[axis] = slice(start, stop)
        return tuple(slices)

    for d in range(1, n):
        d2 = s_sq * (d * d)
        max_out = float(np.max(dist_sq))
        if math.isfinite(max_out) and d2 >= max_out - min_src:
            break
        n_sub = n - d
        b = buf[_sl(0, n_sub)]
        np.add(src[_sl(0, n_sub)], d2, out=b)
        np.minimum(dist_sq[_sl(d, n)], b, out=dist_sq[_sl(d, n)])
        np.add(src[_sl(d, n)], d2, out=b)
        np.minimum(dist_sq[_sl(0, n_sub)], b, out=dist_sq[_sl(0, n_sub)])


def _edt_3d_numpy(
    mask_bool: NDArray[np.bool_],
    spacing: tuple[float, float, float],
) -> NDArray[np.float64]:
    """Exact pure-NumPy 3D anisotropic Euclidean distance transform (zeros at ``False``)."""
    if not np.any(mask_bool):
        return np.zeros(mask_bool.shape, dtype=np.float64)
    if np.all(mask_bool):
        return np.full(mask_bool.shape, math.inf, dtype=np.float64)

    dist_sq = np.where(mask_bool, math.inf, 0.0).astype(np.float64)
    for axis in range(3):
        _edt_1d_plane(dist_sq, axis, spacing[axis])
    return np.asarray(np.sqrt(dist_sq), dtype=np.float64)


def _distance_transform_edt_3d(
    mask_bool: NDArray[np.bool_],
    spacing: tuple[float, float, float],
) -> NDArray[np.float64]:
    """Compute physical-mm 3D EDT using lazy ``scipy.ndimage`` with pure-NumPy fallback."""
    try:
        ndimage: Any = importlib.import_module("scipy.ndimage")
    except ImportError:
        return _edt_3d_numpy(mask_bool, spacing)
    return np.asarray(ndimage.distance_transform_edt(mask_bool, sampling=spacing), dtype=np.float64)


def _shift_1d_float32(
    src: NDArray[np.float32],
    dst: NDArray[np.float32],
    axis: int,
    shift_val: float,
) -> None:
    """Apply a single separable 1D linear shift in float32 using contiguous slice blends."""
    n = int(src.shape[axis])
    dst.fill(np.float32(0.0))
    if n == 0 or shift_val <= -float(n) or shift_val >= float(n):
        return

    s_int = math.floor(shift_val)
    frac = shift_val - s_int
    if frac >= 1.0:
        s_int += 1
        frac = 0.0
    if frac == 0.0:
        if s_int == 0:
            np.copyto(dst, src)
            return
        dst_s = max(0, s_int)
        dst_e = min(n, s_int + n)
        if dst_s >= dst_e:
            return
        src_s = dst_s - s_int
        src_e = dst_e - s_int
        sl_d = [slice(None), slice(None), slice(None)]
        sl_s = [slice(None), slice(None), slice(None)]
        sl_d[axis] = slice(dst_s, dst_e)
        sl_s[axis] = slice(src_s, src_e)
        np.copyto(dst[tuple(sl_d)], src[tuple(sl_s)])
        return

    dst_s = max(0, s_int + 1)
    dst_e = min(n, s_int + n)
    # Match scipy.ndimage.shift when float64 rounding places dst_e - shift_val at n - 1.
    copy_top = 0 <= dst_e < n and (float(dst_e) - shift_val) <= float(n - 1)
    if dst_s >= dst_e and not copy_top:
        return
    if dst_s < dst_e:
        lo_s = dst_s - s_int - 1
        hi_s = dst_s - s_int
        w_lo = np.float32(frac)
        w_hi = np.float32(1.0 - frac)

        if axis == 0:
            tmp = np.empty(src.shape[1:], dtype=np.float32)
            for offset in range(dst_e - dst_s):
                np.multiply(src[lo_s + offset], w_lo, out=dst[dst_s + offset])
                np.multiply(src[hi_s + offset], w_hi, out=tmp)
                dst[dst_s + offset] += tmp
        elif axis == 1:
            len_y = dst_e - dst_s
            tmp = np.empty((len_y, src.shape[2]), dtype=np.float32)
            for z in range(src.shape[0]):
                d_view = dst[z, dst_s:dst_e, :]
                np.multiply(src[z, lo_s : lo_s + len_y, :], w_lo, out=d_view)
                np.multiply(src[z, hi_s : hi_s + len_y, :], w_hi, out=tmp)
                d_view += tmp
        else:
            len_x = dst_e - dst_s
            tmp = np.empty((src.shape[1], len_x), dtype=np.float32)
            for z in range(src.shape[0]):
                d_view = dst[z, :, dst_s:dst_e]
                np.multiply(src[z, :, lo_s : lo_s + len_x], w_lo, out=d_view)
                np.multiply(src[z, :, hi_s : hi_s + len_x], w_hi, out=tmp)
                d_view += tmp
    if copy_top:
        sl_top: list[slice | int] = [slice(None), slice(None), slice(None)]
        sl_src_top: list[slice | int] = [slice(None), slice(None), slice(None)]
        sl_top[axis] = dst_e
        sl_src_top[axis] = n - 1
        np.copyto(dst[tuple(sl_top)], src[tuple(sl_src_top)])


def _shift_trilinear_numpy(
    mask_bool: NDArray[np.bool_],
    vox_shift: tuple[float, float, float],
) -> NDArray[np.bool_]:
    """Pure-NumPy separable 3D trilinear shift matching ``cval=0.0`` and ``>= 0.5``."""
    shape = mask_bool.shape
    for ax in range(3):
        dim = shape[ax]
        if dim == 0 or vox_shift[ax] <= -float(dim) or vox_shift[ax] >= float(dim):
            return np.zeros(shape, dtype=np.bool_)

    active_axes = [ax for ax in range(3) if vox_shift[ax] != 0.0]
    if not active_axes:
        return mask_bool.copy()

    buf_a = mask_bool.astype(np.float32, copy=True)
    buf_b = np.empty_like(buf_a)
    for ax in active_axes:
        _shift_1d_float32(buf_a, buf_b, ax, vox_shift[ax])
        buf_a, buf_b = buf_b, buf_a
    return np.asarray(buf_a >= np.float32(0.5), dtype=np.bool_)


def _padded_mask_bbox_slices(
    mask_bool: NDArray[np.bool_],
    spacing: tuple[float, float, float],
    radius_mm: float,
) -> tuple[slice, slice, slice]:
    """Return tight mask bounding box padded by ``ceil(radius_mm / spacing) + 1`` voxels."""
    z_idx = np.flatnonzero(np.any(mask_bool, axis=(1, 2)))
    y_idx = np.flatnonzero(np.any(mask_bool, axis=(0, 2)))
    x_idx = np.flatnonzero(np.any(mask_bool, axis=(0, 1)))
    s0, s1, s2 = mask_bool.shape
    pad_z = math.ceil(radius_mm / spacing[0]) + 1
    pad_y = math.ceil(radius_mm / spacing[1]) + 1
    pad_x = math.ceil(radius_mm / spacing[2]) + 1
    return (
        slice(max(0, int(z_idx[0]) - pad_z), min(s0, int(z_idx[-1]) + 1 + pad_z)),
        slice(max(0, int(y_idx[0]) - pad_y), min(s1, int(y_idx[-1]) + 1 + pad_y)),
        slice(max(0, int(x_idx[0]) - pad_x), min(s2, int(x_idx[-1]) + 1 + pad_x)),
    )


def _shift_mask_trilinear(
    mask_bool: NDArray[np.bool_],
    vox_shift: tuple[float, float, float],
) -> NDArray[np.bool_]:
    """Shift a boolean 3D mask using lazy ``scipy.ndimage`` with pure-NumPy fallback."""
    try:
        ndimage: Any = importlib.import_module("scipy.ndimage")
    except ImportError:
        return _shift_trilinear_numpy(mask_bool, vox_shift)
    shifted = ndimage.shift(
        mask_bool.astype(np.float32),
        shift=vox_shift,
        order=1,
        mode="constant",
        cval=0.0,
    )
    return np.asarray(shifted >= 0.5, dtype=np.bool_)


@dataclass(frozen=True, slots=True)
class MaskPerturbationResult:
    """Result of a spacing-aware physical-millimeter 3D binary mask perturbation."""

    perturbed_mask: SpatialImage
    mode: PerturbMode
    radius_mm: float | None
    shift_mm: tuple[float, float, float] | None
    original_voxels: int
    perturbed_voxels: int
    volume_change_fraction: float | None
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize perturbation metadata and findings to a strict JSON-safe dictionary."""
        return {
            "geometry": self.perturbed_mask.geometry.to_dict(),
            "mode": self.mode,
            "radius_mm": _json_opt_float(self.radius_mm),
            "shift_mm": list(self.shift_mm) if self.shift_mm is not None else None,
            "original_voxels": self.original_voxels,
            "perturbed_voxels": self.perturbed_voxels,
            "volume_change_fraction": _json_opt_float(self.volume_change_fraction),
            "findings": [finding.to_dict() for finding in self.findings],
        }


def perturb_mask_mm(
    mask: SpatialImage,
    *,
    mode: PerturbMode,
    radius_mm: float = 2.0,
    shift_mm: tuple[float, float, float] | None = None,
    preserve_non_empty: bool = False,
) -> MaskPerturbationResult:
    """Perturb a 3D boolean ROI mask using physical-millimeter geometry spacing.

    Uses anisotropic Euclidean distance transform (``sampling=mask.geometry.spacing``)
    so isotropic margins are exact on both anisotropic and isotropic grids. Erosion
    pads all six volume faces with 1 voxel of ``False`` (``border_value=0``).

    Parameters
    ----------
    mask : SpatialImage
        Boolean 3D ROI mask with ``intensity_unit == "mask"`` and
        ``axes == ("slice", "row", "column")``.
    mode : Literal["dilate", "erode", "shift"]
        Physical perturbation operation.
    radius_mm : float, optional
        Non-negative isotropic margin in millimeters for ``"dilate"`` / ``"erode"``.
        Defaults to ``2.0``.
    shift_mm : tuple[float, float, float] | None, optional
        Required ``(dz_mm, dy_mm, dx_mm)`` shift vector in millimeters when
        ``mode == "shift"``.
    preserve_non_empty : bool, optional
        When ``True``, restore the original mask if erosion or shift empties the ROI
        (still emitting the warning finding). Defaults to ``False``.

    Returns
    -------
    MaskPerturbationResult
        Non-mutating perturbed mask with appended lineage, voxel delta, and findings.
    """
    if not isinstance(cast(Any, mask), SpatialImage):
        raise ContractViolationError("mask must be a SpatialImage instance.")
    if mask.array.dtype != np.dtype(np.bool_) or mask.intensity_unit != "mask":
        raise ContractViolationError(
            "perturb_mask_mm requires a boolean SpatialImage with intensity_unit='mask'."
        )
    if mask.geometry.axes != ("slice", "row", "column"):
        raise GeometryError(
            f"Expected mask axes ('slice', 'row', 'column'), got {mask.geometry.axes}."
        )
    if mode not in ("dilate", "erode", "shift"):
        raise InputError(f"Unsupported perturbation mode: {mode!r}.")

    m = np.asarray(mask.array, dtype=np.bool_)
    spacing = mask.geometry.spacing
    orig_vox = int(np.count_nonzero(m))
    findings: list[Finding] = []
    used_radius: float | None = None
    used_shift: tuple[float, float, float] | None = None

    if mode in ("dilate", "erode"):
        raw_r: Any = radius_mm
        if isinstance(raw_r, bool | np.bool_) or not isinstance(
            raw_r, int | float | np.integer | np.floating
        ):
            raise InputError(f"radius_mm must be a finite float >= 0, got {radius_mm!r}.")
        used_radius = float(raw_r.item() if isinstance(raw_r, np.generic) else raw_r)
        if not math.isfinite(used_radius) or used_radius < 0.0:
            raise InputError(f"radius_mm must be finite and >= 0, got {radius_mm!r}.")
    else:
        if shift_mm is None or len(shift_mm) != 3:
            raise InputError("shift_mm=(dz_mm, dy_mm, dx_mm) is required when mode='shift'.")
        s_list: list[float] = []
        for entry in shift_mm:
            raw_s: Any = entry
            if isinstance(raw_s, bool | np.bool_) or not isinstance(
                raw_s, int | float | np.integer | np.floating
            ):
                raise InputError(f"shift_mm entries must be finite floats, got {shift_mm!r}.")
            sval = float(raw_s.item() if isinstance(raw_s, np.generic) else raw_s)
            if not math.isfinite(sval):
                raise InputError(f"shift_mm entries must be finite floats, got {shift_mm!r}.")
            s_list.append(sval)
        used_shift = (s_list[0], s_list[1], s_list[2])

    if orig_vox == 0:
        findings.append(
            Finding(
                code="empty_input_mask",
                severity="warning",
                message="Input mask is empty; returning empty mask unchanged.",
            )
        )
        out = m.copy()
    elif mode == "dilate":
        assert used_radius is not None
        if used_radius == 0.0:
            out = m.copy()
        else:
            crop = _padded_mask_bbox_slices(m, spacing, used_radius)
            sub_m = m[crop]
            dist_out = _distance_transform_edt_3d(~sub_m, spacing)
            out = np.zeros_like(m)
            out[crop] = sub_m | (dist_out <= used_radius + 1e-9)
    elif mode == "erode":
        assert used_radius is not None
        if used_radius == 0.0:
            out = m.copy()
        else:
            crop = _padded_mask_bbox_slices(m, spacing, used_radius)
            sub_m = m[crop]
            padded = np.pad(sub_m, pad_width=1, mode="constant", constant_values=False)
            dist_in = _distance_transform_edt_3d(padded, spacing)[1:-1, 1:-1, 1:-1]
            out = np.zeros_like(m)
            out[crop] = sub_m & (dist_in > used_radius + 1e-9)
            if not np.any(out):
                findings.append(
                    Finding(
                        code="erosion_emptied_mask",
                        severity="warning",
                        message=f"Erosion by {used_radius:.2f} mm emptied the ROI mask.",
                    )
                )
                if preserve_non_empty:
                    out = m.copy()
    else:
        assert used_shift is not None
        vox_shift = (
            used_shift[0] / spacing[0],
            used_shift[1] / spacing[1],
            used_shift[2] / spacing[2],
        )
        out = _shift_mask_trilinear(m, vox_shift)
        if not np.any(out):
            findings.append(
                Finding(
                    code="shift_emptied_mask",
                    severity="warning",
                    message=f"Physical shift {used_shift} mm moved the ROI outside the volume.",
                )
            )
            if preserve_non_empty:
                out = m.copy()

    pert_vox = int(np.count_nonzero(out))
    vol_frac = float((pert_vox - orig_vox) / orig_vox) if orig_vox > 0 else None
    step = ProcessingStep(
        name="interventions.perturb_mask_mm",
        parameters={
            "mode": mode,
            "radius_mm": used_radius,
            "shift_mm": list(used_shift) if used_shift is not None else None,
            "spacing_mm": list(spacing),
            "preserve_non_empty": bool(preserve_non_empty),
            "original_voxels": orig_vox,
            "perturbed_voxels": pert_vox,
        },
    )
    perturbed_img = SpatialImage(
        array=np.asarray(out, dtype=np.bool_),
        geometry=mask.geometry,
        intensity_unit="mask",
        lineage=(*mask.lineage, step),
    )
    return MaskPerturbationResult(
        perturbed_mask=perturbed_img,
        mode=mode,
        radius_mm=used_radius,
        shift_mm=used_shift,
        original_voxels=orig_vox,
        perturbed_voxels=pert_vox,
        volume_change_fraction=vol_frac,
        findings=tuple(findings),
    )


@dataclass(frozen=True, slots=True)
class PerturbationStabilityResult:
    """Rank stability, ICC(A,1), delta distribution, and reclassification summary."""

    perturbation_name: str
    n_samples: int
    spearman_rho: float
    icc_agreement: float
    mean_abs_delta: float
    median_abs_delta: float
    p95_abs_delta: float
    max_abs_delta: float
    threshold: float | None
    n_reclassified: int | None
    reclassification_rate: float | None
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize perturbation stability metrics to a strict JSON-safe dictionary."""
        return {
            "perturbation_name": self.perturbation_name,
            "n_samples": self.n_samples,
            "spearman_rho": _json_opt_float(self.spearman_rho),
            "icc_agreement": _json_opt_float(self.icc_agreement),
            "mean_abs_delta": _json_opt_float(self.mean_abs_delta),
            "median_abs_delta": _json_opt_float(self.median_abs_delta),
            "p95_abs_delta": _json_opt_float(self.p95_abs_delta),
            "max_abs_delta": _json_opt_float(self.max_abs_delta),
            "threshold": _json_opt_float(self.threshold),
            "n_reclassified": self.n_reclassified,
            "reclassification_rate": _json_opt_float(self.reclassification_rate),
            "findings": [finding.to_dict() for finding in self.findings],
        }


def evaluate_perturbation_stability(
    baseline_scores: Sequence[float] | NDArray[Any],
    perturbed_scores: Sequence[float] | NDArray[Any],
    *,
    perturbation_name: str = "perturbed",
    threshold: float | None = None,
    min_spearman_warning: float = 0.85,
    max_reclassification_warning: float = 0.15,
) -> PerturbationStabilityResult:
    """Quantify prediction stability under physical contour or input perturbation.

    Parameters
    ----------
    baseline_scores, perturbed_scores : array_like
        Non-empty 1D equal-length finite numeric score vectors.
    perturbation_name : str, optional
        Label identifying the perturbation. Defaults to ``"perturbed"``.
    threshold : float | None, optional
        Optional decision threshold used to count binary reclassifications.
    min_spearman_warning : float, optional
        Lower bound on Spearman ``rho`` below which ``perturbation_rank_instability``
        is emitted. Defaults to ``0.85``.
    max_reclassification_warning : float, optional
        Reclassification rate threshold emitting ``perturbation_reclassification_high``.
        Defaults to ``0.15``.

    Returns
    -------
    PerturbationStabilityResult
        Rank correlation, ICC(A,1), absolute delta quantiles, reclassification, and findings.
    """
    if type(perturbation_name) is not str or not perturbation_name.strip():
        raise InputError("perturbation_name must be a non-empty string.")
    try:
        a = np.asarray(baseline_scores, dtype=np.float64)
        b = np.asarray(perturbed_scores, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"Scores must be numeric: {exc}") from exc

    if a.ndim != 1 or b.ndim != 1 or a.size != b.size or a.size == 0:
        raise InputError(
            "baseline_scores and perturbed_scores must be non-empty 1D arrays of equal length."
        )
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise InputError("Scores must contain only finite values.")

    deltas = np.abs(b - a)
    rho = spearman_rank_correlation(a, b)
    icc = icc_absolute_agreement(a, b)

    n_recl: int | None = None
    recl_rate: float | None = None
    thr_out: float | None = None
    findings: list[Finding] = []

    if threshold is not None:
        raw_thr: Any = threshold
        if isinstance(raw_thr, bool | np.bool_) or not isinstance(
            raw_thr, int | float | np.integer | np.floating
        ):
            raise InputError(f"threshold must be a finite scalar, got {threshold!r}.")
        thr_out = float(raw_thr.item() if isinstance(raw_thr, np.generic) else raw_thr)
        if not math.isfinite(thr_out):
            raise InputError(f"threshold must be finite, got {threshold!r}.")
        flips = (a >= thr_out) != (b >= thr_out)
        n_recl = int(np.count_nonzero(flips))
        recl_rate = float(n_recl / a.size)
        if recl_rate >= max_reclassification_warning:
            findings.append(
                Finding(
                    code="perturbation_reclassification_high",
                    severity="warning",
                    message=(
                        f"Perturbation '{perturbation_name}' reclassified {recl_rate * 100:.1f}% "
                        f"({n_recl}/{a.size}) across threshold {thr_out:.3f}."
                    ),
                )
            )

    if math.isfinite(rho) and rho < min_spearman_warning:
        findings.append(
            Finding(
                code="perturbation_rank_instability",
                severity="warning",
                message=(
                    f"Perturbation '{perturbation_name}' rank correlation fell to rho={rho:.3f} "
                    f"(< {min_spearman_warning:.2f})."
                ),
            )
        )

    return PerturbationStabilityResult(
        perturbation_name=perturbation_name,
        n_samples=int(a.size),
        spearman_rho=rho,
        icc_agreement=icc,
        mean_abs_delta=float(np.mean(deltas)),
        median_abs_delta=float(np.median(deltas)),
        p95_abs_delta=float(np.percentile(deltas, 95)),
        max_abs_delta=float(np.max(deltas)),
        threshold=thr_out,
        n_reclassified=n_recl,
        reclassification_rate=recl_rate,
        findings=tuple(findings),
    )


def summarize_feature_perturbation_stability(
    baseline_table: FeatureTable,
    perturbed_tables: Mapping[str, FeatureTable],
) -> dict[str, float]:
    """Compute worst-case minimum finite Spearman ``rho`` per feature across perturbations.

    The returned mapping plugs directly into
    :func:`pynumbra.analysis.signal_audit.audit_feature_signals` via
    ``perturbation_stability=...``.

    Parameters
    ----------
    baseline_table : FeatureTable
        Unperturbed reference feature matrix.
    perturbed_tables : Mapping[str, FeatureTable]
        One or more perturbed feature tables aligned on ``sample_ids`` and ``feature_names``.

    Returns
    -------
    dict[str, float]
        Per-feature minimum finite Spearman rank correlation across perturbations
        (features with no finite correlation under any perturbation are omitted).
    """
    if not isinstance(cast(Any, baseline_table), FeatureTable):
        raise ContractViolationError("baseline_table must be a FeatureTable instance.")
    if not perturbed_tables:
        raise InputError("perturbed_tables must contain at least one FeatureTable.")

    for name, table in perturbed_tables.items():
        if not isinstance(cast(Any, table), FeatureTable):
            raise ContractViolationError(
                f"perturbed_tables[{name!r}] must be a FeatureTable instance."
            )
        if table.sample_ids != baseline_table.sample_ids:
            raise ContractViolationError(
                f"perturbed_tables[{name!r}].sample_ids do not match baseline_table.sample_ids."
            )
        if table.feature_names != baseline_table.feature_names:
            raise ContractViolationError(
                f"perturbed_tables[{name!r}].feature_names do not match "
                "baseline_table.feature_names."
            )

    stability: dict[str, float] = {}
    for col_idx, feat_name in enumerate(baseline_table.feature_names):
        base_col = baseline_table.values[:, col_idx]
        rhos: list[float] = []
        for table in perturbed_tables.values():
            pert_col = table.values[:, col_idx]
            valid = np.isfinite(base_col) & np.isfinite(pert_col)
            if int(np.count_nonzero(valid)) < 3:
                continue
            rho = spearman_rank_correlation(base_col[valid], pert_col[valid])
            if math.isfinite(rho):
                rhos.append(rho)
        if rhos:
            stability[feat_name] = float(min(rhos))
    return stability
