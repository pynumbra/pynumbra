# SPDX-License-Identifier: Apache-2.0
"""Volumetric image and processing-lineage contracts."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.geometry import SpatialGeometry
from pynumbra.errors import ContractViolationError, GeometryError, InputError

__all__ = [
    "BoundingBox3D",
    "JSONValue",
    "NormMethod",
    "ProcessingStep",
    "SpatialImage",
    "compute_mask_bounding_box_mm",
    "crop_spatial_image",
    "crop_to_mask_mm",
    "normalize_intensity",
]

NormMethod = Literal["zscore", "minmax", "window_clip"]

JSONValue: TypeAlias = str | int | float | bool | list["JSONValue"] | dict[str, "JSONValue"] | None


def _to_json_value(value: Any) -> JSONValue:
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        return {str(k): _to_json_value(v) for k, v in mapping.items()}
    if isinstance(value, list | tuple):
        seq = cast(Sequence[Any], value)
        return [_to_json_value(v) for v in seq]
    raise ContractViolationError(
        f"ProcessingStep parameter value of type {type(value).__name__} is not JSON-serializable."
    )


@dataclass(frozen=True)
class ProcessingStep:
    """Recorded transformation or preprocessing step in an image's lineage.

    Parameters
    ----------
    name : str
        Namespaced step identifier (e.g., ``"dicom.modality_rescale"``).
    parameters : Mapping[str, Any]
        JSON-serializable parameters describing the step.
    """

    name: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        """Validate step name and normalize parameters to JSON-safe structures."""
        if not self.name or type(self.name) is not str:
            raise ContractViolationError("ProcessingStep.name must be a non-empty string.")
        normalized = {str(k): _to_json_value(v) for k, v in self.parameters.items()}
        object.__setattr__(self, "parameters", normalized)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the processing step to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "parameters": _to_json_value(self.parameters),
        }


@dataclass(frozen=True, eq=False)
class SpatialImage:
    """3D volumetric array paired with explicit physical geometry and provenance.

    Parameters
    ----------
    array : array_like
        3D numeric array in ``geometry.axes`` order (typically ``("slice", "row", "column")``).
        Stored internally as a read-only view without mutating the caller's input flags.
    geometry : SpatialGeometry
        Explicit spatial geometry contract matching ``array.shape``.
    intensity_unit : str
        Physical unit of the voxel intensities (e.g., ``"HU"``).
    lineage : tuple[ProcessingStep, ...], optional
        Ordered processing steps applied to construct this image.
    """

    array: NDArray[Any]
    geometry: SpatialGeometry
    intensity_unit: str
    lineage: tuple[ProcessingStep, ...] = ()

    def __post_init__(self) -> None:
        """Validate 3D shape alignment and freeze an internal read-only array view."""
        if not isinstance(cast(Any, self.geometry), SpatialGeometry):
            raise ContractViolationError("geometry must be a SpatialGeometry instance.")
        if type(self.intensity_unit) is not str or not self.intensity_unit:
            raise ContractViolationError("intensity_unit must be a non-empty string.")

        arr = np.asarray(self.array)
        if arr.ndim != 3:
            raise ContractViolationError(
                f"SpatialImage requires a 3D array, got {arr.ndim}D with shape {arr.shape}."
            )
        if arr.shape != self.geometry.shape:
            raise ContractViolationError(
                f"Array shape {arr.shape} does not match geometry shape {self.geometry.shape}."
            )
        view = arr.view()
        view.flags.writeable = False
        object.__setattr__(self, "array", view)
        object.__setattr__(self, "lineage", tuple(self.lineage))


@dataclass(frozen=True, slots=True)
class BoundingBox3D:
    """Half-open 3D voxel bounding box ``[start, stop)`` along ``(slice, row, column)``.

    Parameters
    ----------
    slice_start, slice_stop : int
        Half-open bounds along axis 0 (``slice``).
    row_start, row_stop : int
        Half-open bounds along axis 1 (``row``).
    col_start, col_stop : int
        Half-open bounds along axis 2 (``column``).
    margin_mm : tuple[float, float, float]
        Physical padding in millimeters along ``(slice, row, column)`` used to build the box.
    """

    slice_start: int
    slice_stop: int
    row_start: int
    row_stop: int
    col_start: int
    col_stop: int
    margin_mm: tuple[float, float, float]

    def __post_init__(self) -> None:
        """Validate non-empty half-open integer bounds and non-negative finite margins."""
        for name, start, stop in (
            ("slice", self.slice_start, self.slice_stop),
            ("row", self.row_start, self.row_stop),
            ("col", self.col_start, self.col_stop),
        ):
            if (
                isinstance(start, bool)
                or isinstance(stop, bool)
                or type(start) is not int
                or type(stop) is not int
            ):
                raise ContractViolationError(f"BoundingBox3D {name} bounds must be integers.")
            if start < 0 or stop <= start:
                raise ContractViolationError(
                    f"BoundingBox3D {name} bounds must satisfy 0 <= start < stop; "
                    f"got [{start}, {stop})."
                )
        if len(self.margin_mm) != 3:
            raise ContractViolationError("BoundingBox3D.margin_mm must be a 3-tuple.")
        normalized_margin: list[float] = []
        for entry in self.margin_mm:
            raw_m: Any = entry
            if isinstance(raw_m, bool | np.bool_) or not isinstance(
                raw_m, int | float | np.integer | np.floating
            ):
                raise ContractViolationError("margin_mm entries must be finite floats >= 0.")
            mval = float(raw_m.item() if isinstance(raw_m, np.generic) else raw_m)
            if not math.isfinite(mval) or mval < 0.0:
                raise ContractViolationError(
                    f"margin_mm entries must be finite and >= 0, got {mval!r}."
                )
            normalized_margin.append(mval)
        object.__setattr__(
            self,
            "margin_mm",
            (normalized_margin[0], normalized_margin[1], normalized_margin[2]),
        )

    @property
    def shape(self) -> tuple[int, int, int]:
        """Cropped 3D shape ``(n_slices, n_rows, n_cols)``."""
        return (
            self.slice_stop - self.slice_start,
            self.row_stop - self.row_start,
            self.col_stop - self.col_start,
        )

    def to_slices(self) -> tuple[slice, slice, slice]:
        """Return a 3-tuple of Python slices indexing ``(slice, row, column)``."""
        return (
            slice(self.slice_start, self.slice_stop),
            slice(self.row_start, self.row_stop),
            slice(self.col_start, self.col_stop),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the bounding box to a JSON-compatible dictionary."""
        return {
            "slice_range": [self.slice_start, self.slice_stop],
            "row_range": [self.row_start, self.row_stop],
            "col_range": [self.col_start, self.col_stop],
            "shape": list(self.shape),
            "margin_mm": list(self.margin_mm),
        }


def _as_3tuple_nonneg_mm(val: float | Sequence[float]) -> tuple[float, float, float]:
    if isinstance(val, bool | np.bool_):
        raise InputError(f"margin_mm must be a non-negative float or 3-tuple, got {val!r}.")
    if isinstance(val, int | float | np.integer | np.floating):
        fval = float(cast(float, val.item())) if isinstance(val, np.generic) else float(val)
        if not math.isfinite(fval) or fval < 0.0:
            raise InputError(f"margin_mm must be finite and >= 0, got {val!r}.")
        return (fval, fval, fval)
    seq = tuple(val)
    if len(seq) != 3:
        raise InputError("margin_mm must be a scalar or 3-tuple (slice, row, column).")
    out: list[float] = []
    for item in seq:
        raw_item: Any = item
        if isinstance(raw_item, bool | np.bool_) or not isinstance(
            raw_item, int | float | np.integer | np.floating
        ):
            raise InputError(f"margin_mm entries must be finite floats >= 0, got {item!r}.")
        fval = float(raw_item.item() if isinstance(raw_item, np.generic) else raw_item)
        if not math.isfinite(fval) or fval < 0.0:
            raise InputError(f"margin_mm entries must be finite and >= 0, got {item!r}.")
        out.append(fval)
    return (out[0], out[1], out[2])


def _require_aligned_mask(
    image: SpatialImage,
    mask: SpatialImage,
    *,
    affine_atol: float = 1e-4,
) -> NDArray[np.bool_]:
    if not isinstance(cast(Any, mask), SpatialImage):
        raise ContractViolationError("mask must be a SpatialImage instance.")
    if mask.array.dtype != np.dtype(np.bool_) or mask.intensity_unit != "mask":
        raise ContractViolationError(
            "mask must be a boolean SpatialImage with intensity_unit='mask'."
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
        raise GeometryError(
            f"image and mask affines do not align within {affine_atol} mm tolerance."
        )
    return np.asarray(mask.array, dtype=np.bool_)


_SAFE_FLOAT32_DTYPES: tuple[np.dtype[Any], ...] = (
    np.dtype(np.float16),
    np.dtype(np.float32),
    np.dtype(np.int8),
    np.dtype(np.uint8),
    np.dtype(np.int16),
    np.dtype(np.uint16),
)
_NORM_CHUNK_SLICES = 16


def _validate_window_bounds(window: tuple[float, float] | None) -> tuple[float, float] | None:
    if window is None:
        return None
    if len(window) != 2:
        raise InputError("window must be a 2-tuple (low, high).")
    lo_w = float(window[0])
    hi_w = float(window[1])
    if not math.isfinite(lo_w) or not math.isfinite(hi_w) or lo_w >= hi_w:
        raise InputError("window must contain finite bounds satisfying low < high.")
    return (lo_w, hi_w)


def _validate_clip_percentiles(
    clip_percentiles: tuple[float, float] | None,
) -> tuple[float, float] | None:
    if clip_percentiles is None:
        return None
    if len(clip_percentiles) != 2:
        raise InputError("clip_percentiles must be a 2-tuple (low_pct, high_pct).")
    p_lo = float(clip_percentiles[0])
    p_hi = float(clip_percentiles[1])
    if not (0.0 <= p_lo < p_hi <= 100.0):
        raise InputError("clip_percentiles must satisfy 0 <= low < high <= 100.")
    return (p_lo, p_hi)


_F32_MAX = float(np.finfo(np.float32).max)


def _f32_affine_safe(
    global_min: float,
    global_max: float,
    offset: float,
    scale: float,
) -> bool:
    """Return True when ``(x - offset) / scale`` is finite and accurate in float32."""
    if not (math.isfinite(offset) and math.isfinite(scale)):
        return False
    if abs(offset) > _F32_MAX or abs(scale) > _F32_MAX:
        return False
    offset32 = float(np.float32(offset))
    scale32 = float(np.float32(scale))
    if scale32 <= 0.0:
        return False
    if abs(offset32 - offset) > 1e-6 * scale:
        return False
    for extreme in (global_min, global_max):
        shifted = extreme - offset32
        if not math.isfinite(shifted) or abs(shifted) > _F32_MAX:
            return False
        scaled = shifted / scale32
        if not math.isfinite(scaled) or abs(scaled) > _F32_MAX:
            return False
    return True


def _normalize_intensity_float64(
    raw_arr: NDArray[Any],
    *,
    method: NormMethod,
    mask_arr: NDArray[np.bool_] | None,
    win_bounds: tuple[float, float] | None,
    pct_bounds: tuple[float, float] | None,
    zero_outside_mask: bool,
    stats: dict[str, Any],
) -> NDArray[np.float32]:
    """Memory-bounded float64 normalization writing chunked results to float32."""
    s0 = int(raw_arr.shape[0])
    if mask_arr is not None:
        region64 = np.asarray(raw_arr[mask_arr], dtype=np.float64)
        if not np.all(np.isfinite(region64)):
            raise InputError("Image intensities inside normalization region must be finite.")
    else:
        for z in range(s0):
            if not np.all(np.isfinite(raw_arr[z])):
                raise InputError("Image intensities inside normalization region must be finite.")
        region64 = None

    if win_bounds is not None:
        lo_w, hi_w = win_bounds
        if region64 is not None:
            np.clip(region64, lo_w, hi_w, out=region64)
        stats["window"] = [lo_w, hi_w]

    v_lo: float | None = None
    v_hi: float | None = None
    if pct_bounds is not None:
        p_lo, p_hi = pct_bounds
        if region64 is not None:
            pct_src = region64
        else:
            pct_src = np.asarray(raw_arr, dtype=np.float64)
            if win_bounds is not None:
                pct_src = np.clip(pct_src, win_bounds[0], win_bounds[1])
        v_lo, v_hi = (float(v) for v in np.percentile(pct_src, [p_lo, p_hi]))
        if region64 is not None:
            np.clip(region64, v_lo, v_hi, out=region64)
        stats["clip_percentiles"] = [p_lo, p_hi]
        stats["clip_bounds"] = [v_lo, v_hi]

    mu = 0.0
    sd = 1.0
    vmin = 0.0
    vmax = 1.0
    span = 1.0
    if method == "zscore":
        if region64 is not None:
            mu = float(np.mean(region64))
            sd = float(np.std(region64))
        else:
            total = int(raw_arr.size)
            acc_sum = 0.0
            for z0 in range(0, s0, _NORM_CHUNK_SLICES):
                z1 = min(z0 + _NORM_CHUNK_SLICES, s0)
                c = np.array(raw_arr[z0:z1], dtype=np.float64, copy=True)
                if win_bounds is not None:
                    np.clip(c, win_bounds[0], win_bounds[1], out=c)
                if v_lo is not None and v_hi is not None:
                    np.clip(c, v_lo, v_hi, out=c)
                acc_sum += float(np.sum(c))
            mu = acc_sum / float(total)
            acc_sq = 0.0
            for z0 in range(0, s0, _NORM_CHUNK_SLICES):
                z1 = min(z0 + _NORM_CHUNK_SLICES, s0)
                c = np.array(raw_arr[z0:z1], dtype=np.float64, copy=True)
                if win_bounds is not None:
                    np.clip(c, win_bounds[0], win_bounds[1], out=c)
                if v_lo is not None and v_hi is not None:
                    np.clip(c, v_lo, v_hi, out=c)
                c -= mu
                c *= c
                acc_sq += float(np.sum(c))
            sd = math.sqrt(acc_sq / float(total))
        if sd <= 1e-12:
            raise InputError("Standard deviation inside normalization region is zero.")
        stats["mean"] = mu
        stats["std"] = sd
    elif method == "minmax":
        if region64 is not None:
            vmin = float(np.min(region64))
            vmax = float(np.max(region64))
        else:
            vmin = math.inf
            vmax = -math.inf
            for z0 in range(0, s0, _NORM_CHUNK_SLICES):
                z1 = min(z0 + _NORM_CHUNK_SLICES, s0)
                c = np.array(raw_arr[z0:z1], dtype=np.float64, copy=True)
                if win_bounds is not None:
                    np.clip(c, win_bounds[0], win_bounds[1], out=c)
                if v_lo is not None and v_hi is not None:
                    np.clip(c, v_lo, v_hi, out=c)
                vmin = min(vmin, float(np.min(c)))
                vmax = max(vmax, float(np.max(c)))
        span = vmax - vmin
        if span <= 1e-12:
            raise InputError("Intensity range inside normalization region is zero.")
        stats["min"] = vmin
        stats["max"] = vmax

    out = np.empty(raw_arr.shape, dtype=np.float32)
    for z0 in range(0, s0, _NORM_CHUNK_SLICES):
        z1 = min(z0 + _NORM_CHUNK_SLICES, s0)
        c = np.array(raw_arr[z0:z1], dtype=np.float64, copy=True)
        if win_bounds is not None:
            np.clip(c, win_bounds[0], win_bounds[1], out=c)
        if v_lo is not None and v_hi is not None:
            np.clip(c, v_lo, v_hi, out=c)
        if method == "zscore":
            c -= mu
            c /= sd
        elif method == "minmax":
            c -= vmin
            c /= span
        if zero_outside_mask and mask_arr is not None:
            c[~mask_arr[z0:z1]] = 0.0
        out[z0:z1] = c.astype(np.float32)

    if zero_outside_mask and mask_arr is not None:
        stats["zero_outside_mask"] = True
    return out


def normalize_intensity(
    image: SpatialImage,
    *,
    method: NormMethod = "zscore",
    mask: SpatialImage | None = None,
    clip_percentiles: tuple[float, float] | None = None,
    window: tuple[float, float] | None = None,
    zero_outside_mask: bool = False,
    output_intensity_unit: str | None = None,
    affine_atol: float = 1e-4,
) -> SpatialImage:
    """Normalize a 3D :class:`SpatialImage` deterministically without mutating the input.

    When ``mask`` is provided, percentile clipping bounds and mean/std/min/max
    normalization statistics are computed strictly inside the foreground mask.

    Parameters
    ----------
    image : SpatialImage
        Input 3D scalar volume.
    method : Literal["zscore", "minmax", "window_clip"], optional
        Normalization transform. Defaults to ``"zscore"``.
    mask : SpatialImage | None, optional
        Optional co-registered boolean mask with ``intensity_unit == "mask"``.
    clip_percentiles : tuple[float, float] | None, optional
        Optional ``(low_pct, high_pct)`` with ``0 <= low_pct < high_pct <= 100``.
    window : tuple[float, float] | None, optional
        Optional intensity window ``(low, high)`` with ``low < high``.
    zero_outside_mask : bool, optional
        When ``True`` and ``mask`` is provided, set voxels outside ``mask`` to ``0.0``.
        Defaults to ``False``.
    output_intensity_unit : str | None, optional
        Explicit output ``intensity_unit`` override.
    affine_atol : float, optional
        Affine matching tolerance in mm when validating ``mask``. Defaults to ``1e-4``.

    Returns
    -------
    SpatialImage
        New ``float32`` volume preserving physical geometry with appended lineage.
    """
    if not isinstance(cast(Any, image), SpatialImage):
        raise ContractViolationError("image must be a SpatialImage instance.")
    if method not in ("zscore", "minmax", "window_clip"):
        raise InputError(f"Unsupported normalization method: {method!r}.")

    m: NDArray[np.bool_] | None = None
    if mask is not None:
        m = _require_aligned_mask(image, mask, affine_atol=affine_atol)
        if not np.any(m):
            raise InputError("Normalization mask must contain at least one foreground voxel.")

    win_bounds = _validate_window_bounds(window)
    pct_bounds = _validate_clip_percentiles(clip_percentiles)
    stats: dict[str, Any] = {"method": method, "masked": mask is not None}

    if method == "window_clip":
        default_unit = image.intensity_unit
    elif method == "zscore":
        default_unit = "zscore"
    else:
        default_unit = "normalized_0_1"

    raw_arr = np.asarray(image.array)
    if raw_arr.dtype in _SAFE_FLOAT32_DTYPES:
        x = np.array(raw_arr, dtype=np.float32, copy=True)
        if m is not None:
            if not np.all(np.isfinite(x[m])):
                raise InputError("Image intensities inside normalization region must be finite.")
        else:
            for z in range(x.shape[0]):
                if not np.all(np.isfinite(x[z])):
                    raise InputError(
                        "Image intensities inside normalization region must be finite."
                    )

        if win_bounds is not None:
            lo_w, hi_w = win_bounds
            np.clip(x, np.float32(lo_w), np.float32(hi_w), out=x)
            stats["window"] = [lo_w, hi_w]

        if pct_bounds is not None:
            p_lo, p_hi = pct_bounds
            pct_src = x if m is None else x[m]
            v_lo, v_hi = (float(v) for v in np.percentile(pct_src, [p_lo, p_hi]))
            np.clip(x, np.float32(v_lo), np.float32(v_hi), out=x)
            stats["clip_percentiles"] = [p_lo, p_hi]
            stats["clip_bounds"] = [v_lo, v_hi]

        use_fallback = False
        if method == "zscore":
            region = x if m is None else x[m]
            mu = float(np.mean(region, dtype=np.float64))
            sd = float(np.std(region, dtype=np.float64))
            if sd <= 1e-12:
                raise InputError("Standard deviation inside normalization region is zero.")
            global_min = float(np.min(x))
            global_max = float(np.max(x))
            if _f32_affine_safe(global_min, global_max, mu, sd):
                x -= np.float32(mu)
                x /= np.float32(sd)
                stats["mean"] = mu
                stats["std"] = sd
            else:
                use_fallback = True
        elif method == "minmax":
            region = x if m is None else x[m]
            vmin = float(np.min(region))
            vmax = float(np.max(region))
            span = vmax - vmin
            if span <= 1e-12:
                raise InputError("Intensity range inside normalization region is zero.")
            global_min = float(np.min(x))
            global_max = float(np.max(x))
            if _f32_affine_safe(global_min, global_max, vmin, span):
                x -= np.float32(vmin)
                x /= np.float32(span)
                stats["min"] = vmin
                stats["max"] = vmax
            else:
                use_fallback = True

        if use_fallback:
            fb_stats: dict[str, Any] = {"method": method, "masked": mask is not None}
            out_arr = _normalize_intensity_float64(
                raw_arr,
                method=method,
                mask_arr=m,
                win_bounds=win_bounds,
                pct_bounds=pct_bounds,
                zero_outside_mask=zero_outside_mask,
                stats=fb_stats,
            )
            stats = fb_stats
        else:
            if zero_outside_mask and m is not None:
                x[~m] = np.float32(0.0)
                stats["zero_outside_mask"] = True
            out_arr = x
    else:
        out_arr = _normalize_intensity_float64(
            raw_arr,
            method=method,
            mask_arr=m,
            win_bounds=win_bounds,
            pct_bounds=pct_bounds,
            zero_outside_mask=zero_outside_mask,
            stats=stats,
        )

    out_unit = output_intensity_unit if output_intensity_unit is not None else default_unit
    if type(out_unit) is not str or not out_unit.strip():
        raise ContractViolationError("output_intensity_unit must be a non-empty string.")

    step = ProcessingStep(name="image.normalize_intensity", parameters=stats)
    return SpatialImage(
        array=out_arr,
        geometry=image.geometry,
        intensity_unit=out_unit,
        lineage=(*image.lineage, step),
    )


def compute_mask_bounding_box_mm(
    mask: SpatialImage,
    *,
    margin_mm: float | Sequence[float] = 20.0,
) -> BoundingBox3D:
    """Compute a physical-mm padded 3D bounding box clamped to volume bounds.

    Parameters
    ----------
    mask : SpatialImage
        Boolean 3D ROI mask with ``intensity_unit == "mask"`` and
        ``axes == ("slice", "row", "column")``.
    margin_mm : float | Sequence[float], optional
        Isotropic scalar or ``(slice_mm, row_mm, col_mm)`` non-negative margin in mm.
        Defaults to ``20.0``.

    Returns
    -------
    BoundingBox3D
        Half-open bounding box in ``(slice, row, column)`` index order.
    """
    if not isinstance(cast(Any, mask), SpatialImage):
        raise ContractViolationError("mask must be a SpatialImage instance.")
    if mask.array.dtype != np.dtype(np.bool_) or mask.intensity_unit != "mask":
        raise ContractViolationError(
            "compute_mask_bounding_box_mm requires a bool SpatialImage with intensity_unit='mask'."
        )
    if mask.geometry.axes != ("slice", "row", "column"):
        raise GeometryError(
            f"Expected mask axes ('slice', 'row', 'column'), got {mask.geometry.axes}."
        )
    m_mm = _as_3tuple_nonneg_mm(margin_mm)
    m = np.asarray(mask.array, dtype=np.bool_)
    z_any = np.any(m, axis=(1, 2))
    if not np.any(z_any):
        raise InputError("Cannot compute bounding box for an empty mask.")
    y_any = np.any(m, axis=(0, 2))
    x_any = np.any(m, axis=(0, 1))
    z_idx = np.flatnonzero(z_any)
    y_idx = np.flatnonzero(y_any)
    x_idx = np.flatnonzero(x_any)

    spacing = mask.geometry.spacing
    mins = (int(z_idx[0]), int(y_idx[0]), int(x_idx[0]))
    maxs = (int(z_idx[-1]) + 1, int(y_idx[-1]) + 1, int(x_idx[-1]) + 1)
    pad_vox = [math.ceil(m_mm[i] / spacing[i]) for i in range(3)]
    starts = [max(0, mins[i] - pad_vox[i]) for i in range(3)]
    stops = [min(int(m.shape[i]), maxs[i] + pad_vox[i]) for i in range(3)]
    return BoundingBox3D(
        slice_start=starts[0],
        slice_stop=stops[0],
        row_start=starts[1],
        row_stop=stops[1],
        col_start=starts[2],
        col_stop=stops[2],
        margin_mm=m_mm,
    )


def crop_spatial_image(image: SpatialImage, bbox: BoundingBox3D) -> SpatialImage:
    """Crop a 3D :class:`SpatialImage` while preserving physical world coordinates exactly.

    Shifts ``geometry.affine[:3, 3]`` using PyNumbra's ``(a0, a1, a2)`` column order
    (``world = affine @ [slice_start, row_start, col_start, 1]^T``) so every cropped
    voxel maps to the identical millimeter world coordinate as before cropping.

    Parameters
    ----------
    image : SpatialImage
        Input 3D volume.
    bbox : BoundingBox3D
        Half-open bounding box contained inside ``image.geometry.shape``.

    Returns
    -------
    SpatialImage
        Cropped volume with updated affine origin and appended ``ProcessingStep`` lineage.
    """
    if not isinstance(cast(Any, image), SpatialImage):
        raise ContractViolationError("image must be a SpatialImage instance.")
    if not isinstance(cast(Any, bbox), BoundingBox3D):
        raise ContractViolationError("bbox must be a BoundingBox3D instance.")

    geom = image.geometry
    s0, s1, s2 = geom.shape
    if bbox.slice_stop > s0 or bbox.row_stop > s1 or bbox.col_stop > s2:
        raise GeometryError(
            f"BoundingBox3D bounds ({bbox.slice_stop}, {bbox.row_stop}, {bbox.col_stop}) "
            f"exceed image shape {geom.shape}."
        )

    cropped_arr = np.array(image.array[bbox.to_slices()], copy=True)
    new_affine = geom.affine.copy()
    offset = np.array([bbox.slice_start, bbox.row_start, bbox.col_start, 1.0], dtype=np.float64)
    new_affine[:3, 3] = (geom.affine @ offset)[:3]
    new_geom = SpatialGeometry(
        shape=bbox.shape,
        affine=new_affine,
        axes=geom.axes,
        coordinate_system=geom.coordinate_system,
        frame_of_reference_uid=geom.frame_of_reference_uid,
    )
    step = ProcessingStep(name="image.crop_spatial_image", parameters=bbox.to_dict())
    return SpatialImage(
        array=cropped_arr,
        geometry=new_geom,
        intensity_unit=image.intensity_unit,
        lineage=(*image.lineage, step),
    )


def crop_to_mask_mm(
    image: SpatialImage,
    mask: SpatialImage,
    *,
    margin_mm: float | Sequence[float] = 20.0,
    affine_atol: float = 1e-4,
) -> tuple[SpatialImage, SpatialImage]:
    """Crop a co-registered ``(image, mask)`` pair around the mask with ``margin_mm`` padding.

    Parameters
    ----------
    image : SpatialImage
        3D scalar volume.
    mask : SpatialImage
        Co-registered boolean 3D ROI mask with ``intensity_unit == "mask"``.
    margin_mm : float | Sequence[float], optional
        Isotropic scalar or 3-tuple non-negative margin in millimeters. Defaults to ``20.0``.
    affine_atol : float, optional
        Affine matching tolerance in mm. Defaults to ``1e-4``.

    Returns
    -------
    tuple[SpatialImage, SpatialImage]
        Pair ``(cropped_image, cropped_mask)`` with exact physical world coordinate preservation.
    """
    if not isinstance(cast(Any, image), SpatialImage):
        raise ContractViolationError("image must be a SpatialImage instance.")
    _ = _require_aligned_mask(image, mask, affine_atol=affine_atol)
    bbox = compute_mask_bounding_box_mm(mask, margin_mm=margin_mm)
    return crop_spatial_image(image, bbox), crop_spatial_image(mask, bbox)
