# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy pull-mapping spatial resampling with explicit transform lineage.

Resampling maps every target voxel index to continuous source coordinates via:

``src_index = inv(A_src) @ inv(T_src_to_tgt) @ A_tgt @ tgt_index``

Boolean/mask images strictly require nearest-neighbor interpolation to prevent
fabricating fractional or invalid label classes.
"""

from __future__ import annotations

from math import isfinite
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.core.longitudinal import compute_displacement_jacobian
from pynumbra.core.transforms import AffineTransform
from pynumbra.errors import ContractViolationError, GeometryError, InputError

__all__ = ["InterpolationMethod", "resample_image", "warp_image_dvf"]

InterpolationMethod = Literal["nearest", "linear"]
_BOUNDARY_EPS = 1e-9


def _default_fill_value(image: SpatialImage) -> float:
    if image.array.dtype == np.dtype(np.bool_) or image.intensity_unit == "mask":
        return 0.0
    if image.intensity_unit == "HU":
        return -1000.0
    return 0.0


def _pull_map_indices(
    src_geom: SpatialGeometry,
    tgt_geom: SpatialGeometry,
    transform: AffineTransform | None,
) -> NDArray[np.float64]:
    t_inv = np.eye(4, dtype=np.float64) if transform is None else transform.inverse().matrix
    composite = np.linalg.inv(src_geom.affine) @ t_inv @ tgt_geom.affine

    kk, jj, ii = np.meshgrid(
        np.arange(tgt_geom.shape[0], dtype=np.float64),
        np.arange(tgt_geom.shape[1], dtype=np.float64),
        np.arange(tgt_geom.shape[2], dtype=np.float64),
        indexing="ij",
    )
    # Linear combination avoids allocating a giant (K, J, I, 3) copy before matmul
    out = np.empty((*tgt_geom.shape, 3), dtype=np.float64)
    for axis in range(3):
        out[..., axis] = (
            composite[axis, 0] * kk
            + composite[axis, 1] * jj
            + composite[axis, 2] * ii
            + composite[axis, 3]
        )
    return out


def _resample_nearest(
    src: NDArray[np.generic],
    idx: NDArray[np.float64],
    fill_value: float,
) -> NDArray[np.generic]:
    rounded = np.rint(idx).astype(np.int64)
    in_bounds = (
        (idx[..., 0] >= -0.5 - _BOUNDARY_EPS)
        & (idx[..., 0] <= src.shape[0] - 0.5 + _BOUNDARY_EPS)
        & (idx[..., 1] >= -0.5 - _BOUNDARY_EPS)
        & (idx[..., 1] <= src.shape[1] - 0.5 + _BOUNDARY_EPS)
        & (idx[..., 2] >= -0.5 - _BOUNDARY_EPS)
        & (idx[..., 2] <= src.shape[2] - 0.5 + _BOUNDARY_EPS)
        & (rounded[..., 0] >= 0)
        & (rounded[..., 0] < src.shape[0])
        & (rounded[..., 1] >= 0)
        & (rounded[..., 1] < src.shape[1])
        & (rounded[..., 2] >= 0)
        & (rounded[..., 2] < src.shape[2])
    )
    fill_scalar = bool(fill_value) if src.dtype == np.dtype(np.bool_) else fill_value
    out = np.full(idx.shape[:3], fill_scalar, dtype=src.dtype)
    valid = rounded[in_bounds]
    out[in_bounds] = src[valid[:, 0], valid[:, 1], valid[:, 2]]
    return out


def _resample_linear(
    src: NDArray[np.generic],
    idx: NDArray[np.float64],
    fill_value: float,
) -> NDArray[np.float32]:
    s0, s1, s2 = src.shape
    in_bounds = (
        (idx[..., 0] >= -_BOUNDARY_EPS)
        & (idx[..., 0] <= (s0 - 1) + _BOUNDARY_EPS)
        & (idx[..., 1] >= -_BOUNDARY_EPS)
        & (idx[..., 1] <= (s1 - 1) + _BOUNDARY_EPS)
        & (idx[..., 2] >= -_BOUNDARY_EPS)
        & (idx[..., 2] <= (s2 - 1) + _BOUNDARY_EPS)
    )
    out = np.full(idx.shape[:3], fill_value, dtype=np.float32)
    if not np.any(in_bounds):
        return out

    src64 = np.asarray(src, dtype=np.float64)
    pts = idx[in_bounds]

    def _axis_brackets(
        coords: NDArray[np.float64], size: int
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
        if size == 1:
            zeros = np.zeros(coords.shape, dtype=np.int64)
            return zeros, zeros, np.zeros(coords.shape, dtype=np.float64)
        clamped = np.clip(coords, 0.0, float(size - 1))
        lo = np.minimum(np.floor(clamped).astype(np.int64), size - 2)
        hi = lo + 1
        frac = clamped - lo
        return lo, hi, frac

    k0, k1, wk = _axis_brackets(pts[:, 0], s0)
    j0, j1, wj = _axis_brackets(pts[:, 1], s1)
    i0, i1, wi = _axis_brackets(pts[:, 2], s2)

    acc = (
        (1.0 - wk) * (1.0 - wj) * (1.0 - wi) * src64[k0, j0, i0]
        + (1.0 - wk) * (1.0 - wj) * wi * src64[k0, j0, i1]
        + (1.0 - wk) * wj * (1.0 - wi) * src64[k0, j1, i0]
        + (1.0 - wk) * wj * wi * src64[k0, j1, i1]
        + wk * (1.0 - wj) * (1.0 - wi) * src64[k1, j0, i0]
        + wk * (1.0 - wj) * wi * src64[k1, j0, i1]
        + wk * wj * (1.0 - wi) * src64[k1, j1, i0]
        + wk * wj * wi * src64[k1, j1, i1]
    )
    out[in_bounds] = acc.astype(np.float32)
    return out


def resample_image(
    image: SpatialImage,
    target_geometry: SpatialGeometry,
    *,
    interpolation: InterpolationMethod | None = None,
    transform: AffineTransform | None = None,
    fill_value: float | None = None,
) -> SpatialImage:
    """Resample a 3D :class:`SpatialImage` onto ``target_geometry`` with lineage.

    Parameters
    ----------
    image : SpatialImage
        Source 3D volume (continuous intensities or boolean/discrete mask).
    target_geometry : SpatialGeometry
        Destination 3D voxel grid in the same physical coordinate system.
    interpolation : Literal["nearest", "linear"] | None, optional
        Resampling kernel. Defaults to ``"nearest"`` for masks (``intensity_unit="mask"``
        or ``dtype=bool``) and ``"linear"`` for continuous volumes. Passing
        ``"linear"`` on a mask raises :class:`~pynumbra.errors.ContractViolationError`.
    transform : AffineTransform | None, optional
        Optional physical world transform mapping source points to target points.
        Defaults to identity.
    fill_value : float | None, optional
        Constant value assigned to target voxels falling outside the source field
        of view. Defaults to ``-1000.0`` for ``"HU"`` and ``0.0`` (or ``False``)
        for masks, ``"Gy"``, and other units.

    Returns
    -------
    SpatialImage
        Resampled 3D image paired with ``target_geometry`` and an appended
        ``"spatial.resample"`` :class:`~pynumbra.core.image.ProcessingStep`.
    """
    is_mask = image.intensity_unit == "mask" or image.array.dtype == np.dtype(np.bool_)
    method: InterpolationMethod
    if interpolation is None:
        method = "nearest" if is_mask else "linear"
    else:
        if interpolation not in ("nearest", "linear"):
            raise ContractViolationError(
                f"interpolation must be 'nearest' or 'linear', got {interpolation!r}."
            )
        if is_mask and interpolation != "nearest":
            raise ContractViolationError(
                "Masks and boolean segmentations must use interpolation='nearest'; "
                "linear interpolation fabricates invalid intermediate label values."
            )
        method = interpolation

    if image.geometry.coordinate_system != target_geometry.coordinate_system:
        raise GeometryError(
            f"Source coordinate system ({image.geometry.coordinate_system}) does not match "
            f"target ({target_geometry.coordinate_system}); convert explicitly first."
        )
    if transform is not None and transform.coordinate_system != target_geometry.coordinate_system:
        raise GeometryError(
            f"Transform coordinate system ({transform.coordinate_system}) does not match "
            f"image geometry ({target_geometry.coordinate_system})."
        )

    pad = _default_fill_value(image) if fill_value is None else float(fill_value)
    if not isfinite(pad):
        raise ContractViolationError(f"fill_value must be finite, got {pad}.")

    idx = _pull_map_indices(image.geometry, target_geometry, transform)
    if method == "nearest":
        resampled = _resample_nearest(image.array, idx, pad)
    else:
        resampled = _resample_linear(image.array, idx, pad)

    step = ProcessingStep(
        name="spatial.resample",
        parameters={
            "interpolation": method,
            "fill_value": pad,
            "source_shape": list(image.geometry.shape),
            "target_shape": list(target_geometry.shape),
            "source_spacing_mm": list(image.geometry.spacing),
            "target_spacing_mm": list(target_geometry.spacing),
            "transform": transform.to_dict() if transform is not None else None,
            "inverse_exact": False,
        },
    )
    return SpatialImage(
        array=resampled,
        geometry=target_geometry,
        intensity_unit=image.intensity_unit,
        lineage=(*image.lineage, step),
    )


def warp_image_dvf(
    image: SpatialImage,
    displacement_field_mm: NDArray[Any],
    *,
    interpolation: InterpolationMethod | None = None,
    fill_value: float | None = None,
    require_non_folding: bool = True,
) -> SpatialImage:
    """Warp a 3D :class:`SpatialImage` using a pull-mapping displacement field (mm).

    For every target voxel ``(k, j, i)`` on ``image.geometry``, the source
    sampling index is ``(k + disp[0]/s_k, j + disp[1]/s_j, i + disp[2]/s_i)``,
    where ``disp`` has shape ``(3, S, R, C)`` in millimeters along the
    ``("slice", "row", "column")`` axes.
    """
    if not isinstance(cast(Any, image), SpatialImage):
        raise ContractViolationError("image must be a SpatialImage instance.")

    is_mask = image.intensity_unit == "mask" or image.array.dtype == np.dtype(np.bool_)
    method: InterpolationMethod
    if interpolation is None:
        method = "nearest" if is_mask else "linear"
    else:
        if interpolation not in ("nearest", "linear"):
            raise ContractViolationError(
                f"interpolation must be 'nearest' or 'linear', got {interpolation!r}."
            )
        if is_mask and interpolation != "nearest":
            raise ContractViolationError(
                "Masks and boolean segmentations must use interpolation='nearest'; "
                "linear interpolation fabricates invalid intermediate label values."
            )
        method = interpolation

    try:
        disp = np.asarray(displacement_field_mm, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(f"displacement_field_mm must be numeric: {exc}") from exc

    expected_shape = (3, *image.geometry.shape)
    if disp.shape != expected_shape:
        raise GeometryError(
            f"displacement_field_mm shape {disp.shape} must match {expected_shape}."
        )
    if not np.all(np.isfinite(disp)):
        raise InputError("displacement_field_mm must contain finite values only.")

    spacing = image.geometry.spacing
    jac_min: float | None = None
    if require_non_folding and all(dim >= 2 for dim in image.geometry.shape):
        jac = compute_displacement_jacobian(disp, spacing)
        jac_min = float(np.min(jac))
        if jac_min <= 0.0:
            raise GeometryError(
                f"Deformation field exhibits Jacobian folding (min det(J)={jac_min:.4g} <= 0); "
                "refusing image warp."
            )

    pad = _default_fill_value(image) if fill_value is None else float(fill_value)
    if not isfinite(pad):
        raise ContractViolationError(f"fill_value must be finite, got {pad}.")

    s0, s1, s2 = image.geometry.shape
    kk, jj, ii = np.meshgrid(
        np.arange(s0, dtype=np.float64),
        np.arange(s1, dtype=np.float64),
        np.arange(s2, dtype=np.float64),
        indexing="ij",
    )
    idx = np.empty((s0, s1, s2, 3), dtype=np.float64)
    idx[..., 0] = kk + disp[0] / spacing[0]
    idx[..., 1] = jj + disp[1] / spacing[1]
    idx[..., 2] = ii + disp[2] / spacing[2]

    warped = (
        _resample_nearest(image.array, idx, pad)
        if method == "nearest"
        else _resample_linear(image.array, idx, pad)
    )
    step = ProcessingStep(
        name="spatial.warp_dvf",
        parameters={
            "interpolation": method,
            "fill_value": pad,
            "require_non_folding": require_non_folding,
            "jacobian_min": jac_min,
            "shape": list(image.geometry.shape),
        },
    )
    return SpatialImage(
        array=warped,
        geometry=image.geometry,
        intensity_unit=image.intensity_unit,
        lineage=(*image.lineage, step),
    )
