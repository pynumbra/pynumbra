# SPDX-License-Identifier: Apache-2.0
"""3D segmentation evaluation metrics, surface distance, and spatial error maps."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core._metrics import point_set_nearest_distances
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.errors import ContractViolationError, GeometryError, InputError

__all__ = [
    "EmptyCaseStatus",
    "SegmentationMetrics",
    "build_error_map",
    "evaluate_segmentation",
    "extract_surface_voxels",
]

EmptyCaseStatus = Literal["non_empty", "both_empty", "pred_empty", "ref_empty"]


def _extract_masks_and_geometry(
    prediction: SpatialImage | NDArray[np.bool_],
    reference: SpatialImage | NDArray[np.bool_],
    spacing_mm: tuple[float, float, float] | None,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.bool_],
    SpatialGeometry | None,
    tuple[float, float, float],
    float,
]:
    if isinstance(prediction, SpatialImage) != isinstance(reference, SpatialImage):
        raise ContractViolationError(
            "prediction and reference must both be SpatialImage or both be raw 3D numpy arrays."
        )

    if isinstance(prediction, SpatialImage) and isinstance(reference, SpatialImage):
        gp = prediction.geometry
        gr = reference.geometry
        if gp.shape != gr.shape or gp.axes != gr.axes:
            raise GeometryError(
                f"Geometry shape/axes mismatch between prediction ({gp.shape}, {gp.axes}) "
                f"and reference ({gr.shape}, {gr.axes})."
            )
        if gp.coordinate_system != gr.coordinate_system:
            gr = gr.to_coordinate_system(gp.coordinate_system)
        if not np.allclose(gp.affine, gr.affine, atol=1e-4, rtol=0.0):
            raise GeometryError(
                "prediction and reference SpatialImage affines do not align within 1e-4 mm; "
                "resample onto a common grid before evaluating segmentation metrics."
            )
        pred_arr = np.asarray(prediction.array)
        ref_arr = np.asarray(reference.array)
        if pred_arr.dtype != np.dtype(np.bool_) or ref_arr.dtype != np.dtype(np.bool_):
            raise ContractViolationError(
                f"Expected bool masks, got prediction={pred_arr.dtype}, reference={ref_arr.dtype}."
            )
        if spacing_mm is not None:
            raise ContractViolationError(
                "Do not pass spacing_mm when evaluating SpatialImage inputs; geometry owns spacing."
            )
        voxel_vol_ml = abs(float(np.linalg.det(gp.affine[:3, :3]))) / 1000.0
        return pred_arr, ref_arr, gp, gp.spacing, voxel_vol_ml

    pred_np = np.asarray(prediction)
    ref_np = np.asarray(reference)
    if pred_np.ndim != 3 or ref_np.ndim != 3 or pred_np.shape != ref_np.shape:
        raise InputError(
            f"Expected matching 3D boolean arrays, got {pred_np.shape} and {ref_np.shape}."
        )
    if pred_np.dtype != np.dtype(np.bool_) or ref_np.dtype != np.dtype(np.bool_):
        raise ContractViolationError(
            f"Expected bool arrays, got prediction={pred_np.dtype}, reference={ref_np.dtype}."
        )
    if spacing_mm is None or len(spacing_mm) != 3:
        raise ContractViolationError(
            "Explicit positive spacing_mm=(slice_mm, row_mm, col_mm) is required for raw arrays."
        )
    sp = (float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2]))
    if any(not math.isfinite(s) or s <= 0.0 for s in sp):
        raise ContractViolationError(f"spacing_mm entries must be finite and > 0, got {sp}.")
    voxel_vol_ml = (sp[0] * sp[1] * sp[2]) / 1000.0
    return pred_np, ref_np, None, sp, voxel_vol_ml


def _tight_bbox_slices(mask: NDArray[np.bool_]) -> tuple[slice, slice, slice] | None:
    """Return tight half-open slices around foreground voxels using axis-any reductions."""
    z_any = np.any(mask, axis=(1, 2))
    if not np.any(z_any):
        return None
    y_any = np.any(mask, axis=(0, 2))
    x_any = np.any(mask, axis=(0, 1))
    z_idx = np.flatnonzero(z_any)
    y_idx = np.flatnonzero(y_any)
    x_idx = np.flatnonzero(x_any)
    return (
        slice(int(z_idx[0]), int(z_idx[-1]) + 1),
        slice(int(y_idx[0]), int(y_idx[-1]) + 1),
        slice(int(x_idx[0]), int(x_idx[-1]) + 1),
    )


def _extract_surface(
    mask: NDArray[np.bool_],
    spacing_mm: tuple[float, float, float],
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Extract 6-connected boundary voxel indices and exposed physical face areas (mm^2)."""
    bbox = _tight_bbox_slices(mask)
    if bbox is None:
        return np.empty((0, 3), dtype=np.intp), np.empty((0,), dtype=np.float64)
    sub = mask[bbox]
    s0, s1, s2 = spacing_mm
    face_areas = (s1 * s2, s0 * s2, s0 * s1)
    area_grid = np.zeros(sub.shape, dtype=np.float64)

    for axis in range(3):
        n_dim = sub.shape[axis]
        face_area = face_areas[axis]
        # Negative-direction neighbor check
        sl_curr = [slice(None)] * 3
        sl_prev = [slice(None)] * 3
        first_slice: list[slice | int] = [slice(None), slice(None), slice(None)]
        first_slice[axis] = 0
        area_grid[tuple(first_slice)] += np.where(sub[tuple(first_slice)], face_area, 0.0)
        if n_dim > 1:
            sl_curr[axis] = slice(1, n_dim)
            sl_prev[axis] = slice(0, n_dim - 1)
            exposed_neg = sub[tuple(sl_curr)] & ~sub[tuple(sl_prev)]
            area_grid[tuple(sl_curr)] += exposed_neg * face_area

        # Positive-direction neighbor check
        sl_curr2 = [slice(None)] * 3
        sl_next = [slice(None)] * 3
        last_slice: list[slice | int] = [slice(None), slice(None), slice(None)]
        last_slice[axis] = n_dim - 1
        area_grid[tuple(last_slice)] += np.where(sub[tuple(last_slice)], face_area, 0.0)
        if n_dim > 1:
            sl_curr2[axis] = slice(0, n_dim - 1)
            sl_next[axis] = slice(1, n_dim)
            exposed_pos = sub[tuple(sl_curr2)] & ~sub[tuple(sl_next)]
            area_grid[tuple(sl_curr2)] += exposed_pos * face_area

    coords = np.argwhere(area_grid > 0.0)
    areas = area_grid[coords[:, 0], coords[:, 1], coords[:, 2]]
    coords[:, 0] += int(bbox[0].start)
    coords[:, 1] += int(bbox[1].start)
    coords[:, 2] += int(bbox[2].start)
    return coords, areas


def _min_surface_distances(
    pts_a: NDArray[np.float64],
    pts_b: NDArray[np.float64],
    *,
    chunk_size: int = 512,
) -> NDArray[np.float64]:
    """Compute exact Euclidean distance from every point in ``pts_a`` to nearest in ``pts_b``."""
    try:
        spatial: Any = importlib.import_module("scipy.spatial")
    except ImportError:
        return point_set_nearest_distances(pts_a, pts_b, chunk_size=chunk_size)
    if pts_a.shape[0] == 0 or pts_b.shape[0] == 0:
        return point_set_nearest_distances(pts_a, pts_b, chunk_size=chunk_size)
    tree = spatial.cKDTree(pts_b)
    dists, _indices = tree.query(pts_a, k=1)
    return np.atleast_1d(np.asarray(dists, dtype=np.float64))


def extract_surface_voxels(
    mask: NDArray[np.bool_],
    spacing_mm: tuple[float, float, float],
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Extract 6-connected boundary voxel indices and exposed physical face areas (mm^2).

    Parameters
    ----------
    mask : numpy.ndarray
        3D boolean mask in ``("slice", "row", "column")`` order.
    spacing_mm : tuple[float, float, float]
        Positive voxel spacing ``(slice_mm, row_mm, col_mm)``.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Pair ``(coords, areas)`` where ``coords`` holds ``(z, y, x)`` surface voxel
        indices and ``areas`` holds total exposed face area per voxel in mm^2.
    """
    return _extract_surface(mask, spacing_mm)


def _inplane_contour_edge_lengths(
    mask: NDArray[np.bool_],
    spacing_mm: tuple[float, float, float],
) -> NDArray[np.float64]:
    """Compute slice-wise exposed 2D contour edge length (mm) at each mask voxel."""
    _sz, sy, sx = spacing_mm
    n_rows, n_cols = mask.shape[1], mask.shape[2]
    edge_grid = np.zeros(mask.shape, dtype=np.float64)

    # Exposed horizontal edges (along columns, length = sx mm)
    edge_grid[:, 0, :] += np.where(mask[:, 0, :], sx, 0.0)
    edge_grid[:, -1, :] += np.where(mask[:, -1, :], sx, 0.0)
    if n_rows > 1:
        edge_grid[:, 1:, :] += (mask[:, 1:, :] & ~mask[:, :-1, :]) * sx
        edge_grid[:, :-1, :] += (mask[:, :-1, :] & ~mask[:, 1:, :]) * sx

    # Exposed vertical edges (along rows, length = sy mm)
    edge_grid[:, :, 0] += np.where(mask[:, :, 0], sy, 0.0)
    edge_grid[:, :, -1] += np.where(mask[:, :, -1], sy, 0.0)
    if n_cols > 1:
        edge_grid[:, :, 1:] += (mask[:, :, 1:] & ~mask[:, :, :-1]) * sy
        edge_grid[:, :, :-1] += (mask[:, :, :-1] & ~mask[:, :, 1:]) * sy

    return edge_grid


def _coords_to_world_mm(
    coords_kji: NDArray[np.intp],
    geometry: SpatialGeometry | None,
    spacing_mm: tuple[float, float, float],
) -> NDArray[np.float64]:
    if geometry is not None:
        return geometry.index_to_world(coords_kji.astype(np.float64))
    sp = np.asarray(spacing_mm, dtype=np.float64)
    return coords_kji.astype(np.float64) * sp[None, :]


@dataclass(frozen=True)
class SegmentationMetrics:
    """Quantitative 3D overlap, physical surface distance, and volumetric metrics.

    All distances are reported in millimeters (mm) and volumes in milliliters (mL,
    equivalent to ``cm^3``). Non-finite values in JSON serialization are converted
    to ``None`` with affected field names listed in ``nonfinite_metrics``.
    """

    structure_name: str
    case_ref: CaseRef | None
    dice: float
    surface_dice: float
    tolerance_mm: float
    hd95_mm: float
    max_hausdorff_mm: float
    mean_surface_distance_mm: float
    pred_volume_ml: float
    ref_volume_ml: float
    volume_error_ml: float
    relative_volume_error: float
    tp_voxels: int
    fp_voxels: int
    fn_voxels: int
    empty_case_status: EmptyCaseStatus
    added_path_length_mm: float = 0.0
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize segmentation metrics cleanly without emitting JSON ``NaN``/``Inf``."""
        nonfinite: list[str] = []

        def _json_float(field_name: str, value: float) -> float | None:
            if not math.isfinite(value):
                nonfinite.append(field_name)
                return None
            return float(value)

        return {
            "structure_name": self.structure_name,
            "case": self.case_ref.to_dict() if self.case_ref is not None else None,
            "dice": _json_float("dice", self.dice),
            "surface_dice": _json_float("surface_dice", self.surface_dice),
            "tolerance_mm": float(self.tolerance_mm),
            "hd95_mm": _json_float("hd95_mm", self.hd95_mm),
            "max_hausdorff_mm": _json_float("max_hausdorff_mm", self.max_hausdorff_mm),
            "mean_surface_distance_mm": _json_float(
                "mean_surface_distance_mm", self.mean_surface_distance_mm
            ),
            "pred_volume_ml": float(self.pred_volume_ml),
            "ref_volume_ml": float(self.ref_volume_ml),
            "volume_error_ml": float(self.volume_error_ml),
            "relative_volume_error": _json_float(
                "relative_volume_error", self.relative_volume_error
            ),
            "tp_voxels": int(self.tp_voxels),
            "fp_voxels": int(self.fp_voxels),
            "fn_voxels": int(self.fn_voxels),
            "empty_case_status": self.empty_case_status,
            "added_path_length_mm": _json_float("added_path_length_mm", self.added_path_length_mm),
            "nonfinite_metrics": nonfinite,
            "findings": [f.to_dict() for f in self.findings],
        }


def evaluate_segmentation(
    prediction: SpatialImage | NDArray[np.bool_],
    reference: SpatialImage | NDArray[np.bool_],
    *,
    tolerance_mm: float = 2.0,
    spacing_mm: tuple[float, float, float] | None = None,
    structure_name: str = "target",
    case_ref: CaseRef | None = None,
) -> SegmentationMetrics:
    """Compute 3D volumetric Dice, physical-area-weighted Surface Dice, HD95, and volume error.

    Parameters
    ----------
    prediction : SpatialImage | ndarray
        Predicted 3D boolean segmentation mask in ``("slice", "row", "column")`` order.
    reference : SpatialImage | ndarray
        Reference 3D boolean ground-truth mask matching ``prediction`` geometry.
    tolerance_mm : float, optional
        Physical boundary agreement tolerance in mm for Surface Dice. Defaults to ``2.0``.
    spacing_mm : tuple[float, float, float] | None, optional
        Required when passing raw NumPy arrays (in ``(slice_mm, row_mm, col_mm)`` order);
        must be ``None`` when passing aligned :class:`SpatialImage` inputs.
    structure_name : str, optional
        Target ROI name recorded in results. Defaults to ``"target"``.
    case_ref : CaseRef | None, optional
        Optional pseudonymous case reference.
    """
    tol = float(tolerance_mm)
    if not math.isfinite(tol) or tol < 0.0:
        raise ContractViolationError(f"tolerance_mm must be finite and >= 0, got {tol}.")
    if type(structure_name) is not str or not structure_name.strip():
        raise ContractViolationError("structure_name must be a non-empty string.")

    pred_arr, ref_arr, geom, sp, voxel_vol_ml = _extract_masks_and_geometry(
        prediction, reference, spacing_mm
    )

    tp = int(np.count_nonzero(pred_arr & ref_arr))
    fp = int(np.count_nonzero(pred_arr & ~ref_arr))
    fn = int(np.count_nonzero(~pred_arr & ref_arr))
    pred_count = tp + fp
    ref_count = tp + fn

    pred_vol_ml = pred_count * voxel_vol_ml
    ref_vol_ml = ref_count * voxel_vol_ml
    vol_err_ml = pred_vol_ml - ref_vol_ml

    if pred_count == 0 and ref_count == 0:
        return SegmentationMetrics(
            structure_name=structure_name,
            case_ref=case_ref,
            dice=1.0,
            surface_dice=1.0,
            tolerance_mm=tol,
            hd95_mm=0.0,
            max_hausdorff_mm=0.0,
            mean_surface_distance_mm=0.0,
            pred_volume_ml=0.0,
            ref_volume_ml=0.0,
            volume_error_ml=0.0,
            relative_volume_error=0.0,
            tp_voxels=0,
            fp_voxels=0,
            fn_voxels=0,
            empty_case_status="both_empty",
            findings=(
                Finding(
                    code="both_masks_empty",
                    severity="info",
                    message=(
                        f"Both prediction and reference masks for {structure_name!r} are empty; "
                        "overlap metrics set to 1.0 and surface distances to 0.0 mm."
                    ),
                ),
            ),
        )

    if pred_count == 0 or ref_count == 0:
        empty_status: EmptyCaseStatus = "pred_empty" if pred_count == 0 else "ref_empty"
        rel_err = -1.0 if empty_status == "pred_empty" else math.inf
        apl_empty = 0.0
        if empty_status == "pred_empty":
            bbox_r_empty = _tight_bbox_slices(ref_arr)
            if bbox_r_empty is not None:
                apl_empty = float(np.sum(_inplane_contour_edge_lengths(ref_arr[bbox_r_empty], sp)))
        return SegmentationMetrics(
            structure_name=structure_name,
            case_ref=case_ref,
            dice=0.0,
            surface_dice=0.0,
            tolerance_mm=tol,
            hd95_mm=math.inf,
            max_hausdorff_mm=math.inf,
            mean_surface_distance_mm=math.inf,
            pred_volume_ml=pred_vol_ml,
            ref_volume_ml=ref_vol_ml,
            volume_error_ml=vol_err_ml,
            relative_volume_error=rel_err,
            tp_voxels=0,
            fp_voxels=fp,
            fn_voxels=fn,
            empty_case_status=empty_status,
            added_path_length_mm=apl_empty,
            findings=(
                Finding(
                    code="empty_mask_mismatch",
                    severity="warning",
                    message=(
                        f"One mask is empty ({empty_status}) for {structure_name!r}; "
                        "surface distance metrics are infinite."
                    ),
                ),
            ),
        )

    dice = (2.0 * tp) / float(2 * tp + fp + fn)
    rel_vol_err = (pred_vol_ml - ref_vol_ml) / ref_vol_ml

    coords_p, areas_p = _extract_surface(pred_arr, sp)
    coords_r, areas_r = _extract_surface(ref_arr, sp)
    pts_p = _coords_to_world_mm(coords_p, geom, sp)
    pts_r = _coords_to_world_mm(coords_r, geom, sp)

    d_p2r = _min_surface_distances(pts_p, pts_r)
    d_r2p = _min_surface_distances(pts_r, pts_p)

    total_area = float(np.sum(areas_p) + np.sum(areas_r))
    tol_guard = tol + 1e-9
    within_area = float(np.sum(areas_p[d_p2r <= tol_guard]) + np.sum(areas_r[d_r2p <= tol_guard]))
    surface_dice = within_area / total_area
    mean_sd = float(np.sum(areas_p * d_p2r) + np.sum(areas_r * d_r2p)) / total_area

    all_dists = np.concatenate([d_p2r, d_r2p])
    hd95 = float(np.percentile(all_dists, 95.0))
    max_hd = float(np.max(all_dists))

    bbox_r = _tight_bbox_slices(ref_arr)
    assert bbox_r is not None
    ref_edge_grid = _inplane_contour_edge_lengths(ref_arr[bbox_r], sp)
    ref_edges_at_boundary = ref_edge_grid[
        coords_r[:, 0] - int(bbox_r[0].start),
        coords_r[:, 1] - int(bbox_r[1].start),
        coords_r[:, 2] - int(bbox_r[2].start),
    ]
    added_path_length = float(np.sum(ref_edges_at_boundary[d_r2p > tol_guard]))

    return SegmentationMetrics(
        structure_name=structure_name,
        case_ref=case_ref,
        dice=dice,
        surface_dice=surface_dice,
        tolerance_mm=tol,
        hd95_mm=hd95,
        max_hausdorff_mm=max_hd,
        mean_surface_distance_mm=mean_sd,
        pred_volume_ml=pred_vol_ml,
        ref_volume_ml=ref_vol_ml,
        volume_error_ml=vol_err_ml,
        relative_volume_error=rel_vol_err,
        tp_voxels=tp,
        fp_voxels=fp,
        fn_voxels=fn,
        empty_case_status="non_empty",
        added_path_length_mm=added_path_length,
    )


def build_error_map(prediction: SpatialImage, reference: SpatialImage) -> SpatialImage:
    """Construct an aligned 3D categorical error map (``0=TN, 1=TP, 2=FP, 3=FN``)."""
    if not isinstance(cast(Any, prediction), SpatialImage) or not isinstance(
        cast(Any, reference), SpatialImage
    ):
        raise ContractViolationError(
            "build_error_map requires both prediction and reference to be SpatialImage instances."
        )
    pred_arr, ref_arr, geom, _sp, _vol = _extract_masks_and_geometry(prediction, reference, None)
    assert geom is not None

    error_arr = np.zeros(pred_arr.shape, dtype=np.int8)
    error_arr[pred_arr & ref_arr] = 1
    error_arr[pred_arr & ~ref_arr] = 2
    error_arr[~pred_arr & ref_arr] = 3

    step = ProcessingStep(
        name="evaluation.error_map",
        parameters={"codes": {"0": "TN", "1": "TP", "2": "FP", "3": "FN"}},
    )
    return SpatialImage(
        array=error_arr,
        geometry=geom,
        intensity_unit="error_code",
        lineage=(*prediction.lineage, step),
    )
