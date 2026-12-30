# SPDX-License-Identifier: Apache-2.0
"""Domain-agnostic 3D connected-component morphometry and physical-space geometry.

All arrays use the canonical PyNumbra ``("slice", "row", "column")`` axis order.
Physical distances are computed in world millimeters through
:meth:`pynumbra.core.geometry.SpatialGeometry.index_to_world`, so anisotropic and
oblique voxel grids are measured exactly. Lazy optional ``scipy`` kernels
(``scipy.ndimage.label``, ``scipy.spatial.ConvexHull``, ``scipy.spatial.cKDTree``)
are used only when installed; exact pure-NumPy fallbacks are always available.
"""

from __future__ import annotations

import hashlib
import importlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core._metrics import min_point_set_distance
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.image import BoundingBox3D, SpatialImage
from pynumbra.errors import ContractViolationError, GeometryError, InputError

__all__ = [
    "Connectivity",
    "InstanceMorphometryResult",
    "InstanceRecord",
    "analyze_mask_instances",
    "label_connected_components_3d",
]

Connectivity = Literal[6, 18, 26]

_MACROSCOPIC_HULL_THRESHOLD = 64
_DISTANCE_BLOCK_SIZE = 512
_RunTuple = tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]


def _validate_connectivity(connectivity: Any) -> Connectivity:
    value: Any = connectivity
    if isinstance(value, bool | np.bool_) or value not in (6, 18, 26):
        raise InputError(f"connectivity must be 6, 18, or 26, got {connectivity!r}.")
    return cast(Connectivity, int(value))


def _validate_affine_atol(affine_atol: float) -> float:
    raw: Any = affine_atol
    if isinstance(raw, bool | np.bool_) or not isinstance(
        raw, int | float | np.integer | np.floating
    ):
        raise InputError(f"affine_atol must be a positive finite float, got {affine_atol!r}.")
    tol = float(raw.item() if isinstance(raw, np.generic) else raw)
    if not math.isfinite(tol) or tol <= 0.0:
        raise InputError(f"affine_atol must be a positive finite float, got {affine_atol!r}.")
    return tol


def _validate_mask_image(image: Any, name: str) -> SpatialImage:
    if not isinstance(image, SpatialImage):
        raise ContractViolationError(f"{name} must be a SpatialImage instance.")
    if image.array.dtype != np.dtype(np.bool_) or image.intensity_unit != "mask":
        raise ContractViolationError(
            f"{name} must be a boolean SpatialImage with intensity_unit='mask'."
        )
    if image.geometry.axes != ("slice", "row", "column"):
        raise GeometryError(
            f"Expected {name} axes ('slice', 'row', 'column'), got {image.geometry.axes}."
        )
    return image


def _require_aligned_geometry(
    reference: SpatialGeometry,
    other: SpatialGeometry,
    *,
    name: str,
    affine_atol: float,
) -> None:
    if reference.shape != other.shape or reference.axes != other.axes:
        raise GeometryError(
            f"mask geometry {(reference.shape, reference.axes)} does not match "
            f"{name} {(other.shape, other.axes)}."
        )
    if reference.coordinate_system != other.coordinate_system:
        raise GeometryError(
            f"mask coordinate_system ({reference.coordinate_system}) does not match "
            f"{name} ({other.coordinate_system})."
        )
    if not np.allclose(reference.affine, other.affine, atol=affine_atol, rtol=0.0):
        raise GeometryError(
            f"{name} affine does not align with mask within {affine_atol} mm tolerance."
        )


def _union_run_rows(
    curr_runs: tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]],
    prev_runs: tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]],
    pad: int,
    parent: list[int],
) -> None:
    """Merge union-find components for overlapping/touching sorted X-runs."""
    c_starts, c_ends, c_ids = curr_runs
    p_starts, p_ends, p_ids = prev_runs
    i = 0
    j = 0
    na = int(c_ids.size)
    nb = int(p_ids.size)
    while i < na and j < nb:
        a0 = int(c_starts[i])
        a1 = int(c_ends[i])
        b0 = int(p_starts[j])
        b1 = int(p_ends[j])
        if b1 + pad <= a0:
            j += 1
        elif a1 + pad <= b0:
            i += 1
        else:
            ra = int(c_ids[i])
            while parent[ra] != ra:
                parent[ra] = parent[parent[ra]]
                ra = parent[ra]
            rb = int(p_ids[j])
            while parent[rb] != rb:
                parent[rb] = parent[parent[rb]]
                rb = parent[rb]
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb
            if a1 < b1:
                i += 1
            else:
                j += 1


def _label_connected_components_3d_numpy(
    mask_array: NDArray[np.bool_],
    connectivity: int,
) -> tuple[NDArray[np.int32], int]:
    """Label 3D boolean components with exact 2-pass run-length union-find.

    Labels are assigned in ascending ``(z, y, x)`` first-voxel discovery order and
    form the same connected-component partition as ``scipy.ndimage.label`` for
    6-, 18-, and 26-connectivity.
    """
    shape = mask_array.shape
    if not bool(np.any(mask_array)):
        return np.zeros(shape, dtype=np.int32), 0

    s0, s1 = int(shape[0]), int(shape[1])
    pad_same_z = 0 if connectivity == 6 else 1
    pad_prev_z_same_y = 0 if connectivity == 6 else 1
    pad_prev_z_diag_y: int | None
    if connectivity == 6:
        pad_prev_z_diag_y = None
    elif connectivity == 18:
        pad_prev_z_diag_y = 0
    else:
        pad_prev_z_diag_y = 1

    parent: list[int] = [0]
    next_run_id = 1
    # Store runs per slice only for prev and curr slices (O(2D slice) memory).
    prev_slice_runs: dict[int, _RunTuple] = {}
    recorded_rows: list[tuple[int, int, _RunTuple]] = []

    for z in range(s0):
        sl = mask_array[z]
        y_active = np.flatnonzero(np.any(sl, axis=1))
        if y_active.size == 0:
            prev_slice_runs = {}
            continue

        curr_slice_runs: dict[int, _RunTuple] = {}
        for y_val in y_active:
            y = int(y_val)
            row = sl[y]
            padded_row = np.empty(row.size + 2, dtype=np.int8)
            padded_row[0] = 0
            padded_row[1:-1] = row
            padded_row[-1] = 0
            edges = np.diff(padded_row)
            starts = np.flatnonzero(edges == 1).astype(np.int32)
            ends = np.flatnonzero(edges == -1).astype(np.int32)
            n_runs = int(starts.size)
            ids = np.arange(next_run_id, next_run_id + n_runs, dtype=np.int32)
            parent.extend(range(next_run_id, next_run_id + n_runs))
            next_run_id += n_runs
            curr_runs = (starts, ends, ids)
            curr_slice_runs[y] = curr_runs
            recorded_rows.append((z, y, curr_runs))

            # Union with (z, y - 1)
            prev_y = curr_slice_runs.get(y - 1)
            if prev_y is not None:
                _union_run_rows(curr_runs, prev_y, pad_same_z, parent)

            # Union with (z - 1, y)
            prev_z_same = prev_slice_runs.get(y)
            if prev_z_same is not None:
                _union_run_rows(curr_runs, prev_z_same, pad_prev_z_same_y, parent)

            # Union with (z - 1, y - 1) and (z - 1, y + 1) for 18/26 connectivity
            if pad_prev_z_diag_y is not None:
                if y > 0:
                    prev_z_up = prev_slice_runs.get(y - 1)
                    if prev_z_up is not None:
                        _union_run_rows(curr_runs, prev_z_up, pad_prev_z_diag_y, parent)
                if y + 1 < s1:
                    prev_z_dn = prev_slice_runs.get(y + 1)
                    if prev_z_dn is not None:
                        _union_run_rows(curr_runs, prev_z_dn, pad_prev_z_diag_y, parent)

        prev_slice_runs = curr_slice_runs

    # Second pass: assign contiguous component labels in ascending discovery order.
    remap = np.zeros(next_run_id, dtype=np.int32)
    next_label = 0
    for run_id in range(1, next_run_id):
        root = run_id
        while parent[root] != root:
            root = parent[root]
        parent[run_id] = root
        final_id = int(remap[root])
        if final_id == 0:
            next_label += 1
            final_id = next_label
            remap[root] = final_id
        remap[run_id] = final_id

    labels = np.zeros(shape, dtype=np.int32)
    for z, y, (starts, ends, ids) in recorded_rows:
        row_out = labels[z, y]
        for idx in range(int(ids.size)):
            row_out[int(starts[idx]) : int(ends[idx])] = remap[int(ids[idx])]
    return labels, next_label


def _find_label_bboxes_numpy(
    label_map: NDArray[np.int32],
    max_label: int,
) -> dict[int, tuple[slice, slice, slice]]:
    """Compute tight bounding boxes for labels ``1..max_label`` in a single slice-wise pass."""
    n = max_label + 1
    s0, s1, s2 = label_map.shape
    z_min = np.full(n, s0, dtype=np.int32)
    z_max = np.full(n, -1, dtype=np.int32)
    y_min = np.full(n, s1, dtype=np.int32)
    y_max = np.full(n, -1, dtype=np.int32)
    x_min = np.full(n, s2, dtype=np.int32)
    x_max = np.full(n, -1, dtype=np.int32)

    for z in range(s0):
        sl = label_map[z]
        ys, xs = np.nonzero(sl)
        if ys.size == 0:
            continue
        lbls = sl[ys, xs]
        u = np.unique(lbls)
        z_min[u] = np.minimum(z_min[u], z)
        z_max[u] = z
        np.minimum.at(y_min, lbls, ys)
        np.maximum.at(y_max, lbls, ys)
        np.minimum.at(x_min, lbls, xs)
        np.maximum.at(x_max, lbls, xs)

    result: dict[int, tuple[slice, slice, slice]] = {}
    for lbl in range(1, n):
        if int(z_max[lbl]) >= 0:
            result[lbl] = (
                slice(int(z_min[lbl]), int(z_max[lbl]) + 1),
                slice(int(y_min[lbl]), int(y_max[lbl]) + 1),
                slice(int(x_min[lbl]), int(x_max[lbl]) + 1),
            )
    return result


def _find_label_bboxes(
    label_map: NDArray[np.int32],
    max_label: int,
) -> dict[int, tuple[slice, slice, slice]]:
    """Compute tight bounding boxes for labels ``1..max_label`` using SciPy or NumPy."""
    if max_label <= 0:
        return {}
    try:
        ndimage: Any = importlib.import_module("scipy.ndimage")
    except ImportError:
        return _find_label_bboxes_numpy(label_map, max_label)
    objs = ndimage.find_objects(label_map, max_label=max_label)
    result: dict[int, tuple[slice, slice, slice]] = {}
    for idx, obj in enumerate(objs, start=1):
        if obj is not None:
            result[idx] = (obj[0], obj[1], obj[2])
    return result


def _label_with_scipy_or_fallback(
    mask_array: NDArray[np.bool_],
    connectivity: Connectivity,
) -> tuple[NDArray[np.int32], int]:
    try:
        ndimage: Any = importlib.import_module("scipy.ndimage")
    except ImportError:
        return _label_connected_components_3d_numpy(mask_array, connectivity)
    rank = {6: 1, 18: 2, 26: 3}[connectivity]
    structure = np.asarray(ndimage.generate_binary_structure(3, rank), dtype=np.int32)
    raw_labels, raw_count = ndimage.label(mask_array, structure=structure)
    return np.asarray(raw_labels, dtype=np.int32), int(raw_count)


def _reindex_labels(
    raw_labels: NDArray[np.int32],
    raw_count: int,
) -> tuple[NDArray[np.int32], int]:
    """Re-index labels by descending voxel count, tie-breaking by ascending centroid."""
    if raw_count <= 0:
        return np.zeros(raw_labels.shape, dtype=np.int32), 0

    n = raw_count + 1
    s0, s1, s2 = raw_labels.shape
    plane_size = s1 * s2
    counts = np.zeros(n, dtype=np.int64)
    sums_z = np.zeros(n, dtype=np.float64)
    sums_y = np.zeros(n, dtype=np.float64)
    sums_x = np.zeros(n, dtype=np.float64)
    min_flat = np.full(n, int(raw_labels.size), dtype=np.int64)

    for z in range(s0):
        sl_flat = raw_labels[z].ravel()
        nz = np.flatnonzero(sl_flat)
        if nz.size == 0:
            continue
        fg_labels = np.asarray(sl_flat[nz], dtype=np.intp)
        c_z = np.bincount(fg_labels, minlength=n)
        counts += c_z
        sums_z += float(z) * c_z
        ys = (nz // s2).astype(np.float64)
        xs = (nz % s2).astype(np.float64)
        sums_y += np.bincount(fg_labels, weights=ys, minlength=n)
        sums_x += np.bincount(fg_labels, weights=xs, minlength=n)
        flat_pos = nz.astype(np.int64) + z * plane_size
        np.minimum.at(min_flat, fg_labels, flat_pos)

    ranked: list[tuple[tuple[int, float, float, float, int], int]] = []
    for label_id in range(1, raw_count + 1):
        count = int(counts[label_id])
        if count <= 0:
            continue
        cz = float(sums_z[label_id]) / count
        cy = float(sums_y[label_id]) / count
        cx = float(sums_x[label_id]) / count
        key = (-count, cz, cy, cx, int(min_flat[label_id]))
        ranked.append((key, label_id))
    ranked.sort(key=lambda entry: entry[0])

    remap = np.zeros(raw_count + 1, dtype=np.int32)
    for new_id, (_key, old_id) in enumerate(ranked, start=1):
        remap[old_id] = new_id
    return np.asarray(remap[raw_labels], dtype=np.int32), len(ranked)


def label_connected_components_3d(
    mask_array: NDArray[np.bool_],
    *,
    connectivity: Connectivity = 26,
) -> tuple[NDArray[np.int32], int]:
    """Label 3D boolean connected components in ``("slice", "row", "column")`` order.

    Uses lazy ``scipy.ndimage.label`` with a 3x3x3 structuring element when
    ``scipy`` is installed, and an exact pure-NumPy/Python 2-pass 3D run-length
    union-find fallback otherwise. Labels ``1..K`` are re-indexed deterministically
    by descending voxel count with ties broken by ascending ``(z, y, x)`` centroid,
    then by ascending flat voxel index; background is ``0``.

    Parameters
    ----------
    mask_array : numpy.ndarray
        3D boolean foreground array in ``("slice", "row", "column")`` order.
    connectivity : Literal[6, 18, 26], optional
        Face (6), face+edge (18), or full (26) neighbor connectivity.
        Defaults to ``26``.

    Returns
    -------
    tuple[numpy.ndarray, int]
        Pair ``(labels, count)`` where ``labels`` is an ``int32`` array with
        labels ``1..count`` and ``count`` is the number of connected components.
    """
    raw = np.asarray(mask_array)
    if raw.dtype != np.dtype(np.bool_):
        raise ContractViolationError(f"mask_array must have bool dtype, got {raw.dtype}.")
    if raw.ndim != 3:
        raise ContractViolationError(f"mask_array must be 3D, got shape {raw.shape}.")
    arr = np.asarray(raw, dtype=np.bool_)
    conn = _validate_connectivity(connectivity)
    if not bool(np.any(arr)):
        return np.zeros(arr.shape, dtype=np.int32), 0
    raw_labels, raw_count = _label_with_scipy_or_fallback(arr, conn)
    return _reindex_labels(raw_labels, raw_count)


def _surface_voxel_mask(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return the 6-connected boundary voxels of a 3D boolean array."""
    if mask.size == 0 or not bool(np.any(mask)):
        return np.zeros(mask.shape, dtype=np.bool_)
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    all_face_neighbors = (
        padded[:-2, 1:-1, 1:-1]
        & padded[2:, 1:-1, 1:-1]
        & padded[1:-1, :-2, 1:-1]
        & padded[1:-1, 2:, 1:-1]
        & padded[1:-1, 1:-1, :-2]
        & padded[1:-1, 1:-1, 2:]
    )
    return np.asarray(mask & ~all_face_neighbors, dtype=np.bool_)


def _surface_indices(mask: NDArray[np.bool_]) -> NDArray[np.intp]:
    """Extract full-volume ``(z, y, x)`` indices of surface voxels within a tight sub-box."""
    z_any = np.any(mask, axis=(1, 2))
    if not bool(np.any(z_any)):
        return np.zeros((0, 3), dtype=np.intp)
    z_idx = np.flatnonzero(z_any)
    y_idx = np.flatnonzero(np.any(mask, axis=(0, 2)))
    x_idx = np.flatnonzero(np.any(mask, axis=(0, 1)))
    starts = np.array([int(z_idx[0]), int(y_idx[0]), int(x_idx[0])], dtype=np.intp)
    sub = mask[
        starts[0] : int(z_idx[-1]) + 1,
        starts[1] : int(y_idx[-1]) + 1,
        starts[2] : int(x_idx[-1]) + 1,
    ]
    local = cast(NDArray[np.intp], np.argwhere(_surface_voxel_mask(sub)))
    return np.asarray(local + starts[None, :], dtype=np.intp)


def _world_points(indices: NDArray[np.intp], geometry: SpatialGeometry) -> NDArray[np.float64]:
    return geometry.index_to_world(np.asarray(indices, dtype=np.float64))


def _max_pairwise_distance_numpy(points: NDArray[np.float64]) -> float:
    """Compute the maximum Euclidean pairwise distance with bounded-memory blocks."""
    n_points = int(points.shape[0])
    if n_points <= 1:
        return 0.0
    anchor = points[0].copy()
    shifted = points - anchor
    sq_norms = np.sum(shifted * shifted, axis=1)
    best_sq = 0.0
    block = _DISTANCE_BLOCK_SIZE
    for i_start in range(0, n_points, block):
        i_end = min(i_start + block, n_points)
        a_chunk = shifted[i_start:i_end]
        a_sq = sq_norms[i_start:i_end]
        for j_start in range(i_start, n_points, block):
            j_end = min(j_start + block, n_points)
            b_chunk = shifted[j_start:j_end]
            sq = np.maximum(
                0.0,
                a_sq[:, None] + sq_norms[j_start:j_end][None, :] - 2.0 * (a_chunk @ b_chunk.T),
            )
            block_max = float(np.max(sq))
            if block_max > best_sq:
                best_sq = block_max
    return float(math.sqrt(max(0.0, best_sq)))


def _max_pairwise_distance(points: NDArray[np.float64]) -> float:
    """Compute the exact 3D Feret diameter over point centers, hull-reduced when possible."""
    n_points = int(points.shape[0])
    if n_points <= 1:
        return 0.0
    reduced = points
    if n_points > _MACROSCOPIC_HULL_THRESHOLD:
        try:
            spatial: Any = importlib.import_module("scipy.spatial")
        except ImportError:
            spatial = None
        if spatial is not None:
            try:
                hull = spatial.ConvexHull(points)
                vertices = np.asarray(hull.vertices, dtype=np.intp)
                if vertices.size > 0:
                    reduced = points[vertices]
            except Exception:
                # Degenerate or coplanar point sets have no 3D hull; use all points.
                reduced = points
    return _max_pairwise_distance_numpy(reduced)


def _min_world_distance(points_a: NDArray[np.float64], points_b: NDArray[np.float64]) -> float:
    """Compute exact minimum Euclidean distance (mm) between two world-coordinate sets."""
    if points_a.shape[0] == 0 or points_b.shape[0] == 0:
        raise InputError("Cannot compute distance between empty surface point sets.")
    try:
        spatial: Any = importlib.import_module("scipy.spatial")
    except ImportError:
        return min_point_set_distance(points_a, points_b)
    tree = spatial.cKDTree(points_b)
    dists, _indices = tree.query(points_a, k=1)
    return float(np.min(np.asarray(dists, dtype=np.float64)))


@dataclass(frozen=True, slots=True)
class InstanceRecord:
    """Physical-space morphometry for one connected 3D mask instance.

    Parameters
    ----------
    instance_id : int
        Contiguous label identifier ``1..K`` matching ``label_map``.
    voxel_count : int
        Number of foreground voxels in the instance.
    volume_mm3 : float
        Physical volume in cubic millimeters.
    volume_cc : float
        Physical volume in cubic centimeters (``volume_mm3 / 1000``).
    max_diameter_mm : float
        Exact 3D physical Feret diameter (mm) between surface-voxel centers.
    equivalent_spherical_diameter_mm : float
        Diameter (mm) of a sphere with equal physical volume.
    centroid_index : tuple[float, float, float]
        Mean voxel index ``(slice, row, column)`` of the instance.
    centroid_world_mm : tuple[float, float, float]
        Physical centroid ``(x, y, z)`` in mm in the geometry coordinate system.
    bounding_box : BoundingBox3D
        Tight half-open index bounding box with zero physical margin.
    nearest_neighbor_mm : float | None
        Minimum surface-to-surface distance (mm) to another retained instance, or
        ``None`` when fewer than two instances exist.
    structure_distances_mm : Mapping[str, float]
        Read-only mapping from reference-structure name to minimum physical
        surface-to-surface distance (mm); ``0.0`` when the structure overlaps any
        instance voxel.
    """

    instance_id: int
    voxel_count: int
    volume_mm3: float
    volume_cc: float
    max_diameter_mm: float
    equivalent_spherical_diameter_mm: float
    centroid_index: tuple[float, float, float]
    centroid_world_mm: tuple[float, float, float]
    bounding_box: BoundingBox3D
    nearest_neighbor_mm: float | None
    structure_distances_mm: Mapping[str, float]

    def __post_init__(self) -> None:
        """Validate scalar invariants and freeze distance mappings read-only."""
        if isinstance(self.instance_id, bool) or type(self.instance_id) is not int:
            raise ContractViolationError("InstanceRecord.instance_id must be an integer.")
        if self.instance_id < 1:
            raise ContractViolationError("InstanceRecord.instance_id must be >= 1.")
        if isinstance(self.voxel_count, bool) or type(self.voxel_count) is not int:
            raise ContractViolationError("InstanceRecord.voxel_count must be an integer.")
        if self.voxel_count < 1:
            raise ContractViolationError("InstanceRecord.voxel_count must be >= 1.")
        for attr in (
            "volume_mm3",
            "volume_cc",
            "max_diameter_mm",
            "equivalent_spherical_diameter_mm",
        ):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or val < 0.0:
                raise ContractViolationError(
                    f"InstanceRecord.{attr} must be finite and >= 0, got {val!r}."
                )
            object.__setattr__(self, attr, val)
        for attr in ("centroid_index", "centroid_world_mm"):
            values = tuple(float(v) for v in getattr(self, attr))
            if len(values) != 3 or any(not math.isfinite(v) for v in values):
                raise ContractViolationError(
                    f"InstanceRecord.{attr} must be a finite 3-tuple, got {values!r}."
                )
            object.__setattr__(self, attr, (values[0], values[1], values[2]))
        if not isinstance(cast(Any, self.bounding_box), BoundingBox3D):
            raise ContractViolationError("InstanceRecord.bounding_box must be a BoundingBox3D.")
        if self.nearest_neighbor_mm is not None:
            nn = float(self.nearest_neighbor_mm)
            if not math.isfinite(nn) or nn < 0.0:
                raise ContractViolationError(
                    "InstanceRecord.nearest_neighbor_mm must be finite and >= 0 or None."
                )
            object.__setattr__(self, "nearest_neighbor_mm", nn)
        frozen: dict[str, float] = {}
        for key, value in self.structure_distances_mm.items():
            if type(key) is not str or not key.strip():
                raise ContractViolationError(
                    "InstanceRecord.structure_distances_mm keys must be non-empty strings."
                )
            dist = float(value)
            if not math.isfinite(dist) or dist < 0.0:
                raise ContractViolationError(
                    "InstanceRecord.structure_distances_mm values must be finite and >= 0."
                )
            frozen[key] = dist
        object.__setattr__(self, "structure_distances_mm", MappingProxyType(frozen))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the instance record to a JSON-safe dictionary without raw arrays."""
        return {
            "instance_id": int(self.instance_id),
            "voxel_count": int(self.voxel_count),
            "volume_mm3": float(self.volume_mm3),
            "volume_cc": float(self.volume_cc),
            "max_diameter_mm": float(self.max_diameter_mm),
            "equivalent_spherical_diameter_mm": float(self.equivalent_spherical_diameter_mm),
            "centroid_index": [float(v) for v in self.centroid_index],
            "centroid_world_mm": [float(v) for v in self.centroid_world_mm],
            "bounding_box": self.bounding_box.to_dict(),
            "nearest_neighbor_mm": (
                float(self.nearest_neighbor_mm) if self.nearest_neighbor_mm is not None else None
            ),
            "structure_distances_mm": {
                key: float(value) for key, value in self.structure_distances_mm.items()
            },
        }


@dataclass(frozen=True, eq=False, slots=True)
class InstanceMorphometryResult:
    """Aggregate multi-instance 3D morphometry with metadata-only JSON serialization.

    All distances are in millimeters (mm) and volumes in cubic millimeters (mm^3)
    and cubic centimeters (cc = 1000 mm^3). ``label_map`` stores retained instance
    labels ``1..instance_count`` (background ``0``) and is serialized in
    :meth:`to_dict` as ``{shape, dtype, sha256}`` metadata only.

    Parameters
    ----------
    instances : tuple[InstanceRecord, ...]
        Retained instance records ordered by descending voxel count.
    label_map : numpy.ndarray
        3D ``int32`` label array matching the analyzed mask geometry.
    connectivity : Literal[6, 18, 26]
        Connectivity used for component labeling.
    min_voxels : int
        Minimum voxel count required to retain a component.
    filtered_instance_count : int
        Number of components dropped for having fewer than ``min_voxels`` voxels.
    instance_count : int
        Number of retained instances.
    total_volume_mm3, total_volume_cc : float
        Summed physical volume of retained instances.
    max_instance_volume_cc : float
        Volume of the largest retained instance (``0.0`` if empty).
    max_instance_diameter_mm : float
        Feret diameter of the largest retained instance (``0.0`` if empty).
    min_inter_instance_distance_mm : float | None
        Minimum surface-to-surface distance between any two retained instances, or
        ``None`` when fewer than two instances exist.
    container_volume_cc : float | None
        Physical volume of ``container_mask`` when supplied, else ``None``.
    container_volume_fraction : float | None
        Ratio ``total_volume_cc / container_volume_cc`` when a non-empty container
        is supplied, else ``None``.
    min_structure_distances_mm : Mapping[str, float]
        Read-only mapping from reference-structure name to the minimum distance
        across all retained instances (empty when no instances are retained).
    findings : tuple[Finding, ...]
        Structured diagnostic findings.
    """

    instances: tuple[InstanceRecord, ...]
    label_map: NDArray[np.int32]
    connectivity: Connectivity
    min_voxels: int
    filtered_instance_count: int
    instance_count: int
    total_volume_mm3: float
    total_volume_cc: float
    max_instance_volume_cc: float
    max_instance_diameter_mm: float
    min_inter_instance_distance_mm: float | None
    container_volume_cc: float | None
    container_volume_fraction: float | None
    min_structure_distances_mm: Mapping[str, float]
    findings: tuple[Finding, ...]

    def __post_init__(self) -> None:
        """Validate invariants and freeze the label map and mappings read-only."""
        object.__setattr__(self, "instances", tuple(self.instances))
        object.__setattr__(self, "connectivity", _validate_connectivity(self.connectivity))
        if isinstance(self.min_voxels, bool) or type(self.min_voxels) is not int:
            raise ContractViolationError("InstanceMorphometryResult.min_voxels must be an int.")
        if self.min_voxels < 1:
            raise ContractViolationError("InstanceMorphometryResult.min_voxels must be >= 1.")
        for attr in ("filtered_instance_count", "instance_count"):
            val = getattr(self, attr)
            if isinstance(val, bool) or type(val) is not int or val < 0:
                raise ContractViolationError(
                    f"InstanceMorphometryResult.{attr} must be a non-negative integer."
                )
        if self.instance_count != len(self.instances):
            raise ContractViolationError(
                "InstanceMorphometryResult.instance_count must equal len(instances)."
            )
        label_arr = np.array(self.label_map, dtype=np.int32, copy=True)
        if label_arr.ndim != 3:
            raise ContractViolationError(
                f"InstanceMorphometryResult.label_map must be 3D, got shape {label_arr.shape}."
            )
        label_arr.flags.writeable = False
        object.__setattr__(self, "label_map", label_arr)
        for attr in (
            "total_volume_mm3",
            "total_volume_cc",
            "max_instance_volume_cc",
            "max_instance_diameter_mm",
        ):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or val < 0.0:
                raise ContractViolationError(
                    f"InstanceMorphometryResult.{attr} must be finite and >= 0."
                )
            object.__setattr__(self, attr, val)
        if self.min_inter_instance_distance_mm is not None:
            dist = float(self.min_inter_instance_distance_mm)
            if not math.isfinite(dist) or dist < 0.0:
                raise ContractViolationError(
                    "InstanceMorphometryResult.min_inter_instance_distance_mm must be finite >= 0."
                )
            object.__setattr__(self, "min_inter_instance_distance_mm", dist)
        if self.container_volume_cc is not None:
            cvol = float(self.container_volume_cc)
            if not math.isfinite(cvol) or cvol < 0.0:
                raise ContractViolationError("container_volume_cc must be finite and >= 0.")
            object.__setattr__(self, "container_volume_cc", cvol)
        if self.container_volume_fraction is not None:
            frac = float(self.container_volume_fraction)
            if not math.isfinite(frac) or frac < 0.0:
                raise ContractViolationError("container_volume_fraction must be finite and >= 0.")
            object.__setattr__(self, "container_volume_fraction", frac)
        frozen: dict[str, float] = {}
        for key, value in self.min_structure_distances_mm.items():
            if type(key) is not str or not key.strip():
                raise ContractViolationError(
                    "min_structure_distances_mm keys must be non-empty strings."
                )
            dist = float(value)
            if not math.isfinite(dist) or dist < 0.0:
                raise ContractViolationError(
                    "min_structure_distances_mm values must be finite and >= 0."
                )
            frozen[key] = dist
        object.__setattr__(self, "min_structure_distances_mm", MappingProxyType(frozen))
        object.__setattr__(self, "findings", tuple(self.findings))

    def to_dict(self) -> dict[str, Any]:
        """Serialize full morphometry to JSON with metadata-only ``label_map`` summary."""
        arr = self.label_map
        digest = hashlib.sha256()
        digest.update(b"pynumbra-instance-labels-v1\0")
        shape_str = ",".join(str(int(dim)) for dim in arr.shape)
        digest.update(f"{arr.dtype.str}\0{shape_str}\0".encode("ascii"))
        digest.update(np.ascontiguousarray(arr, dtype="<i4").tobytes())
        return {
            "instances": [record.to_dict() for record in self.instances],
            "label_map": {
                "shape": [int(dim) for dim in arr.shape],
                "dtype": str(arr.dtype),
                "sha256": digest.hexdigest(),
            },
            "connectivity": int(self.connectivity),
            "min_voxels": int(self.min_voxels),
            "filtered_instance_count": int(self.filtered_instance_count),
            "instance_count": int(self.instance_count),
            "total_volume_mm3": float(self.total_volume_mm3),
            "total_volume_cc": float(self.total_volume_cc),
            "max_instance_volume_cc": float(self.max_instance_volume_cc),
            "max_instance_diameter_mm": float(self.max_instance_diameter_mm),
            "min_inter_instance_distance_mm": (
                float(self.min_inter_instance_distance_mm)
                if self.min_inter_instance_distance_mm is not None
                else None
            ),
            "container_volume_cc": (
                float(self.container_volume_cc) if self.container_volume_cc is not None else None
            ),
            "container_volume_fraction": (
                float(self.container_volume_fraction)
                if self.container_volume_fraction is not None
                else None
            ),
            "min_structure_distances_mm": {
                key: float(value) for key, value in self.min_structure_distances_mm.items()
            },
            "findings": [finding.to_dict() for finding in self.findings],
        }

    def to_metric_dict(self) -> dict[str, float | None]:
        """Return flat scalar metrics suitable for decision-policy evaluation."""
        metrics: dict[str, float | None] = {
            "instance_count": float(self.instance_count),
            "total_volume_cc": float(self.total_volume_cc),
            "total_volume_mm3": float(self.total_volume_mm3),
            "max_instance_volume_cc": float(self.max_instance_volume_cc),
            "max_instance_diameter_mm": float(self.max_instance_diameter_mm),
            "min_inter_instance_distance_mm": (
                float(self.min_inter_instance_distance_mm)
                if self.min_inter_instance_distance_mm is not None
                else None
            ),
            "container_volume_cc": (
                float(self.container_volume_cc) if self.container_volume_cc is not None else None
            ),
            "container_volume_fraction": (
                float(self.container_volume_fraction)
                if self.container_volume_fraction is not None
                else None
            ),
        }
        for name, dist in self.min_structure_distances_mm.items():
            metrics[f"min_distance_to_{name}_mm"] = float(dist)
        return metrics


class _InstanceScratch(NamedTuple):
    instance_id: int
    voxel_count: int
    volume_mm3: float
    volume_cc: float
    max_diameter_mm: float
    equivalent_spherical_diameter_mm: float
    centroid_index: tuple[float, float, float]
    centroid_world_mm: tuple[float, float, float]
    bounding_box: BoundingBox3D
    surface_world: NDArray[np.float64]


def _build_instance_scratch(
    label_map: NDArray[np.int32],
    instance_id: int,
    geometry: SpatialGeometry,
    voxel_volume_mm3: float,
    *,
    bbox_slices: tuple[slice, slice, slice] | None = None,
) -> _InstanceScratch:
    if bbox_slices is not None:
        z0, z1 = int(bbox_slices[0].start), int(bbox_slices[0].stop)
        y0, y1 = int(bbox_slices[1].start), int(bbox_slices[1].stop)
        x0, x1 = int(bbox_slices[2].start), int(bbox_slices[2].stop)
        sub_mask = np.asarray(label_map[bbox_slices] == instance_id, dtype=np.bool_)
        local_coords = cast(NDArray[np.intp], np.argwhere(sub_mask))
        starts = np.array([z0, y0, x0], dtype=np.intp)
        stops = np.array([z1, y1, x1], dtype=np.intp)
    else:
        inst_mask = np.asarray(label_map == instance_id, dtype=np.bool_)
        coords_full = cast(NDArray[np.intp], np.argwhere(inst_mask))
        starts = coords_full.min(axis=0)
        stops = coords_full.max(axis=0) + 1
        sub_mask = inst_mask[starts[0] : stops[0], starts[1] : stops[1], starts[2] : stops[2]]
        local_coords = coords_full - starts[None, :]

    voxel_count = int(local_coords.shape[0])
    bbox = BoundingBox3D(
        slice_start=int(starts[0]),
        slice_stop=int(stops[0]),
        row_start=int(starts[1]),
        row_stop=int(stops[1]),
        col_start=int(starts[2]),
        col_stop=int(stops[2]),
        margin_mm=(0.0, 0.0, 0.0),
    )
    local_surface = cast(NDArray[np.intp], np.argwhere(_surface_voxel_mask(sub_mask)))
    surface_idx = np.asarray(local_surface + starts[None, :], dtype=np.intp)
    surface_world = _world_points(surface_idx, geometry)
    volume_mm3 = float(voxel_count) * voxel_volume_mm3
    esd = ((6.0 * volume_mm3) / math.pi) ** (1.0 / 3.0)
    centroid_arr = np.mean(local_coords.astype(np.float64), axis=0) + starts.astype(np.float64)
    centroid_index = (float(centroid_arr[0]), float(centroid_arr[1]), float(centroid_arr[2]))
    centroid_world_arr = geometry.index_to_world(np.asarray(centroid_index, dtype=np.float64))
    centroid_world = (
        float(centroid_world_arr[0]),
        float(centroid_world_arr[1]),
        float(centroid_world_arr[2]),
    )
    return _InstanceScratch(
        instance_id=instance_id,
        voxel_count=voxel_count,
        volume_mm3=volume_mm3,
        volume_cc=volume_mm3 / 1000.0,
        max_diameter_mm=_max_pairwise_distance(surface_world),
        equivalent_spherical_diameter_mm=esd,
        centroid_index=centroid_index,
        centroid_world_mm=centroid_world,
        bounding_box=bbox,
        surface_world=surface_world,
    )


def analyze_mask_instances(
    mask: SpatialImage,
    *,
    container_mask: SpatialImage | None = None,
    reference_structures: Mapping[str, SpatialImage] | None = None,
    connectivity: Connectivity = 26,
    min_voxels: int = 1,
    affine_atol: float = 1e-4,
) -> InstanceMorphometryResult:
    """Extract 3D connected components and compute physical-space instance morphometry.

    Distances are exact Euclidean distances in millimeters between physical
    surface-voxel centers, computed through ``mask.geometry.index_to_world`` so
    anisotropic and oblique grids are handled without approximation.

    Parameters
    ----------
    mask : SpatialImage
        Boolean 3D mask with ``intensity_unit == "mask"`` and axes
        ``("slice", "row", "column")``.
    container_mask : SpatialImage | None, optional
        Optional aligned boolean container mask used to compute container volume
        and detect instances outside the container.
    reference_structures : Mapping[str, SpatialImage] | None, optional
        Optional aligned non-empty boolean reference structures for per-instance
        minimum physical surface-to-surface distance measurement.
    connectivity : Literal[6, 18, 26], optional
        Connected-component neighbor connectivity. Defaults to ``26``.
    min_voxels : int, optional
        Minimum component voxel count to retain. Defaults to ``1``.
    affine_atol : float, optional
        Positive affine alignment tolerance in mm. Defaults to ``1e-4``.

    Returns
    -------
    InstanceMorphometryResult
        Instance records, filtered label map, aggregate metrics, and findings.
    """
    mask_img = _validate_mask_image(mask, "mask")
    tol = _validate_affine_atol(affine_atol)
    conn = _validate_connectivity(connectivity)
    if isinstance(min_voxels, bool) or type(min_voxels) is not int:
        raise InputError(f"min_voxels must be an integer >= 1, got {min_voxels!r}.")
    if min_voxels < 1:
        raise InputError(f"min_voxels must be >= 1, got {min_voxels!r}.")

    geometry = mask_img.geometry
    mask_bool = np.asarray(mask_img.array, dtype=np.bool_)

    container_img: SpatialImage | None = None
    if container_mask is not None:
        container_img = _validate_mask_image(container_mask, "container_mask")
        _require_aligned_geometry(
            geometry, container_img.geometry, name="container_mask", affine_atol=tol
        )

    ref_arrays: dict[str, NDArray[np.bool_]] = {}
    if reference_structures is not None:
        if not isinstance(cast(Any, reference_structures), Mapping):
            raise ContractViolationError(
                "reference_structures must be a Mapping[str, SpatialImage] or None."
            )
        for name, struct_img in reference_structures.items():
            if type(name) is not str or not name.strip():
                raise ContractViolationError("reference_structures keys must be non-empty strings.")
            validated = _validate_mask_image(struct_img, f"reference_structures[{name!r}]")
            _require_aligned_geometry(
                geometry,
                validated.geometry,
                name=f"reference_structures[{name!r}]",
                affine_atol=tol,
            )
            struct_arr = np.asarray(validated.array, dtype=np.bool_)
            if not bool(np.any(struct_arr)):
                raise InputError(
                    f"reference_structures[{name!r}] is empty; cannot measure physical distance."
                )
            ref_arrays[name] = struct_arr

    voxel_volume_mm3 = abs(float(np.linalg.det(geometry.affine[:3, :3])))
    findings: list[Finding] = []

    raw_labels, component_count = label_connected_components_3d(mask_bool, connectivity=conn)
    counts = np.bincount(raw_labels.ravel(), minlength=component_count + 1)
    retained_old_ids = [
        label_id
        for label_id in range(1, component_count + 1)
        if int(counts[label_id]) >= min_voxels
    ]
    filtered_count = component_count - len(retained_old_ids)
    remap = np.zeros(component_count + 1, dtype=np.int32)
    for new_id, old_id in enumerate(retained_old_ids, start=1):
        remap[old_id] = new_id
    label_map = np.asarray(remap[raw_labels], dtype=np.int32)
    retained_count = len(retained_old_ids)

    if component_count == 0:
        findings.append(
            Finding(
                code="empty_instance_mask",
                severity="warning",
                message="Instance mask is empty; no connected components were found.",
            )
        )
    if filtered_count > 0:
        findings.append(
            Finding(
                code="instances_filtered_below_min_voxels",
                severity="warning",
                message=(
                    f"{filtered_count} connected component(s) with fewer than "
                    f"min_voxels={min_voxels} voxels were excluded."
                ),
            )
        )

    container_arr: NDArray[np.bool_] | None = None
    container_volume_cc: float | None = None
    container_volume_fraction: float | None = None
    if container_img is not None:
        container_arr = np.asarray(container_img.array, dtype=np.bool_)
        container_voxels = int(np.count_nonzero(container_arr))
        container_volume_cc = float(container_voxels) * voxel_volume_mm3 / 1000.0
        if container_voxels == 0:
            findings.append(
                Finding(
                    code="empty_container_mask",
                    severity="warning",
                    message="container_mask is empty; container_volume_fraction is undefined.",
                )
            )

    label_bboxes = _find_label_bboxes(label_map, retained_count)
    scratch_list: list[_InstanceScratch] = [
        _build_instance_scratch(
            label_map,
            new_id,
            geometry,
            voxel_volume_mm3,
            bbox_slices=label_bboxes[new_id],
        )
        for new_id in range(1, retained_count + 1)
    ]

    nearest: list[float | None] = [None] * retained_count
    min_inter: float | None = None
    for i in range(retained_count):
        for j in range(i + 1, retained_count):
            dist = _min_world_distance(scratch_list[i].surface_world, scratch_list[j].surface_world)
            current_i = nearest[i]
            if current_i is None or dist < current_i:
                nearest[i] = dist
            current_j = nearest[j]
            if current_j is None or dist < current_j:
                nearest[j] = dist
            if min_inter is None or dist < min_inter:
                min_inter = dist

    per_instance_structure: list[dict[str, float]] = [{} for _ in range(retained_count)]
    for name, struct_arr in ref_arrays.items():
        struct_surface_world = _world_points(_surface_indices(struct_arr), geometry)
        overlapping_ids = {
            int(label_id) for label_id in np.unique(label_map[struct_arr]) if int(label_id) > 0
        }
        for idx, scratch in enumerate(scratch_list):
            if scratch.instance_id in overlapping_ids:
                dist = 0.0
            else:
                dist = _min_world_distance(scratch.surface_world, struct_surface_world)
            per_instance_structure[idx][name] = float(dist)

    min_structure_distances: dict[str, float] = {}
    if retained_count > 0:
        for name in ref_arrays:
            min_structure_distances[name] = float(
                min(per_instance_structure[idx][name] for idx in range(retained_count))
            )

    records = tuple(
        InstanceRecord(
            instance_id=scratch.instance_id,
            voxel_count=scratch.voxel_count,
            volume_mm3=scratch.volume_mm3,
            volume_cc=scratch.volume_cc,
            max_diameter_mm=scratch.max_diameter_mm,
            equivalent_spherical_diameter_mm=scratch.equivalent_spherical_diameter_mm,
            centroid_index=scratch.centroid_index,
            centroid_world_mm=scratch.centroid_world_mm,
            bounding_box=scratch.bounding_box,
            nearest_neighbor_mm=nearest[idx],
            structure_distances_mm=MappingProxyType(dict(per_instance_structure[idx])),
        )
        for idx, scratch in enumerate(scratch_list)
    )

    total_volume_mm3 = sum(rec.volume_mm3 for rec in records)
    total_volume_cc = total_volume_mm3 / 1000.0
    max_instance_volume_cc = max((rec.volume_cc for rec in records), default=0.0)
    max_instance_diameter_mm = max((rec.max_diameter_mm for rec in records), default=0.0)

    if container_arr is not None and container_volume_cc is not None:
        if container_volume_cc > 0.0:
            container_volume_fraction = total_volume_cc / container_volume_cc
        outside_voxels = int(np.count_nonzero((label_map > 0) & ~container_arr))
        if outside_voxels > 0:
            findings.append(
                Finding(
                    code="instances_outside_container_mask",
                    severity="warning",
                    message=(
                        f"{outside_voxels} retained instance voxel(s) lie outside container_mask."
                    ),
                )
            )

    return InstanceMorphometryResult(
        instances=records,
        label_map=label_map,
        connectivity=conn,
        min_voxels=min_voxels,
        filtered_instance_count=filtered_count,
        instance_count=retained_count,
        total_volume_mm3=float(total_volume_mm3),
        total_volume_cc=float(total_volume_cc),
        max_instance_volume_cc=float(max_instance_volume_cc),
        max_instance_diameter_mm=float(max_instance_diameter_mm),
        min_inter_instance_distance_mm=min_inter,
        container_volume_cc=container_volume_cc,
        container_volume_fraction=container_volume_fraction,
        min_structure_distances_mm=MappingProxyType(min_structure_distances),
        findings=tuple(findings),
    )
