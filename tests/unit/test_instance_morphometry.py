# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib
import json
import math
from dataclasses import replace
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

from pynumbra.core import (
    BoundingBox3D,
    SpatialGeometry,
    SpatialImage,
    analyze_mask_instances,
    label_connected_components_3d,
)
from pynumbra.core._metrics import (
    icc_absolute_agreement,
    min_point_set_distance,
    point_set_nearest_distances,
    spearman_rank_correlation,
)
from pynumbra.core.instances import (
    InstanceMorphometryResult,
    InstanceRecord,
    _label_connected_components_3d_numpy,
    _max_pairwise_distance,
    _max_pairwise_distance_numpy,
    _surface_voxel_mask,
)
from pynumbra.errors import ContractViolationError, GeometryError, InputError


def _mask(arr: np.ndarray, geom: SpatialGeometry) -> SpatialImage:
    return SpatialImage(array=np.asarray(arr, dtype=np.bool_), geometry=geom, intensity_unit="mask")


def _identity_geom(shape: tuple[int, int, int]) -> SpatialGeometry:
    return SpatialGeometry(shape=shape, affine=np.eye(4))


def _component_mask() -> np.ndarray:
    mask = np.zeros((6, 6, 6), dtype=np.bool_)
    mask[0:2, 0:2, 0:2] = True
    mask[0, 3, 3] = True
    mask[1, 4, 3] = True
    mask[2, 5, 0] = True
    mask[3, 4, 1] = True
    mask[5, 5, 5] = True
    return mask


def _label_partition(labels: np.ndarray) -> list[tuple[tuple[int, int, int], ...]]:
    groups: dict[int, list[tuple[int, int, int]]] = {}
    for idx in np.argwhere(labels > 0):
        label = int(labels[int(idx[0]), int(idx[1]), int(idx[2])])
        groups.setdefault(label, []).append((int(idx[0]), int(idx[1]), int(idx[2])))
    return sorted(tuple(sorted(voxels)) for voxels in groups.values())


def test_anisotropic_known_answer_morphometry_and_distances() -> None:
    geom = SpatialGeometry(shape=(9, 12, 12), affine=np.diag([3.0, 1.0, 1.0, 1.0]))
    arr = np.zeros((9, 12, 12), dtype=np.bool_)
    arr[1:3, 1:4, 1:3] = True  # 12 voxels, world spans (3, 2, 1) mm
    arr[5:7, 6:8, 6:8] = True  # 8 voxels, world spans (3, 1, 1) mm
    arr[8, 10, 10] = True  # 1 voxel
    mask = _mask(arr, geom)

    container_arr = arr.copy()
    struct_overlap = np.zeros_like(arr)
    struct_overlap[1, 1, 1] = True
    struct_adjacent = np.zeros_like(arr)
    struct_adjacent[8, 10, 9] = True

    res = analyze_mask_instances(
        mask,
        container_mask=_mask(container_arr, geom),
        reference_structures={
            "overlap": _mask(struct_overlap, geom),
            "adjacent": _mask(struct_adjacent, geom),
        },
        connectivity=26,
    )
    assert isinstance(res, InstanceMorphometryResult)
    assert res.instance_count == 3
    assert res.filtered_instance_count == 0
    assert res.connectivity == 26
    assert res.label_map.dtype == np.int32
    assert not res.label_map.flags.writeable
    assert int(res.label_map[1, 1, 1]) == 1
    assert int(res.label_map[5, 6, 6]) == 2
    assert int(res.label_map[8, 10, 10]) == 3
    assert int(res.label_map[0, 0, 0]) == 0

    first, second, third = res.instances
    assert (first.instance_id, first.voxel_count) == (1, 12)
    assert first.volume_mm3 == pytest.approx(36.0)
    assert first.volume_cc == pytest.approx(0.036)
    assert first.max_diameter_mm == pytest.approx(math.sqrt(14.0), rel=1e-12)
    assert first.equivalent_spherical_diameter_mm == pytest.approx(
        ((6.0 * 36.0) / math.pi) ** (1.0 / 3.0), rel=1e-12
    )
    assert first.centroid_index == pytest.approx((1.5, 2.0, 1.5))
    assert first.centroid_world_mm == pytest.approx((4.5, 2.0, 1.5))
    assert first.bounding_box == BoundingBox3D(
        slice_start=1,
        slice_stop=3,
        row_start=1,
        row_stop=4,
        col_start=1,
        col_stop=3,
        margin_mm=(0.0, 0.0, 0.0),
    )
    assert first.nearest_neighbor_mm == pytest.approx(math.sqrt(106.0), rel=1e-12)
    assert isinstance(first.structure_distances_mm, MappingProxyType)

    assert (second.instance_id, second.voxel_count) == (2, 8)
    assert second.volume_mm3 == pytest.approx(24.0)
    assert second.volume_cc == pytest.approx(0.024)
    assert second.max_diameter_mm == pytest.approx(math.sqrt(11.0), rel=1e-12)
    assert second.equivalent_spherical_diameter_mm == pytest.approx(
        ((6.0 * 24.0) / math.pi) ** (1.0 / 3.0), rel=1e-12
    )
    assert second.centroid_index == pytest.approx((5.5, 6.5, 6.5))
    assert second.centroid_world_mm == pytest.approx((16.5, 6.5, 6.5))
    assert second.nearest_neighbor_mm == pytest.approx(math.sqrt(54.0), rel=1e-12)

    assert (third.instance_id, third.voxel_count) == (3, 1)
    assert third.volume_mm3 == pytest.approx(3.0)
    assert third.volume_cc == pytest.approx(0.003)
    assert third.max_diameter_mm == 0.0
    assert third.equivalent_spherical_diameter_mm == pytest.approx(
        ((6.0 * 3.0) / math.pi) ** (1.0 / 3.0), rel=1e-12
    )
    assert third.centroid_index == pytest.approx((8.0, 10.0, 10.0))
    assert third.centroid_world_mm == pytest.approx((24.0, 10.0, 10.0))
    assert third.nearest_neighbor_mm == pytest.approx(math.sqrt(54.0), rel=1e-12)

    assert res.min_inter_instance_distance_mm == pytest.approx(math.sqrt(54.0), rel=1e-12)
    assert res.total_volume_mm3 == pytest.approx(63.0)
    assert res.total_volume_cc == pytest.approx(0.063)
    assert res.max_instance_volume_cc == pytest.approx(0.036)
    assert res.max_instance_diameter_mm == pytest.approx(math.sqrt(14.0), rel=1e-12)
    assert res.container_volume_cc == pytest.approx(0.063)
    assert res.container_volume_fraction == pytest.approx(1.0)
    assert dict(res.min_structure_distances_mm) == pytest.approx({"overlap": 0.0, "adjacent": 1.0})

    assert dict(first.structure_distances_mm) == pytest.approx(
        {"overlap": 0.0, "adjacent": math.sqrt(422.0)}
    )
    assert dict(second.structure_distances_mm) == pytest.approx(
        {"overlap": math.sqrt(194.0), "adjacent": 7.0}
    )
    assert dict(third.structure_distances_mm) == pytest.approx(
        {"overlap": math.sqrt(603.0), "adjacent": 1.0}
    )
    assert not any(f.code == "instances_outside_container_mask" for f in res.findings)

    metric_dict = res.to_metric_dict()
    assert metric_dict["instance_count"] == 3.0
    assert metric_dict["total_volume_cc"] == pytest.approx(0.063)
    assert metric_dict["total_volume_mm3"] == pytest.approx(63.0)
    assert metric_dict["max_instance_volume_cc"] == pytest.approx(0.036)
    assert metric_dict["max_instance_diameter_mm"] == pytest.approx(math.sqrt(14.0))
    assert metric_dict["min_inter_instance_distance_mm"] == pytest.approx(math.sqrt(54.0))
    assert metric_dict["container_volume_cc"] == pytest.approx(0.063)
    assert metric_dict["container_volume_fraction"] == pytest.approx(1.0)
    assert metric_dict["min_distance_to_overlap_mm"] == 0.0
    assert metric_dict["min_distance_to_adjacent_mm"] == 1.0

    payload = json.loads(json.dumps(res.to_dict(), allow_nan=False))
    assert set(payload["label_map"]) == {"shape", "dtype", "sha256"}
    assert payload["label_map"]["shape"] == [9, 12, 12]
    assert payload["label_map"]["dtype"] == "int32"
    assert len(payload["label_map"]["sha256"]) == 64
    assert len(payload["instances"]) == 3
    assert payload["min_structure_distances_mm"]["adjacent"] == 1.0
    second_payload = analyze_mask_instances(mask).to_dict()
    assert second_payload["label_map"] == payload["label_map"]

    partial_arr = arr.copy()
    partial_arr[8, 10, 10] = False
    partial = analyze_mask_instances(mask, container_mask=_mask(partial_arr, geom))
    assert partial.container_volume_cc == pytest.approx(0.06)
    assert partial.container_volume_fraction == pytest.approx(0.063 / 0.06)
    assert any(f.code == "instances_outside_container_mask" for f in partial.findings)
    assert not any(f.code == "empty_container_mask" for f in partial.findings)


def test_oblique_rotated_affine_known_answer() -> None:
    theta = 0.5
    rotation = np.array(
        [
            [math.cos(theta), 0.0, math.sin(theta)],
            [0.0, 1.0, 0.0],
            [-math.sin(theta), 0.0, math.cos(theta)],
        ]
    )
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag([3.0, 1.0, 1.0])
    affine[:3, 3] = [5.0, -2.0, 7.0]
    geom = SpatialGeometry(shape=(15, 20, 20), affine=affine)
    assert geom.spacing == pytest.approx((3.0, 1.0, 1.0))
    assert geom.max_obliquity_deg > 1.0

    arr = np.zeros((15, 20, 20), dtype=np.bool_)
    arr[1:4, 1:3, 1:3] = True  # 3x2x2 voxels
    arr[7, 4:6, 4:6] = True  # 1x2x2 voxels
    arr[13:15, 15:17, 15:17] = True  # 2x2x2 voxels
    res = analyze_mask_instances(_mask(arr, geom))
    assert res.instance_count == 3
    first, second, third = res.instances
    assert first.voxel_count == 12
    assert second.voxel_count == 8
    assert third.voxel_count == 4
    assert first.volume_mm3 == pytest.approx(36.0)
    assert second.volume_mm3 == pytest.approx(24.0)
    assert third.volume_mm3 == pytest.approx(12.0)
    assert res.total_volume_cc == pytest.approx(0.072)

    linear = affine[:3, :3]
    expected_first = float(np.linalg.norm(linear @ np.array([2.0, 1.0, 1.0])))
    expected_second = float(np.linalg.norm(linear @ np.array([1.0, 1.0, 1.0])))
    expected_third = float(np.linalg.norm(linear @ np.array([0.0, 1.0, 1.0])))
    assert expected_first == pytest.approx(math.sqrt(38.0), rel=1e-12)
    assert expected_second == pytest.approx(math.sqrt(11.0), rel=1e-12)
    assert expected_third == pytest.approx(math.sqrt(2.0), rel=1e-12)
    assert first.max_diameter_mm == pytest.approx(expected_first, rel=1e-12)
    assert second.max_diameter_mm == pytest.approx(expected_second, rel=1e-12)
    assert third.max_diameter_mm == pytest.approx(expected_third, rel=1e-12)
    assert first.centroid_index == pytest.approx((2.0, 1.5, 1.5))
    assert second.centroid_index == pytest.approx((13.5, 15.5, 15.5))
    assert third.centroid_index == pytest.approx((7.0, 4.5, 4.5))
    for record, expected_centroid in (
        (first, (2.0, 1.5, 1.5)),
        (second, (13.5, 15.5, 15.5)),
        (third, (7.0, 4.5, 4.5)),
    ):
        assert record.centroid_world_mm == pytest.approx(
            tuple(float(v) for v in geom.index_to_world(expected_centroid)), rel=1e-12
        )
    expected_first_third = float(np.linalg.norm(linear @ np.array([4.0, 2.0, 2.0])))
    expected_second_third = float(np.linalg.norm(linear @ np.array([6.0, 10.0, 10.0])))
    assert expected_first_third == pytest.approx(math.sqrt(152.0), rel=1e-12)
    assert expected_second_third == pytest.approx(math.sqrt(524.0), rel=1e-12)
    assert first.nearest_neighbor_mm == pytest.approx(expected_first_third, rel=1e-12)
    assert second.nearest_neighbor_mm == pytest.approx(expected_second_third, rel=1e-12)
    assert third.nearest_neighbor_mm == pytest.approx(expected_first_third, rel=1e-12)
    assert res.min_inter_instance_distance_mm == pytest.approx(expected_first_third, rel=1e-12)


def test_connectivity_labeling_and_scipy_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    mask = _component_mask()
    labels6, count6 = label_connected_components_3d(mask, connectivity=6)
    labels18, count18 = label_connected_components_3d(mask, connectivity=18)
    labels26, count26 = label_connected_components_3d(mask, connectivity=26)

    assert (count6, count18, count26) == (6, 5, 4)
    assert labels6.dtype == np.int32
    assert int(labels6[0, 0, 0]) == 1
    assert int(labels6[0, 3, 3]) == 2
    assert int(labels6[1, 4, 3]) == 3
    assert int(labels6[2, 5, 0]) == 4
    assert int(labels6[3, 4, 1]) == 5
    assert int(labels6[5, 5, 5]) == 6

    assert int(labels18[0, 0, 0]) == 1
    assert int(labels18[0, 3, 3]) == 2
    assert int(labels18[1, 4, 3]) == 2
    assert int(labels18[2, 5, 0]) == 3
    assert int(labels18[3, 4, 1]) == 4
    assert int(labels18[5, 5, 5]) == 5

    assert int(labels26[0, 0, 0]) == 1
    assert int(labels26[0, 3, 3]) == 2
    assert int(labels26[1, 4, 3]) == 2
    assert int(labels26[2, 5, 0]) == 3
    assert int(labels26[3, 4, 1]) == 3
    assert int(labels26[5, 5, 5]) == 4
    assert int(labels26[4, 4, 4]) == 0

    ndimage = pytest.importorskip("scipy.ndimage")
    for conn, rank in ((6, 1), (18, 2), (26, 3)):
        structure = np.asarray(ndimage.generate_binary_structure(3, rank), dtype=np.int32)
        scipy_labels, scipy_count = ndimage.label(mask, structure=structure)
        pure_labels, pure_count = _label_connected_components_3d_numpy(mask, conn)
        assert int(pure_count) == int(scipy_count)
        assert _label_partition(pure_labels) == _label_partition(np.asarray(scipy_labels))
        public = label_connected_components_3d(mask, connectivity=conn)  # type: ignore[arg-type]
        assert _label_partition(public[0]) == _label_partition(np.asarray(scipy_labels))

    scipy_result = label_connected_components_3d(mask, connectivity=18)
    real_import = importlib.import_module

    def _blocked_import(name: str, package: str | None = None) -> object:
        if name.startswith("scipy"):
            raise ImportError("Simulated missing scipy")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _blocked_import)
    fallback_labels, fallback_count = label_connected_components_3d(mask, connectivity=18)
    assert fallback_count == scipy_result[1]
    np.testing.assert_array_equal(fallback_labels, scipy_result[0])

    empty_labels, empty_count = label_connected_components_3d(np.zeros((3, 3, 3), dtype=np.bool_))
    assert empty_count == 0
    assert empty_labels.shape == (3, 3, 3)
    assert empty_labels.dtype == np.int32
    assert not np.any(empty_labels)

    with pytest.raises(ContractViolationError):
        label_connected_components_3d(np.zeros((3, 3, 3), dtype=np.int32))  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        label_connected_components_3d(np.zeros((3, 3), dtype=np.bool_))
    with pytest.raises(InputError):
        label_connected_components_3d(mask, connectivity=8)  # type: ignore[arg-type]
    with pytest.raises(InputError):
        label_connected_components_3d(mask, connectivity=True)  # type: ignore[arg-type]


def test_surface_feret_and_distance_scipy_numpy_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    geom = SpatialGeometry(shape=(12, 12, 12), affine=np.diag([1.0, 2.0, 3.0, 1.0]))
    assert geom.spacing == pytest.approx((1.0, 2.0, 3.0))
    arr = np.zeros((12, 12, 12), dtype=np.bool_)
    arr[1:6, 1:7, 1:7] = True  # 180 voxels, 132 surface voxels (> 64)
    arr[10, 10, 10] = True
    struct_arr = np.zeros((12, 12, 12), dtype=np.bool_)
    struct_arr[0, 11, 11] = True
    mask = _mask(arr, geom)
    structure = _mask(struct_arr, geom)

    scipy_res = analyze_mask_instances(mask, reference_structures={"probe": structure})
    assert int(np.count_nonzero(_surface_voxel_mask(arr))) == 133
    box_scipy, dot_scipy = scipy_res.instances
    assert box_scipy.voxel_count == 180
    assert box_scipy.max_diameter_mm == pytest.approx(math.sqrt(341.0), rel=1e-12)
    assert dot_scipy.max_diameter_mm == 0.0
    assert box_scipy.nearest_neighbor_mm == pytest.approx(math.sqrt(233.0), rel=1e-12)
    assert dot_scipy.nearest_neighbor_mm == pytest.approx(math.sqrt(233.0), rel=1e-12)
    assert box_scipy.structure_distances_mm["probe"] == pytest.approx(math.sqrt(326.0), rel=1e-12)
    assert dot_scipy.structure_distances_mm["probe"] == pytest.approx(math.sqrt(113.0), rel=1e-12)

    real_import = importlib.import_module

    def _blocked_import(name: str, package: str | None = None) -> object:
        if name.startswith("scipy"):
            raise ImportError("Simulated missing scipy")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _blocked_import)
    pure_res = analyze_mask_instances(mask, reference_structures={"probe": structure})
    box_pure, dot_pure = pure_res.instances
    assert box_pure.max_diameter_mm == pytest.approx(box_scipy.max_diameter_mm, rel=1e-12)
    assert box_pure.max_diameter_mm == pytest.approx(math.sqrt(341.0), rel=1e-12)
    assert box_pure.nearest_neighbor_mm == pytest.approx(math.sqrt(233.0), rel=1e-12)
    assert dot_pure.nearest_neighbor_mm == pytest.approx(math.sqrt(233.0), rel=1e-12)
    assert pure_res.min_inter_instance_distance_mm == pytest.approx(math.sqrt(233.0), rel=1e-12)
    assert box_pure.structure_distances_mm["probe"] == pytest.approx(math.sqrt(326.0), rel=1e-12)
    assert dot_pure.structure_distances_mm["probe"] == pytest.approx(math.sqrt(113.0), rel=1e-12)
    assert pure_res.min_structure_distances_mm["probe"] == pytest.approx(
        math.sqrt(113.0), rel=1e-12
    )


def test_coplanar_hull_fallback_and_chunked_feret_blocks() -> None:
    geom = _identity_geom((3, 10, 10))
    arr = np.zeros((3, 10, 10), dtype=np.bool_)
    arr[1, 1:10, 1:10] = True  # 81 coplanar surface voxels (> 64)
    res = analyze_mask_instances(_mask(arr, geom))
    assert res.instance_count == 1
    record = res.instances[0]
    assert record.voxel_count == 81
    assert record.max_diameter_mm == pytest.approx(math.sqrt(128.0), rel=1e-12)

    points = np.array([[float(i), 0.0, 0.0] for i in range(600)])
    assert _max_pairwise_distance_numpy(points) == pytest.approx(599.0)
    assert _max_pairwise_distance(points) == pytest.approx(599.0)
    assert _max_pairwise_distance_numpy(points[:1]) == 0.0
    assert _max_pairwise_distance(points[:1]) == 0.0
    vol_points = np.zeros((300, 3), dtype=np.float64)
    vol_points[:, 0] = np.linspace(0.0, 10.0, 300)
    vol_points[:, 1] = np.sin(np.linspace(0.0, 3.0, 300))
    vol_points[:, 2] = np.cos(np.linspace(0.0, 2.0, 300))
    hull_value = _max_pairwise_distance(vol_points)
    brute = max(
        float(np.linalg.norm(vol_points[i] - vol_points[j]))
        for i in range(vol_points.shape[0])
        for j in range(i + 1, vol_points.shape[0])
    )
    assert hull_value == pytest.approx(brute, rel=1e-12, abs=1e-12)


def test_point_set_distance_helpers() -> None:
    points_a = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [20.0, 0.0, 0.0]])
    points_b = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]])
    dists = point_set_nearest_distances(points_a, points_b, chunk_size=1)
    assert dists == pytest.approx([0.0, 0.0, math.sqrt(305.0)], rel=1e-12)
    dists_big = point_set_nearest_distances(points_a, points_b, chunk_size=2)
    assert dists_big == pytest.approx(dists, rel=1e-12)
    assert min_point_set_distance(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]]), np.array([[4.0, 0.0, 0.0]])
    ) == pytest.approx(4.0)
    assert min_point_set_distance(np.array([[1.0, 2.0, 3.0]]), np.array([[1.0, 2.0, 3.0]])) == 0.0
    assert min_point_set_distance(
        np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        np.array([[2.0, 0.0, 0.0], [9.0, 0.0, 0.0]]),
        chunk_size=1,
    ) == pytest.approx(1.0)

    with pytest.raises(InputError):
        point_set_nearest_distances(np.zeros((0, 3)), points_b)
    with pytest.raises(InputError):
        point_set_nearest_distances(np.zeros((2, 2)), points_b)
    with pytest.raises(InputError):
        point_set_nearest_distances(np.array([[np.nan, 0.0, 0.0]]), points_b)
    with pytest.raises(InputError):
        point_set_nearest_distances(points_a, np.zeros((0, 3)))
    with pytest.raises(InputError):
        point_set_nearest_distances(points_a, points_b, chunk_size=0)
    with pytest.raises(InputError):
        point_set_nearest_distances(points_a, points_b, chunk_size=True)  # type: ignore[arg-type]
    with pytest.raises(InputError):
        min_point_set_distance(np.zeros((0, 3)), points_b)
    with pytest.raises(InputError):
        min_point_set_distance(np.array([[np.inf, 0.0, 0.0]]), points_b)
    with pytest.raises(InputError):
        min_point_set_distance(points_a, np.zeros((1, 4)))
    with pytest.raises(InputError):
        min_point_set_distance(points_a, points_b, chunk_size=0)


def test_shared_metrics_spearman_and_icc_validation() -> None:
    with pytest.raises(InputError):
        spearman_rank_correlation("abc", [1.0, 2.0, 3.0])  # type: ignore[arg-type]
    with pytest.raises(InputError):
        spearman_rank_correlation([1.0, 2.0, 3.0], [1.0, 2.0])
    assert math.isnan(spearman_rank_correlation([1.0, 2.0], [2.0, 1.0]))
    with pytest.raises(InputError):
        spearman_rank_correlation([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0])
    assert spearman_rank_correlation([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)

    with pytest.raises(InputError):
        icc_absolute_agreement("abc", [1.0, 2.0, 3.0])  # type: ignore[arg-type]
    with pytest.raises(InputError):
        icc_absolute_agreement([1.0, 2.0, 3.0], [1.0, 2.0])
    with pytest.raises(InputError):
        icc_absolute_agreement(np.ones((2, 2)), np.ones((2, 2)))
    with pytest.raises(InputError):
        icc_absolute_agreement([1.0, float("inf"), 3.0], [1.0, 2.0, 3.0])
    assert math.isnan(icc_absolute_agreement([1.0, 2.0], [2.0, 1.0]))
    assert icc_absolute_agreement([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_min_voxels_filtering_empty_masks_and_warnings() -> None:
    geom = _identity_geom((10, 10, 10))
    arr = np.zeros((10, 10, 10), dtype=np.bool_)
    arr[1:3, 1:3, 1:3] = True  # 8 voxels
    arr[6, 6, 6] = True
    arr[8, 8, 8] = True
    mask = _mask(arr, geom)

    full = analyze_mask_instances(mask)
    assert full.instance_count == 3
    assert [rec.instance_id for rec in full.instances] == [1, 2, 3]
    assert [rec.voxel_count for rec in full.instances] == [8, 1, 1]
    assert full.instances[0].volume_cc == pytest.approx(0.008)
    assert full.instances[0].centroid_index == pytest.approx((1.5, 1.5, 1.5))
    assert full.instances[1].centroid_index == pytest.approx((6.0, 6.0, 6.0))
    assert full.instances[2].centroid_index == pytest.approx((8.0, 8.0, 8.0))

    filtered = analyze_mask_instances(mask, min_voxels=2)
    assert filtered.instance_count == 1
    assert filtered.filtered_instance_count == 2
    assert int(filtered.label_map[1, 1, 1]) == 1
    assert int(filtered.label_map[6, 6, 6]) == 0
    assert int(filtered.label_map[8, 8, 8]) == 0
    assert any(f.code == "instances_filtered_below_min_voxels" for f in filtered.findings)
    assert filtered.instances[0].nearest_neighbor_mm is None
    assert filtered.min_inter_instance_distance_mm is None
    assert filtered.max_instance_diameter_mm == pytest.approx(math.sqrt(3.0))

    single_only = np.zeros((10, 10, 10), dtype=np.bool_)
    single_only[1, 1, 1] = True
    one = analyze_mask_instances(_mask(single_only, geom))
    assert one.instance_count == 1
    assert one.instances[0].nearest_neighbor_mm is None
    assert one.min_inter_instance_distance_mm is None
    assert one.max_instance_volume_cc == pytest.approx(0.001)
    assert one.max_instance_diameter_mm == 0.0

    empty_mask = _mask(np.zeros((10, 10, 10), dtype=np.bool_), geom)
    empty = analyze_mask_instances(empty_mask)
    assert empty.instance_count == 0
    assert empty.filtered_instance_count == 0
    assert empty.instances == ()
    assert empty.total_volume_mm3 == 0.0
    assert empty.total_volume_cc == 0.0
    assert empty.max_instance_volume_cc == 0.0
    assert empty.max_instance_diameter_mm == 0.0
    assert empty.min_inter_instance_distance_mm is None
    assert empty.container_volume_cc is None
    assert empty.container_volume_fraction is None
    assert dict(empty.min_structure_distances_mm) == {}
    assert [f.code for f in empty.findings] == ["empty_instance_mask"]
    assert empty.findings[0].severity == "warning"
    assert not np.any(empty.label_map)
    empty_metrics = empty.to_metric_dict()
    assert empty_metrics["instance_count"] == 0.0
    assert empty_metrics["min_inter_instance_distance_mm"] is None
    assert empty_metrics["container_volume_cc"] is None
    assert empty_metrics["container_volume_fraction"] is None
    assert "min_distance_to_probe_mm" not in empty_metrics
    empty_payload = json.loads(json.dumps(empty.to_dict(), allow_nan=False))
    assert empty_payload["instances"] == []
    assert empty_payload["label_map"]["shape"] == [10, 10, 10]

    no_instances_with_structure = analyze_mask_instances(
        empty_mask, reference_structures={"probe": mask}
    )
    assert dict(no_instances_with_structure.min_structure_distances_mm) == {}
    assert "min_distance_to_probe_mm" not in no_instances_with_structure.to_metric_dict()

    empty_container = analyze_mask_instances(mask, container_mask=empty_mask)
    assert empty_container.container_volume_cc == 0.0
    assert empty_container.container_volume_fraction is None
    codes = [f.code for f in empty_container.findings]
    assert "empty_container_mask" in codes
    assert "instances_outside_container_mask" in codes
    assert "empty_instance_mask" not in codes

    empty_with_container = analyze_mask_instances(empty_mask, container_mask=mask)
    assert empty_with_container.instance_count == 0
    assert empty_with_container.container_volume_cc == pytest.approx(0.01)
    assert empty_with_container.container_volume_fraction == 0.0
    assert [f.code for f in empty_with_container.findings] == ["empty_instance_mask"]


def test_analyze_mask_instances_validation_errors() -> None:
    geom = SpatialGeometry(shape=(4, 4, 4), affine=np.eye(4))
    good_arr = np.ones((4, 4, 4), dtype=np.bool_)
    good = _mask(good_arr, geom)

    with pytest.raises(ContractViolationError):
        analyze_mask_instances(good_arr)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        analyze_mask_instances(
            SpatialImage(
                array=np.ones((4, 4, 4), dtype=np.uint8), geometry=geom, intensity_unit="mask"
            )
        )
    with pytest.raises(ContractViolationError):
        analyze_mask_instances(
            SpatialImage(
                array=np.ones((4, 4, 4), dtype=np.bool_), geometry=geom, intensity_unit="HU"
            )
        )
    bad_axes_geom = SpatialGeometry(
        shape=(4, 4, 4), affine=np.eye(4), axes=("row", "column", "slice")
    )
    with pytest.raises(GeometryError):
        analyze_mask_instances(_mask(good_arr, bad_axes_geom))

    shifted_affine = np.eye(4)
    shifted_affine[0, 3] = 0.01
    shifted_geom = SpatialGeometry(shape=(4, 4, 4), affine=shifted_affine)
    with pytest.raises(GeometryError):
        analyze_mask_instances(good, container_mask=_mask(good_arr, shifted_geom))
    larger_geom = SpatialGeometry(shape=(4, 5, 4), affine=np.eye(4))
    with pytest.raises(GeometryError):
        analyze_mask_instances(
            good, container_mask=_mask(np.ones((4, 5, 4), dtype=np.bool_), larger_geom)
        )
    ras_geom = SpatialGeometry(shape=(4, 4, 4), affine=np.eye(4), coordinate_system="RAS")
    with pytest.raises(GeometryError):
        analyze_mask_instances(good, container_mask=_mask(good_arr, ras_geom))
    with pytest.raises(ContractViolationError):
        analyze_mask_instances(good, container_mask=object())  # type: ignore[arg-type]

    with pytest.raises(ContractViolationError):
        analyze_mask_instances(good, reference_structures=[])  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        analyze_mask_instances(good, reference_structures={"": good})
    with pytest.raises(ContractViolationError):
        analyze_mask_instances(good, reference_structures={"probe": object()})  # type: ignore[dict-item]
    with pytest.raises(GeometryError):
        analyze_mask_instances(good, reference_structures={"probe": _mask(good_arr, shifted_geom)})
    with pytest.raises(InputError):
        analyze_mask_instances(
            good,
            reference_structures={"probe": _mask(np.zeros((4, 4, 4), dtype=np.bool_), geom)},
        )

    for bad_connectivity in (8, 0, True):
        with pytest.raises(InputError):
            analyze_mask_instances(good, connectivity=bad_connectivity)  # type: ignore[arg-type]
    for bad_min in (0, -1, 1.5, True):
        with pytest.raises(InputError):
            analyze_mask_instances(good, min_voxels=bad_min)  # type: ignore[arg-type]
    for bad_tol in (0.0, -1e-4, float("nan"), float("inf"), True, "x"):
        with pytest.raises(InputError):
            analyze_mask_instances(good, affine_atol=bad_tol)  # type: ignore[arg-type]


def test_instance_record_and_result_validation() -> None:
    geom = _identity_geom((2, 2, 2))
    res = analyze_mask_instances(_mask(np.ones((2, 2, 2), dtype=np.bool_), geom))
    rec = res.instances[0]
    valid_kwargs: dict[str, Any] = {
        "instance_id": rec.instance_id,
        "voxel_count": rec.voxel_count,
        "volume_mm3": rec.volume_mm3,
        "volume_cc": rec.volume_cc,
        "max_diameter_mm": rec.max_diameter_mm,
        "equivalent_spherical_diameter_mm": rec.equivalent_spherical_diameter_mm,
        "centroid_index": rec.centroid_index,
        "centroid_world_mm": rec.centroid_world_mm,
        "bounding_box": rec.bounding_box,
        "nearest_neighbor_mm": None,
        "structure_distances_mm": {"probe": 1.5},
    }
    ok_record = InstanceRecord(**valid_kwargs)
    assert ok_record.to_dict()["structure_distances_mm"] == {"probe": 1.5}
    assert ok_record.to_dict()["nearest_neighbor_mm"] is None

    invalid_overrides: list[dict[str, Any]] = [
        {"instance_id": 0},
        {"instance_id": True},
        {"instance_id": 1.5},
        {"voxel_count": 0},
        {"voxel_count": True},
        {"volume_mm3": -1.0},
        {"volume_cc": float("inf")},
        {"max_diameter_mm": -0.1},
        {"equivalent_spherical_diameter_mm": float("nan")},
        {"centroid_index": (0.0, 0.0)},
        {"centroid_world_mm": (0.0, float("nan"), 0.0)},
        {"bounding_box": object()},
        {"nearest_neighbor_mm": -1.0},
        {"nearest_neighbor_mm": float("inf")},
        {"structure_distances_mm": {"": 1.0}},
        {"structure_distances_mm": {"probe": -1.0}},
    ]
    for override in invalid_overrides:
        kwargs = dict(valid_kwargs)
        kwargs.update(override)
        with pytest.raises(ContractViolationError):
            InstanceRecord(**kwargs)

    invalid_results: list[dict[str, Any]] = [
        {"min_voxels": 0},
        {"min_voxels": True},
        {"filtered_instance_count": -1},
        {"instance_count": 2},
        {"total_volume_mm3": -1.0},
        {"total_volume_cc": float("nan")},
        {"max_instance_volume_cc": -1.0},
        {"max_instance_diameter_mm": float("inf")},
        {"min_inter_instance_distance_mm": -1.0},
        {"min_inter_instance_distance_mm": float("nan")},
        {"container_volume_cc": -1.0},
        {"container_volume_cc": float("inf")},
        {"container_volume_fraction": -0.1},
        {"container_volume_fraction": float("nan")},
        {"label_map": np.zeros((2, 2), dtype=np.int32)},
        {"min_structure_distances_mm": {"": 1.0}},
        {"min_structure_distances_mm": {"probe": -1.0}},
    ]
    for override in invalid_results:
        with pytest.raises(ContractViolationError):
            replace(res, **override)
    with pytest.raises(InputError):
        replace(res, connectivity=8)  # type: ignore[arg-type]
