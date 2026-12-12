# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from pynumbra.core import AffineTransform, SpatialGeometry, SpatialImage, resample_image
from pynumbra.errors import ContractViolationError, GeometryError


def test_affine_transform_rigid_compose_inverse_and_validation() -> None:
    t_rot = AffineTransform.rigid(
        translation_mm=(10.0, -5.0, 2.0),
        rotation_deg_xyz=(0.0, 0.0, 90.0),
    )
    assert t_rot.is_rigid() is True
    assert t_rot.determinant == pytest.approx(1.0)

    # Rotate (1, 0, 0) by +90 deg around Z -> (0, 1, 0), then translate +(10, -5, 2) -> (10, -4, 2)
    pt = t_rot.apply_points([1.0, 0.0, 0.0])
    np.testing.assert_allclose(pt, [10.0, -4.0, 2.0], atol=1e-9)

    inv = t_rot.inverse()
    np.testing.assert_allclose(inv.apply_points(pt), [1.0, 0.0, 0.0], atol=1e-9)

    composed = t_rot.compose(inv)
    np.testing.assert_allclose(composed.matrix, np.eye(4), atol=1e-9)

    batch = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, -3.0]])
    np.testing.assert_allclose(inv.apply_points(t_rot.apply_points(batch)), batch, atol=1e-9)

    scaled = AffineTransform(matrix=np.diag([2.0, 1.0, 1.0, 1.0]), name="scale")
    assert scaled.is_rigid() is False
    assert scaled.to_dict()["determinant"] == pytest.approx(2.0)

    with pytest.raises(ContractViolationError, match="singular"):
        AffineTransform(matrix=np.diag([1.0, 0.0, 1.0, 1.0]))

    bad_row = np.eye(4)
    bad_row[3, 1] = 1.0
    with pytest.raises(ContractViolationError, match="last row"):
        AffineTransform(matrix=bad_row)

    with pytest.raises(GeometryError, match="different coordinate systems"):
        t_rot.compose(AffineTransform.identity(coordinate_system="RAS"))


def test_resample_image_exact_linear_and_nearest_and_lineage() -> None:
    # Coarse 2.0 mm source -> fine 1.0 mm target covering exact [0, 10] mm along axis 0
    src_geom = SpatialGeometry(shape=(6, 6, 6), affine=np.diag([2.0, 2.0, 2.0, 1.0]))
    tgt_geom = SpatialGeometry(shape=(11, 11, 11), affine=np.diag([1.0, 1.0, 1.0, 1.0]))

    # Linear ramp D(k, j, i) = 10 * x_0 + 2 * x_1 - x_2 (exact under trilinear interpolation!)
    kk, jj, ii = np.meshgrid(
        np.arange(6, dtype=np.float32) * 2.0,
        np.arange(6, dtype=np.float32) * 2.0,
        np.arange(6, dtype=np.float32) * 2.0,
        indexing="ij",
    )
    src_dose = SpatialImage(
        array=(10.0 * kk + 2.0 * jj - ii).astype(np.float32),
        geometry=src_geom,
        intensity_unit="Gy",
    )
    res_dose = resample_image(src_dose, tgt_geom)
    assert res_dose.intensity_unit == "Gy"
    assert res_dose.lineage[-1].name == "spatial.resample"
    assert res_dose.lineage[-1].parameters["interpolation"] == "linear"
    assert res_dose.lineage[-1].parameters["inverse_exact"] is False

    tk, tj, ti = np.meshgrid(
        np.arange(11, dtype=np.float32),
        np.arange(11, dtype=np.float32),
        np.arange(11, dtype=np.float32),
        indexing="ij",
    )
    expected_dose = 10.0 * tk + 2.0 * tj - ti
    # Every voxel including upper boundary k=10, j=10, i=10 must match analytically!
    np.testing.assert_allclose(res_dose.array, expected_dose, atol=1e-4)

    # Boolean mask with rigid +4.0 mm translation along x (which is axis 0 here)
    mask_arr = np.zeros((6, 6, 6), dtype=np.bool_)
    mask_arr[1:3, 2:4, 2:4] = True
    src_mask = SpatialImage(array=mask_arr, geometry=src_geom, intensity_unit="mask")

    shift = AffineTransform.translation(4.0, 0.0, 0.0)
    res_mask = resample_image(src_mask, tgt_geom, transform=shift)
    assert res_mask.array.dtype == np.bool_
    assert res_mask.lineage[-1].parameters["interpolation"] == "nearest"
    # Source k in {1, 2} -> world x in {2, 4} -> shifted +4 mm -> {6, 8} (covers [5..9] on 1mm grid)
    k_hits = np.where(res_mask.array)[0]
    assert int(k_hits.min()) >= 5
    assert int(k_hits.max()) <= 9

    # HU default fill_value outside FOV is -1000.0 (air)
    hu_img = SpatialImage(
        array=np.zeros((6, 6, 6), dtype=np.float32),
        geometry=src_geom,
        intensity_unit="HU",
    )
    shifted_hu = resample_image(hu_img, tgt_geom, transform=AffineTransform.translation(50.0, 0, 0))
    assert float(shifted_hu.array[0, 0, 0]) == pytest.approx(-1000.0)


def test_resample_image_safety_rejections() -> None:
    geom = SpatialGeometry(shape=(4, 4, 4), affine=np.eye(4))
    mask = SpatialImage(
        array=np.ones((4, 4, 4), dtype=np.bool_),
        geometry=geom,
        intensity_unit="mask",
    )

    with pytest.raises(ContractViolationError, match="nearest"):
        resample_image(mask, geom, interpolation="linear")

    with pytest.raises(ContractViolationError, match="interpolation"):
        resample_image(mask, geom, interpolation=cast(Any, "cubic"))

    with pytest.raises(GeometryError, match="coordinate system"):
        resample_image(mask, geom.to_coordinate_system("RAS"))

    with pytest.raises(GeometryError, match="Transform coordinate system"):
        resample_image(
            mask,
            geom,
            transform=AffineTransform.identity(coordinate_system="RAS"),
        )
