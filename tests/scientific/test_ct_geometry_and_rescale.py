# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from pydicom import dcmread
from pydicom.pixels.processing import apply_modality_lut
from pydicom.valuerep import DSfloat

from fixtures.dicom import index_encoded_stored_values, save_datasets, write_mutated_ct_series
from pynumbra.core import CaseRef
from pynumbra.imaging import (
    SyntheticCTSpec,
    build_case_manifest,
    build_synthetic_ct_datasets,
    load_ct_series,
    write_synthetic_ct_series,
)


def test_axial_anisotropic_geometry_exact_affine_and_world_coords(tmp_path) -> None:
    spec = SyntheticCTSpec(
        shape=(5, 4, 3),
        pixel_spacing=(0.5, 0.8),
        slice_spacing=3.0,
        origin=(-100.0, -50.0, 20.0),
        row_direction=(1.0, 0.0, 0.0),
        column_direction=(0.0, 1.0, 0.0),
        rescale_slope=1.0,
        rescale_intercept=-1024.0,
    )
    write_mutated_ct_series(tmp_path, spec)
    ct = load_ct_series(tmp_path)

    geom = ct.image.geometry
    assert geom.shape == (5, 4, 3)
    assert geom.axes == ("slice", "row", "column")
    assert geom.coordinate_system == "LPS"
    assert geom.orientation_codes == "SPL"
    assert geom.spacing == pytest.approx((3.0, 0.5, 0.8))

    expected_affine = np.array(
        [
            [0.0, 0.0, 0.8, -100.0],
            [0.0, 0.5, 0.0, -50.0],
            [3.0, 0.0, 0.0, 20.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(geom.affine, expected_affine, atol=1e-9, rtol=0.0)

    # Voxel (k=4, j=2, i=1) -> (-100 + 1*0.8, -50 + 2*0.5, 20 + 4*3.0) = (-99.2, -49.0, 32.0)
    world = geom.index_to_world([4, 2, 1])
    np.testing.assert_allclose(world, [-99.2, -49.0, 32.0], atol=1e-9, rtol=0.0)


def test_double_oblique_geometry_hand_computed_point(tmp_path) -> None:
    # X = (0.36, 0.48, 0.8), Y = (0.8, -0.6, 0.0) => n = X x Y = (0.48, 0.64, -0.6)
    spec = SyntheticCTSpec(
        shape=(4, 3, 5),
        pixel_spacing=(0.5, 0.75),
        slice_spacing=2.0,
        origin=(10.0, -20.0, 30.0),
        row_direction=(0.36, 0.48, 0.8),
        column_direction=(0.8, -0.6, 0.0),
    )
    write_mutated_ct_series(tmp_path, spec)
    ct = load_ct_series(tmp_path)

    geom = ct.image.geometry
    assert geom.spacing == pytest.approx((2.0, 0.5, 0.75), abs=1e-9)

    # Hand computation for (k=2, j=1, i=3):
    # p = (10, -20, 30) + 2*2.0*(0.48, 0.64, -0.6) + 1*0.5*(0.8, -0.6, 0.0)
    #     + 3*0.75*(0.36, 0.48, 0.8)
    #   x = 10 + 1.92 + 0.40 + 0.81 = 13.13
    #   y = -20 + 2.56 - 0.30 + 1.08 = -16.66
    #   z = 30 - 2.40 + 0.00 + 1.80 = 29.40
    world = geom.index_to_world([2, 1, 3])
    np.testing.assert_allclose(world, [13.13, -16.66, 29.4], atol=1e-9, rtol=0.0)


@pytest.mark.parametrize(
    ("slope", "intercept", "expected_421"),
    [
        (2.0, -1024.0, -182.0),  # 2.0 * 421 - 1024 = -182
        (0.5, -1000.0, -789.5),  # 0.5 * 421 - 1000 = -789.5
    ],
)
def test_rescale_slope_and_intercept_and_pydicom_parity(
    tmp_path, slope: float, intercept: float, expected_421: float
) -> None:
    spec = SyntheticCTSpec(
        shape=(5, 4, 3),
        rescale_slope=slope,
        rescale_intercept=intercept,
    )
    write_mutated_ct_series(tmp_path, spec)
    ct = load_ct_series(tmp_path)

    assert ct.image.array.dtype == np.float32
    assert ct.image.intensity_unit == "HU"
    assert float(ct.image.array[4, 2, 1]) == pytest.approx(expected_421, abs=1e-5)

    for k, path in enumerate(ct.sorted_files):
        ds = dcmread(path, force=False)
        ref_slice = np.asarray(apply_modality_lut(ds.pixel_array, ds), dtype=np.float32)
        np.testing.assert_allclose(ct.image.array[k], ref_slice, atol=1e-5, rtol=0.0)


def test_per_slice_varying_intercept_after_shuffling(tmp_path) -> None:
    spec = SyntheticCTSpec(shape=(5, 4, 3), rescale_slope=1.0, rescale_intercept=-1024.0)
    stored = index_encoded_stored_values(spec.shape)
    datasets = build_synthetic_ct_datasets(spec, stored_values=stored)
    for k, ds in enumerate(datasets):
        ds.RescaleIntercept = DSfloat(-1024.0 + k, auto_format=True)

    # Save in reversed filename order to verify intercept tracks each physical slice
    save_datasets(tmp_path, datasets, indices=list(range(len(datasets) - 1, -1, -1)))
    ct = load_ct_series(tmp_path)

    assert ct.rescale_intercepts == tuple(-1024.0 + k for k in range(5))
    for k in range(5):
        expected = stored[k].astype(np.float32) + (-1024.0 + k)
        np.testing.assert_allclose(ct.image.array[k], expected, atol=1e-5, rtol=0.0)


def test_filename_ordering_and_descending_ipp_and_negative_step(tmp_path) -> None:
    spec = SyntheticCTSpec(shape=(6, 8, 8))
    stored = index_encoded_stored_values(spec.shape)

    dir_phys = tmp_path / "phys"
    dir_shuf = tmp_path / "shuf"
    dir_rev = tmp_path / "rev"

    write_synthetic_ct_series(dir_phys, spec, stored_values=stored, filename_order="physical")
    write_synthetic_ct_series(
        dir_shuf, spec, stored_values=stored, filename_order="shuffled", shuffle_seed=42
    )
    write_synthetic_ct_series(dir_rev, spec, stored_values=stored, filename_order="reversed")

    ct_phys = load_ct_series(dir_phys)
    ct_shuf = load_ct_series(dir_shuf)
    ct_rev = load_ct_series(dir_rev)

    np.testing.assert_array_equal(ct_phys.image.array, ct_shuf.image.array)
    np.testing.assert_array_equal(ct_phys.image.array, ct_rev.image.array)
    np.testing.assert_allclose(ct_phys.image.geometry.affine, ct_shuf.image.geometry.affine)

    case = CaseRef(case_id="CASE-ORDER-1")
    assert (
        build_case_manifest(ct_phys, case=case).to_json()
        == build_case_manifest(ct_shuf, case=case).to_json()
    )

    # Descending physical IPPs (negative step) are re-sorted ascending along normal.
    dir_desc = tmp_path / "desc"
    spec_desc = SyntheticCTSpec(
        shape=(5, 4, 3),
        slice_spacing=-2.5,
        origin=(-20.0, -15.0, 10.0),
    )
    # stored[k] has k*100 for the descending datasets: after ascending sort, slice 0 has k=4 (400s).
    write_mutated_ct_series(dir_desc, spec_desc)
    ct_desc = load_ct_series(dir_desc)
    assert ct_desc.image.geometry.origin[2] == pytest.approx(0.0)
    assert ct_desc.image.geometry.spacing[0] == pytest.approx(2.5)
    # Original slice k=4 (stored[4,0,0]=400 -> HU=-624) is now at index 0.
    assert float(ct_desc.image.array[0, 0, 0]) == pytest.approx(400.0 - 1024.0)
    assert float(ct_desc.image.array[4, 0, 0]) == pytest.approx(0.0 - 1024.0)
    assert any(f.code == "instance_number_order_differs" for f in ct_desc.findings)


def test_phantom_known_hu_regions(tmp_path) -> None:
    spec = SyntheticCTSpec(shape=(12, 48, 40))
    write_synthetic_ct_series(tmp_path, spec)
    ct = load_ct_series(tmp_path)
    arr = ct.image.array

    # Corner is air (-1000 HU); center of interior slice is water (0 HU); bone rod reaches +1000 HU
    assert float(arr[6, 0, 0]) == pytest.approx(-1000.0)
    assert float(arr[6, 24, 20]) == pytest.approx(0.0)
    assert float(np.max(arr)) == pytest.approx(1000.0)
    assert float(np.min(arr)) == pytest.approx(-1000.0)


def test_summary_statistics_exact_hand_computed(tmp_path) -> None:
    # 2x2x2 array with stored values giving exact HU values [0, 0, 0, 0, 100, 100, 100, 100]
    spec = SyntheticCTSpec(
        shape=(2, 2, 2),
        pixel_spacing=(2.0, 3.0),
        slice_spacing=4.0,
        rescale_slope=1.0,
        rescale_intercept=0.0,
    )
    stored = np.array(
        [[[0, 0], [0, 0]], [[100, 100], [100, 100]]],
        dtype=np.int16,
    )
    write_mutated_ct_series(tmp_path, spec, stored_values=stored)
    ct = load_ct_series(tmp_path)
    summary = ct.summary()

    assert summary["geometry"]["extent_mm"] == pytest.approx([8.0, 4.0, 6.0])
    intensity = summary["intensity"]
    assert intensity["min"] == pytest.approx(0.0)
    assert intensity["max"] == pytest.approx(100.0)
    assert intensity["mean"] == pytest.approx(50.0)
    assert intensity["std"] == pytest.approx(50.0)
    assert intensity["percentiles"]["p50"] == pytest.approx(50.0)
    assert intensity["voxel_count"] == 8
