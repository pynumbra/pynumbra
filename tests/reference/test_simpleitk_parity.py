# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from pydicom.valuerep import DSfloat

from fixtures.dicom import index_encoded_stored_values, save_datasets, write_mutated_ct_series
from fixtures.rt import build_synthetic_rtdose, save_rt_dataset
from pynumbra.core import (
    BoundingBox3D,
    SpatialGeometry,
    SpatialImage,
    crop_spatial_image,
    resample_image,
)
from pynumbra.evaluation import evaluate_segmentation
from pynumbra.imaging import (
    SyntheticCTSpec,
    build_synthetic_ct_datasets,
    load_ct_series,
    load_mr_series,
    load_rtdose,
    save_nifti,
    write_synthetic_ct_series,
)

sitk = pytest.importorskip("SimpleITK")
pytestmark = pytest.mark.reference


def _assert_sitk_parity(directory) -> None:
    ct = load_ct_series(directory)
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(directory))
    assert len(series_ids) == 1
    file_names = reader.GetGDCMSeriesFileNames(str(directory), series_ids[0])
    reader.SetFileNames(file_names)
    sitk_img = reader.Execute()

    geom = ct.image.geometry
    np.testing.assert_allclose(sitk_img.GetOrigin(), geom.origin, atol=1e-6, rtol=0.0)
    # SimpleITK GetSpacing() is (col, row, slice) == reversed PyNumbra (slice, row, col)
    np.testing.assert_allclose(sitk_img.GetSpacing(), geom.spacing[::-1], atol=1e-6, rtol=0.0)
    # SimpleITK GetDirection() columns are [X, Y, n] == reversed PyNumbra columns [n, Y, X]
    sitk_dir = np.asarray(sitk_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    np.testing.assert_allclose(sitk_dir[:, ::-1], geom.direction, atol=1e-6, rtol=0.0)

    sitk_arr = sitk.GetArrayFromImage(sitk_img).astype(np.float32)
    np.testing.assert_allclose(sitk_arr, ct.image.array, atol=1e-4, rtol=0.0)


def test_sitk_parity_axial_anisotropic(tmp_path) -> None:
    spec = SyntheticCTSpec(
        shape=(5, 4, 3),
        pixel_spacing=(0.5, 0.8),
        slice_spacing=3.0,
        origin=(-100.0, -50.0, 20.0),
    )
    write_mutated_ct_series(tmp_path, spec)
    _assert_sitk_parity(tmp_path)


def test_sitk_parity_double_oblique(tmp_path) -> None:
    spec = SyntheticCTSpec(
        shape=(4, 5, 6),
        pixel_spacing=(0.5, 0.75),
        slice_spacing=2.0,
        origin=(10.0, -20.0, 30.0),
        row_direction=(0.36, 0.48, 0.8),
        column_direction=(0.8, -0.6, 0.0),
    )
    write_mutated_ct_series(tmp_path, spec)
    _assert_sitk_parity(tmp_path)


def test_sitk_parity_shuffled(tmp_path) -> None:
    spec = SyntheticCTSpec(shape=(8, 6, 5))
    stored = index_encoded_stored_values(spec.shape)
    write_synthetic_ct_series(tmp_path, spec, stored_values=stored, filename_order="shuffled")
    _assert_sitk_parity(tmp_path)


def test_sitk_parity_per_slice_intercept(tmp_path) -> None:
    spec = SyntheticCTSpec(shape=(5, 4, 3), rescale_slope=1.0, rescale_intercept=-1024.0)
    stored = index_encoded_stored_values(spec.shape)
    datasets = build_synthetic_ct_datasets(spec, stored_values=stored)
    for k, ds in enumerate(datasets):
        ds.RescaleIntercept = DSfloat(-1024.0 + 3 * k, auto_format=True)
    save_datasets(tmp_path, datasets)
    _assert_sitk_parity(tmp_path)


def test_sitk_parity_default_phantom(tmp_path) -> None:
    write_synthetic_ct_series(tmp_path)
    _assert_sitk_parity(tmp_path)


def test_sitk_parity_rtdose(tmp_path) -> None:
    dose_arr = np.linspace(0.0, 60.0, 4 * 6 * 5, dtype=np.float64).reshape(4, 6, 5)
    dose_path = save_rt_dataset(
        build_synthetic_rtdose(
            dose_arr,
            pixel_spacing=(1.5, 2.0),
            slice_spacing=3.0,
            origin=(-12.0, 5.0, -20.0),
            dose_grid_scaling=0.01,
        ),
        tmp_path / "rtdose.dcm",
    )
    rt_dose = load_rtdose(dose_path)
    sitk_img = sitk.ReadImage(str(dose_path))

    geom = rt_dose.image.geometry
    np.testing.assert_allclose(sitk_img.GetOrigin(), geom.origin, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(sitk_img.GetSpacing(), geom.spacing[::-1], atol=1e-6, rtol=0.0)
    sitk_dir = np.asarray(sitk_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    np.testing.assert_allclose(sitk_dir[:, ::-1], geom.direction, atol=1e-6, rtol=0.0)
    sitk_scaled = sitk.GetArrayFromImage(sitk_img).astype(np.float64) * rt_dose.dose_grid_scaling
    np.testing.assert_allclose(sitk_scaled.astype(np.float32), rt_dose.image.array, atol=1e-4)


def test_sitk_parity_resample_linear_and_nearest() -> None:
    src_geom = SpatialGeometry(shape=(5, 6, 7), affine=np.diag([2.0, 2.0, 2.0, 1.0]))
    tgt_geom = SpatialGeometry(shape=(9, 11, 13), affine=np.diag([1.0, 1.0, 1.0, 1.0]))

    kk, jj, ii = np.meshgrid(
        np.arange(5, dtype=np.float32),
        np.arange(6, dtype=np.float32),
        np.arange(7, dtype=np.float32),
        indexing="ij",
    )
    src_arr = (3.0 * kk + 2.0 * jj + ii).astype(np.float32)
    res_lin = resample_image(
        SpatialImage(array=src_arr, geometry=src_geom, intensity_unit="Gy"),
        tgt_geom,
        interpolation="linear",
    )

    sitk_src = sitk.GetImageFromArray(src_arr)
    sitk_src.SetSpacing((2.0, 2.0, 2.0))
    sitk_src.SetOrigin((0.0, 0.0, 0.0))
    sitk_ref = sitk.Image((13, 11, 9), sitk.sitkFloat32)
    sitk_ref.SetSpacing((1.0, 1.0, 1.0))
    sitk_ref.SetOrigin((0.0, 0.0, 0.0))
    sitk_lin = sitk.Resample(sitk_src, sitk_ref, sitk.Transform(), sitk.sitkLinear, 0.0)
    np.testing.assert_allclose(sitk.GetArrayFromImage(sitk_lin), res_lin.array, atol=1e-4)


def test_sitk_parity_nifti_export_double_oblique(tmp_path) -> None:
    pytest.importorskip("nibabel")
    spec = SyntheticCTSpec(
        shape=(5, 10, 8),
        pixel_spacing=(0.5, 0.75),
        slice_spacing=2.0,
        origin=(10.0, -20.0, 30.0),
        row_direction=(0.36, 0.48, 0.8),
        column_direction=(0.8, -0.6, 0.0),
    )
    ct_dir = tmp_path / "ct"
    write_synthetic_ct_series(ct_dir, spec=spec)
    ct = load_ct_series(ct_dir)

    nii_path = tmp_path / "oblique_slicer.nii.gz"
    save_nifti(ct.image, nii_path)

    # SimpleITK reads NIfTI-1 RAS headers and converts back to ITK LPS!
    sitk_img = sitk.ReadImage(str(nii_path))
    geom = ct.image.geometry
    np.testing.assert_allclose(sitk_img.GetOrigin(), geom.origin, atol=1e-4, rtol=0.0)
    np.testing.assert_allclose(sitk_img.GetSpacing(), geom.spacing[::-1], atol=1e-5, rtol=0.0)
    sitk_dir = np.asarray(sitk_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    np.testing.assert_allclose(sitk_dir[:, ::-1], geom.direction, atol=1e-5, rtol=0.0)
    np.testing.assert_allclose(sitk.GetArrayFromImage(sitk_img), ct.image.array, atol=1e-4)


def test_sitk_parity_segmentation_hausdorff() -> None:
    geom = SpatialGeometry(
        shape=(10, 12, 14),
        affine=np.diag([2.5, 1.2, 0.8, 1.0]),
        coordinate_system="LPS",
    )
    ref_arr = np.zeros((10, 12, 14), dtype=bool)
    ref_arr[2:6, 3:8, 3:9] = True
    pred_arr = np.zeros((10, 12, 14), dtype=bool)
    pred_arr[3:8, 4:9, 3:11] = True

    ref_img = SpatialImage(array=ref_arr, geometry=geom, intensity_unit="mask")
    pred_img = SpatialImage(array=pred_arr, geometry=geom, intensity_unit="mask")
    pn_metrics = evaluate_segmentation(pred_img, ref_img, tolerance_mm=2.0)

    sitk_ref = sitk.GetImageFromArray(ref_arr.astype(np.uint8))
    sitk_pred = sitk.GetImageFromArray(pred_arr.astype(np.uint8))
    for img in (sitk_ref, sitk_pred):
        img.SetSpacing(geom.spacing[::-1])
        img.SetOrigin(tuple(float(v) for v in geom.origin))

    overlap = sitk.LabelOverlapMeasuresImageFilter()
    overlap.Execute(sitk_ref, sitk_pred)
    assert pn_metrics.dice == pytest.approx(overlap.GetDiceCoefficient(), abs=1e-6)

    hd_filter = sitk.HausdorffDistanceImageFilter()
    hd_filter.Execute(sitk_ref, sitk_pred)
    assert pn_metrics.max_hausdorff_mm == pytest.approx(hd_filter.GetHausdorffDistance(), abs=1e-5)


def test_sitk_parity_mr_series(tmp_path) -> None:
    spec = SyntheticCTSpec(
        shape=(4, 5, 6),
        pixel_spacing=(0.6, 0.8),
        slice_spacing=2.5,
        origin=(-10.0, 15.0, -25.0),
        row_direction=(0.36, 0.48, 0.8),
        column_direction=(0.8, -0.6, 0.0),
        rescale_slope=1.0,
        rescale_intercept=0.0,
    )
    stored = index_encoded_stored_values(spec.shape)
    datasets = build_synthetic_ct_datasets(spec, stored_values=stored)
    for ds in datasets:
        ds.Modality = "MR"
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
        ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"  # type: ignore[assignment]
        del ds.RescaleSlope
        del ds.RescaleIntercept
    save_datasets(tmp_path, datasets)

    mr = load_mr_series(tmp_path)
    reader = sitk.ImageSeriesReader()
    sids = reader.GetGDCMSeriesIDs(str(tmp_path))
    reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(tmp_path), sids[0]))
    sitk_img = reader.Execute()

    geom = mr.image.geometry
    np.testing.assert_allclose(sitk_img.GetOrigin(), geom.origin, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(sitk_img.GetSpacing(), geom.spacing[::-1], atol=1e-6, rtol=0.0)
    sitk_dir = np.asarray(sitk_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    np.testing.assert_allclose(sitk_dir[:, ::-1], geom.direction, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(sitk_img).astype(np.float32), mr.image.array, atol=1e-4, rtol=0.0
    )


def test_sitk_parity_crop_spatial_image_oblique() -> None:
    dir_mat = np.array(
        [
            [0.36, 0.80, -0.48],
            [0.48, -0.60, -0.64],
            [0.80, 0.00, 0.60],
        ],
        dtype=np.float64,
    )
    spacing = np.array([2.5, 1.2, 0.8], dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = dir_mat * spacing[None, :]
    affine[:3, 3] = [10.0, -20.0, 30.0]
    shape = (8, 10, 12)
    arr = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    geom = SpatialGeometry(shape=shape, affine=affine, coordinate_system="LPS")
    img = SpatialImage(array=arr, geometry=geom, intensity_unit="HU")

    bbox = BoundingBox3D(
        slice_start=2,
        slice_stop=6,
        row_start=3,
        row_stop=8,
        col_start=4,
        col_stop=11,
        margin_mm=(0.0, 0.0, 0.0),
    )
    cropped = crop_spatial_image(img, bbox)

    sitk_src = sitk.GetImageFromArray(arr)
    sitk_src.SetOrigin(tuple(float(v) for v in geom.origin))
    sitk_src.SetSpacing(geom.spacing[::-1])
    sitk_src.SetDirection(tuple(float(v) for v in geom.direction[:, ::-1].ravel()))
    sitk_cropped = sitk.RegionOfInterest(
        sitk_src,
        size=(
            bbox.col_stop - bbox.col_start,
            bbox.row_stop - bbox.row_start,
            bbox.slice_stop - bbox.slice_start,
        ),
        index=(bbox.col_start, bbox.row_start, bbox.slice_start),
    )

    np.testing.assert_allclose(sitk_cropped.GetOrigin(), cropped.geometry.origin, atol=1e-6)
    np.testing.assert_allclose(sitk_cropped.GetSpacing(), cropped.geometry.spacing[::-1], atol=1e-6)
    sitk_dir = np.asarray(sitk_cropped.GetDirection(), dtype=np.float64).reshape(3, 3)
    np.testing.assert_allclose(sitk_dir[:, ::-1], cropped.geometry.direction, atol=1e-6)
    np.testing.assert_allclose(sitk.GetArrayFromImage(sitk_cropped), cropped.array, atol=1e-5)
