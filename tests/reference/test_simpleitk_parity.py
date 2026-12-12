# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest
from pydicom.valuerep import DSfloat

from fixtures.dicom import index_encoded_stored_values, save_datasets, write_mutated_ct_series
from fixtures.rt import build_synthetic_rtdose, save_rt_dataset
from pynumbra.imaging import (
    SyntheticCTSpec,
    build_synthetic_ct_datasets,
    load_ct_series,
    load_rtdose,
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
