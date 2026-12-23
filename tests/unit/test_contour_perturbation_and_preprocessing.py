# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json

import numpy as np
import pytest

from pynumbra.analysis import (
    MaskPerturbationResult,
    PerturbationStabilityResult,
    audit_feature_signals,
    evaluate_perturbation_stability,
    perturb_mask_mm,
    summarize_feature_perturbation_stability,
)
from pynumbra.analysis.interventions import _edt_3d_numpy, _shift_trilinear_numpy
from pynumbra.core import (
    BoundingBox3D,
    FeatureTable,
    SpatialGeometry,
    SpatialImage,
    compute_mask_bounding_box_mm,
    crop_spatial_image,
    crop_to_mask_mm,
    normalize_intensity,
)
from pynumbra.core._metrics import icc_absolute_agreement
from pynumbra.errors import ContractViolationError, GeometryError, InputError


def _aniso_geom(shape: tuple[int, int, int] = (9, 15, 15)) -> SpatialGeometry:
    # 3.0 mm slice spacing, 1.0 mm in-plane row/column spacing
    return SpatialGeometry(shape=shape, affine=np.diag([3.0, 1.0, 1.0, 1.0]))


def _make_mask(arr: np.ndarray, geom: SpatialGeometry) -> SpatialImage:
    return SpatialImage(array=arr.astype(np.bool_), geometry=geom, intensity_unit="mask")


def test_anisotropic_mask_perturbation_mm_and_fallback_parity() -> None:
    geom = _aniso_geom((9, 15, 15))
    arr = np.zeros((9, 15, 15), dtype=np.bool_)
    arr[4, 7, 7] = True
    mask = _make_mask(arr, geom)
    orig_copy = arr.copy()

    # Dilate by 2.0 mm: along slice (3.0 mm spacing) neighbors are 3.0 mm > 2.0 mm away,
    # while in-plane (1.0 mm spacing) neighbors within radius 2 mm are included.
    dil = perturb_mask_mm(mask, mode="dilate", radius_mm=2.0)
    assert isinstance(dil, MaskPerturbationResult)
    d_arr = np.asarray(dil.perturbed_mask.array, dtype=np.bool_)
    assert np.count_nonzero(d_arr[3]) == 0
    assert np.count_nonzero(d_arr[5]) == 0
    assert d_arr[4, 5, 7]
    assert d_arr[4, 9, 7]
    assert d_arr[4, 7, 5]
    assert d_arr[4, 7, 9]
    assert not d_arr[4, 4, 7]
    assert dil.original_voxels == 1
    assert dil.perturbed_voxels == 13  # 2D integer disk of radius 2 has 13 pixels
    assert dil.perturbed_mask.lineage[-1].name == "interventions.perturb_mask_mm"
    np.testing.assert_array_equal(mask.array, orig_copy)
    decoded = json.loads(json.dumps(dil.to_dict(), allow_nan=False))
    assert decoded["mode"] == "dilate"

    # Erosion by 1.5 mm empties single-voxel mask and warns; preserve_non_empty restores it.
    er_empty = perturb_mask_mm(mask, mode="erode", radius_mm=1.5, preserve_non_empty=False)
    assert er_empty.perturbed_voxels == 0
    assert any(f.code == "erosion_emptied_mask" for f in er_empty.findings)

    er_keep = perturb_mask_mm(mask, mode="erode", radius_mm=1.5, preserve_non_empty=True)
    assert er_keep.perturbed_voxels == 1
    assert any(f.code == "erosion_emptied_mask" for f in er_keep.findings)

    # Erosion of a 5x5x5 block at border vs interior uses 1-voxel False padding.
    iso_geom = SpatialGeometry(shape=(7, 7, 7), affine=np.diag([1.0, 1.0, 1.0, 1.0]))
    block = np.zeros((7, 7, 7), dtype=np.bool_)
    block[1:6, 1:6, 1:6] = True
    er_block = perturb_mask_mm(_make_mask(block, iso_geom), mode="erode", radius_mm=1.0)
    assert er_block.perturbed_voxels == 27  # interior 3x3x3 survives

    # Shift by (3.0 mm slice, 2.0 mm row, -1.0 mm col) -> (1, 2, -1) voxels.
    shifted = perturb_mask_mm(mask, mode="shift", shift_mm=(3.0, 2.0, -1.0))
    s_arr = np.asarray(shifted.perturbed_mask.array, dtype=np.bool_)
    assert s_arr[5, 9, 6]
    assert np.count_nonzero(s_arr) == 1

    # Shift completely out of bounds warns; preserve_non_empty restores original.
    out_shift = perturb_mask_mm(mask, mode="shift", shift_mm=(100.0, 0.0, 0.0))
    assert out_shift.perturbed_voxels == 0
    assert any(f.code == "shift_emptied_mask" for f in out_shift.findings)

    # Empty mask returns empty mask with warning.
    empty_res = perturb_mask_mm(
        _make_mask(np.zeros((9, 15, 15), dtype=np.bool_), geom), mode="dilate", radius_mm=2.0
    )
    assert empty_res.perturbed_voxels == 0
    assert any(f.code == "empty_input_mask" for f in empty_res.findings)

    # Zero radius returns unchanged copy.
    assert perturb_mask_mm(mask, mode="dilate", radius_mm=0.0).perturbed_voxels == 1
    assert perturb_mask_mm(mask, mode="erode", radius_mm=0.0).perturbed_voxels == 1

    # Pure-NumPy EDT & trilinear shift match scipy.ndimage identically when scipy is installed.
    ndimage = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(11)
    rand_m = rng.random((6, 7, 8)) > 0.85
    sp = (3.0, 1.2, 0.8)
    np.testing.assert_allclose(
        _edt_3d_numpy(~rand_m, sp),
        ndimage.distance_transform_edt(~rand_m, sampling=sp),
        atol=1e-10,
    )
    vox_shift = (0.7, -1.25, 0.4)
    scipy_shifted = (
        ndimage.shift(
            rand_m.astype(np.float32), shift=vox_shift, order=1, mode="constant", cval=0.0
        )
        >= 0.5
    )
    np.testing.assert_array_equal(_shift_trilinear_numpy(rand_m, vox_shift), scipy_shifted)

    # Validation rejections.
    non_mask = SpatialImage(
        array=np.zeros((9, 15, 15), dtype=np.float32), geometry=geom, intensity_unit="HU"
    )
    with pytest.raises(ContractViolationError, match="intensity_unit='mask'"):
        perturb_mask_mm(non_mask, mode="dilate")
    with pytest.raises(InputError, match="shift_mm"):
        perturb_mask_mm(mask, mode="shift", shift_mm=None)
    with pytest.raises(InputError, match="radius_mm"):
        perturb_mask_mm(mask, mode="dilate", radius_mm=-1.0)
    with pytest.raises(InputError, match="Unsupported"):
        perturb_mask_mm(mask, mode="warp")  # type: ignore[arg-type]


def test_icc_and_perturbation_stability_with_signal_audit_integration() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    assert icc_absolute_agreement(a, a) == pytest.approx(1.0)
    assert icc_absolute_agreement(np.full(4, 2.0), np.full(4, 2.0)) == pytest.approx(1.0)
    # Constant bias shift lowers absolute agreement ICC below 1.0.
    assert icc_absolute_agreement(a, a + 2.0) < 0.70

    # High stability -> zero warnings.
    ok_res = evaluate_perturbation_stability(
        a, a + 0.01, perturbation_name="dilate_2mm", threshold=3.5
    )
    assert isinstance(ok_res, PerturbationStabilityResult)
    assert ok_res.spearman_rho == pytest.approx(1.0)
    assert ok_res.n_reclassified == 0
    assert ok_res.findings == ()
    assert json.loads(json.dumps(ok_res.to_dict(), allow_nan=False))["n_samples"] == 5

    # Inverted ranking & high reclassification triggers both warnings.
    bad_res = evaluate_perturbation_stability(
        a,
        a[::-1],
        perturbation_name="erode_4mm",
        threshold=3.0,
        min_spearman_warning=0.85,
        max_reclassification_warning=0.15,
    )
    codes = {f.code for f in bad_res.findings}
    assert "perturbation_rank_instability" in codes
    assert "perturbation_reclassification_high" in codes

    # Feature perturbation stability summary feeds directly into audit_feature_signals.
    rng = np.random.default_rng(7)
    n = 80
    y = np.tile(np.array([0, 1], dtype=np.int64), n // 2)
    sites = np.array(["SiteA"] * (n // 2) + ["SiteB"] * (n // 2))
    f_stable = rng.normal(0.0, 1.0, size=n) + 2.0 * y
    f_fragile = rng.normal(0.0, 1.0, size=n) + 1.5 * y

    base_tbl = FeatureTable(
        modality="rad",
        sample_ids=tuple(f"S{i:03d}" for i in range(n)),
        patient_ids=tuple(f"P{i:03d}" for i in range(n)),
        feature_names=("f_stable", "f_fragile"),
        values=np.column_stack([f_stable, f_fragile]),
    )
    pert_tbl = FeatureTable(
        modality="rad",
        sample_ids=base_tbl.sample_ids,
        patient_ids=base_tbl.patient_ids,
        feature_names=base_tbl.feature_names,
        values=np.column_stack([f_stable + rng.normal(0.0, 0.02, size=n), -f_fragile]),
    )
    stab_map = summarize_feature_perturbation_stability(base_tbl, {"dilate_2mm": pert_tbl})
    assert stab_map["f_stable"] > 0.99
    assert stab_map["f_fragile"] == pytest.approx(-1.0)

    audit = audit_feature_signals(base_tbl, y, sites, perturbation_stability=stab_map)
    by_name = {r.feature_name: r for r in audit.feature_reports}
    assert by_name["f_stable"].perturbation_stability == pytest.approx(stab_map["f_stable"])
    assert by_name["f_fragile"].perturbation_stability == pytest.approx(-1.0)

    with pytest.raises(InputError, match="equal length"):
        evaluate_perturbation_stability([1.0, 2.0], [1.0])
    with pytest.raises(ContractViolationError, match="sample_ids"):
        summarize_feature_perturbation_stability(
            base_tbl, {"p": base_tbl.subset_samples(base_tbl.sample_ids[:10])}
        )


def test_normalize_intensity_and_affine_preserving_crop_oblique() -> None:
    # Double-oblique anisotropic affine (LPS, mm).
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
    affine[:3, 3] = [15.0, -30.0, 42.0]
    shape = (10, 14, 16)
    geom = SpatialGeometry(shape=shape, affine=affine, coordinate_system="LPS")

    rng = np.random.default_rng(99)
    vals = rng.normal(50.0, 20.0, size=shape).astype(np.float32)
    vals[0, 0, 0] = 5000.0  # Extreme outlier outside ROI mask must not affect masked stats.
    img = SpatialImage(array=vals, geometry=geom, intensity_unit="HU")

    m_arr = np.zeros(shape, dtype=np.bool_)
    m_arr[3:6, 5:9, 6:10] = True
    mask = _make_mask(m_arr, geom)

    z_img = normalize_intensity(
        img,
        method="zscore",
        mask=mask,
        clip_percentiles=(5.0, 95.0),
        zero_outside_mask=True,
    )
    assert z_img.intensity_unit == "zscore"
    assert z_img.array.dtype == np.float32
    assert float(np.mean(z_img.array[m_arr])) == pytest.approx(0.0, abs=1e-5)
    assert float(np.std(z_img.array[m_arr])) == pytest.approx(1.0, abs=1e-5)
    assert float(z_img.array[0, 0, 0]) == 0.0
    assert z_img.lineage[-1].name == "image.normalize_intensity"

    mm_img = normalize_intensity(img, method="minmax", mask=mask, window=(0.0, 100.0))
    assert mm_img.intensity_unit == "normalized_0_1"
    assert float(np.min(mm_img.array[m_arr])) == pytest.approx(0.0, abs=1e-6)
    assert float(np.max(mm_img.array[m_arr])) == pytest.approx(1.0, abs=1e-6)

    wc_img = normalize_intensity(img, method="window_clip", window=(-100.0, 200.0))
    assert wc_img.intensity_unit == "HU"
    assert float(np.max(wc_img.array)) == pytest.approx(200.0)

    # Zero-variance / empty mask rejections.
    const_img = SpatialImage(
        array=np.full(shape, 7.0, dtype=np.float32), geometry=geom, intensity_unit="HU"
    )
    with pytest.raises(InputError, match="zero"):
        normalize_intensity(const_img, method="zscore", mask=mask)
    with pytest.raises(InputError, match="zero"):
        normalize_intensity(const_img, method="minmax", mask=mask)
    with pytest.raises(InputError, match="at least one foreground"):
        normalize_intensity(img, mask=_make_mask(np.zeros(shape, dtype=np.bool_), geom))

    # Affine-preserving crop around mask with anisotropic margin_mm.
    bbox = compute_mask_bounding_box_mm(mask, margin_mm=(2.5, 2.0, 1.6))
    assert isinstance(bbox, BoundingBox3D)
    assert bbox.slice_start == 2
    assert bbox.slice_stop == 7
    crop_img, crop_mask = crop_to_mask_mm(img, mask, margin_mm=(2.5, 2.0, 1.6))
    assert crop_img.geometry.shape == bbox.shape
    assert crop_mask.geometry.shape == bbox.shape

    # Every corner & interior voxel of cropped image maps to identical world coord (<1e-12 mm).
    for ck in (0, bbox.shape[0] - 1):
        for cj in (0, bbox.shape[1] - 1):
            for ci in (0, bbox.shape[2] - 1):
                orig_idx = (bbox.slice_start + ck, bbox.row_start + cj, bbox.col_start + ci)
                w_orig = img.geometry.index_to_world(orig_idx)
                w_crop = crop_img.geometry.index_to_world((ck, cj, ci))
                np.testing.assert_allclose(w_crop, w_orig, atol=1e-12, rtol=0.0)
                assert float(crop_img.array[ck, cj, ci]) == float(img.array[orig_idx])

    assert crop_img.lineage[-1].name == "image.crop_spatial_image"

    # Misaligned geometry rejected.
    bad_geom = SpatialGeometry(
        shape=shape,
        affine=affine
        + np.diag([0.0, 0.0, 0.0, 0.0])
        + np.array([[0, 0, 0, 5.0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
    )
    with pytest.raises(GeometryError, match="do not align"):
        crop_to_mask_mm(img, _make_mask(m_arr, bad_geom))
    with pytest.raises(GeometryError, match="exceed image shape"):
        crop_spatial_image(
            img,
            BoundingBox3D(0, shape[0] + 1, 0, 2, 0, 2, (0.0, 0.0, 0.0)),
        )
