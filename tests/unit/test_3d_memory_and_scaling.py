# SPDX-License-Identifier: Apache-2.0
"""Memory, scaling, fallback, and numerical-parity regression tests for 3D workloads."""

from __future__ import annotations

import importlib
import math
import time
import tracemalloc

import numpy as np
import pytest

from pynumbra.analysis.interventions import (
    _edt_3d_numpy,
    _shift_trilinear_numpy,
    perturb_mask_mm,
)
from pynumbra.analysis.uncertainty import (
    EnsembleUncertainty,
    ensemble_uncertainty,
    predictive_entropy,
)
from pynumbra.artifacts.hashing import sha256_array
from pynumbra.core import (
    AffineTransform,
    SpatialGeometry,
    SpatialImage,
    analyze_mask_instances,
    compute_displacement_jacobian,
    compute_mask_bounding_box_mm,
    extract_radiomics_features,
    label_connected_components_3d,
    normalize_intensity,
    resample_image,
    warp_image_dvf,
)
from pynumbra.core._metrics import _average_ranks
from pynumbra.core.instances import (
    _build_instance_scratch,
    _find_label_bboxes_numpy,
    _label_connected_components_3d_numpy,
)
from pynumbra.core.resampling import _pull_map_indices, _resample_linear
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.evaluation.dose import compute_gamma_index
from pynumbra.evaluation.segmentation import (
    _extract_surface,
    _inplane_contour_edge_lengths,
    _min_surface_distances,
    evaluate_segmentation,
)
from pynumbra.imaging.rt import load_rtdose

_MIB = 1024 * 1024


def _block_scipy(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = importlib.import_module

    def _blocked(name: str, package: str | None = None) -> object:
        if name.startswith("scipy"):
            raise ImportError("Simulated missing scipy")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _blocked)


def _reference_average_ranks(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(sorted_vals.size, dtype=np.float64)
    idx = 0
    n = int(sorted_vals.size)
    while idx < n:
        end = idx + 1
        while end < n and sorted_vals[end] == sorted_vals[idx]:
            end += 1
        ranks[order[idx:end]] = 0.5 * ((idx + 1) + end)
        idx = end
    return ranks


def _reference_gamma_index(
    pred: np.ndarray,
    ref: np.ndarray,
    spacing: tuple[float, float, float],
    *,
    dd_pct: float = 3.0,
    dta_mm: float = 3.0,
    dose_threshold_pct: float = 10.0,
    local_normalization: bool = False,
    search_radius_factor: float = 1.5,
) -> tuple[float, float, float, float, np.ndarray]:
    ref64 = ref.astype(np.float64)
    pred64 = pred.astype(np.float64)
    max_ref = float(np.max(ref64))
    thresh = max((dose_threshold_pct / 100.0) * max_ref, 1e-12)
    coords = np.argwhere(ref64 >= thresh)
    sz, sy, sx = spacing
    max_dist = dta_mm * search_radius_factor
    rz, ry, rx = math.ceil(max_dist / sz), math.ceil(max_dist / sy), math.ceil(max_dist / sx)
    dz, dy, dx = np.meshgrid(
        np.arange(-rz, rz + 1),
        np.arange(-ry, ry + 1),
        np.arange(-rx, rx + 1),
        indexing="ij",
    )
    d2 = ((dz * sz) ** 2 + (dy * sy) ** 2 + (dx * sx) ** 2) / (dta_mm**2)
    keep = d2 <= (search_radius_factor**2) + 1e-12
    padded = np.pad(pred64, ((rz, rz), (ry, ry), (rx, rx)), constant_values=np.inf)
    ref_eval = ref64[coords[:, 0], coords[:, 1], coords[:, 2]]
    dd = (
        np.maximum((dd_pct / 100.0) * ref_eval, 1e-12)
        if local_normalization
        else np.full(coords.shape[0], (dd_pct / 100.0) * max_ref, dtype=np.float64)
    )
    min_g2 = np.full(coords.shape[0], np.inf, dtype=np.float64)
    kz, jy, ix = coords[:, 0] + rz, coords[:, 1] + ry, coords[:, 2] + rx
    for dzk, dyj, dxi, d2v in zip(dz[keep], dy[keep], dx[keep], d2[keep], strict=True):
        cand = padded[kz + int(dzk), jy + int(dyj), ix + int(dxi)]
        np.minimum(min_g2, float(d2v) + ((cand - ref_eval) / dd) ** 2, out=min_g2)
    gammas = np.sqrt(min_g2)
    g_map = np.zeros(ref64.shape, dtype=np.float32)
    g_map[coords[:, 0], coords[:, 1], coords[:, 2]] = gammas.astype(np.float32)
    return (
        float(np.mean(gammas <= 1.0)),
        float(np.mean(gammas)),
        float(np.max(gammas)),
        float(np.percentile(gammas, 95.0)),
        g_map,
    )


def _reference_label_partition(labels: np.ndarray) -> list[tuple[tuple[int, int, int], ...]]:
    groups: dict[int, list[tuple[int, int, int]]] = {}
    for z, y, x in np.argwhere(labels > 0):
        groups.setdefault(int(labels[z, y, x]), []).append((int(z), int(y), int(x)))
    return sorted(tuple(sorted(v)) for v in groups.values())


# ---------------------------------------------------------------------------
# AUD-09: Bounded surface distances & tight bbox cropping
# ---------------------------------------------------------------------------


def test_aud09_surface_distances_parity_and_bounded_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("scipy.spatial")
    rng = np.random.default_rng(9)
    pts_a = rng.normal(0.0, 50.0, size=(20_000, 3))
    pts_b = rng.normal(5.0, 50.0, size=(20_000, 3))

    tracemalloc.start()
    d_scipy = _min_surface_distances(pts_a, pts_b)
    _, peak_scipy = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_scipy < 100 * _MIB

    # Also verify full evaluation parity (incl. cropped surface/APL) with and without scipy.
    geom = SpatialGeometry(shape=(40, 48, 52), affine=np.diag([2.0, 1.0, 1.5, 1.0]))
    pred_arr = np.zeros(geom.shape, dtype=np.bool_)
    ref_arr = np.zeros(geom.shape, dtype=np.bool_)
    pred_arr[12:24, 15:29, 18:34] = True
    ref_arr[14:26, 16:30, 17:32] = True
    pred_img = SpatialImage(array=pred_arr, geometry=geom, intensity_unit="mask")
    ref_img = SpatialImage(array=ref_arr, geometry=geom, intensity_unit="mask")
    metrics_scipy = evaluate_segmentation(pred_img, ref_img, tolerance_mm=2.0)

    # Empty mask APL path with cropped tight bbox.
    empty_img = SpatialImage(
        array=np.zeros(geom.shape, dtype=np.bool_), geometry=geom, intensity_unit="mask"
    )
    empty_pred = evaluate_segmentation(empty_img, ref_img, tolerance_mm=2.0)
    assert empty_pred.added_path_length_mm == pytest.approx(
        float(np.sum(_inplane_contour_edge_lengths(ref_arr, geom.spacing)))
    )
    empty_coords, empty_areas = _extract_surface(
        np.zeros((6, 6, 6), dtype=np.bool_), (1.0, 1.0, 1.0)
    )
    assert empty_coords.shape == (0, 3)
    assert empty_areas.shape == (0,)

    _block_scipy(monkeypatch)
    tracemalloc.start()
    d_numpy = _min_surface_distances(pts_a, pts_b)
    _, peak_numpy = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_numpy < 100 * _MIB
    np.testing.assert_allclose(d_numpy, d_scipy, atol=1e-9, rtol=0.0)

    metrics_numpy = evaluate_segmentation(pred_img, ref_img, tolerance_mm=2.0)
    assert metrics_numpy.dice == pytest.approx(metrics_scipy.dice, abs=1e-12)
    assert metrics_numpy.surface_dice == pytest.approx(metrics_scipy.surface_dice, abs=1e-12)
    assert metrics_numpy.hd95_mm == pytest.approx(metrics_scipy.hd95_mm, abs=1e-9)
    assert metrics_numpy.max_hausdorff_mm == pytest.approx(metrics_scipy.max_hausdorff_mm, abs=1e-9)
    assert metrics_numpy.mean_surface_distance_mm == pytest.approx(
        metrics_scipy.mean_surface_distance_mm, abs=1e-9
    )
    assert metrics_numpy.added_path_length_mm == pytest.approx(
        metrics_scipy.added_path_length_mm, abs=1e-12
    )

    with pytest.raises(InputError, match="non-empty"):
        _min_surface_distances(np.empty((0, 3)), pts_b[:2])


# ---------------------------------------------------------------------------
# AUD-10: Chunked resampling, DVF warp, and Jacobian
# ---------------------------------------------------------------------------


def test_aud10_chunked_resampling_dvf_and_jacobian_memory_and_parity() -> None:
    rng = np.random.default_rng(10)
    # Exact parity on small grid for _pull_map_indices, _resample_linear, and Jacobian.
    src_g = SpatialGeometry(shape=(10, 12, 14), affine=np.diag([2.0, 1.5, 1.0, 1.0]))
    tgt_g = SpatialGeometry(
        shape=(20, 12, 14),
        affine=np.array(
            [
                [1.5, 0.0, 0.0, 0.5],
                [0.0, 1.5, 0.0, -0.25],
                [0.0, 0.0, 1.0, 0.5],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )
    src_small = rng.normal(50.0, 30.0, size=src_g.shape).astype(np.float32)
    idx_full = _pull_map_indices(src_g, tgt_g, None)
    idx_part = _pull_map_indices(src_g, tgt_g, None, k_start=5, k_stop=13)
    np.testing.assert_array_equal(idx_part, idx_full[5:13])

    res_direct = _resample_linear(src_small, idx_full, -1000.0)
    res_img = resample_image(
        SpatialImage(array=src_small, geometry=src_g, intensity_unit="HU"),
        tgt_g,
        interpolation="linear",
    )
    np.testing.assert_array_equal(res_img.array, res_direct)
    assert not res_img.array.flags.writeable

    # Affine Jacobian analytical check across chunk boundary (s0=20 > chunk_slices=8).
    sp = (2.0, 1.5, 1.0)
    zz, yy, xx = np.meshgrid(
        np.arange(20, dtype=np.float64) * sp[0],
        np.arange(10, dtype=np.float64) * sp[1],
        np.arange(10, dtype=np.float64) * sp[2],
        indexing="ij",
    )
    disp_aff = np.stack([0.1 * zz + 0.02 * yy, 0.05 * yy, -0.04 * xx], axis=0).astype(np.float64)
    jac = compute_displacement_jacobian(disp_aff, sp)
    assert not jac.flags.writeable
    expected_det = 1.1 * 1.05 * 0.96
    np.testing.assert_allclose(jac, expected_det, atol=1e-12, rtol=0.0)

    # Validation checks in native dtype.
    with pytest.raises(ContractViolationError, match="real numeric"):
        compute_displacement_jacobian(np.zeros((3, 4, 4, 4), dtype=np.complex64), sp)
    bad_disp = disp_aff.copy()
    bad_disp[1, 17, 3, 4] = np.nan
    with pytest.raises(InputError, match="finite"):
        compute_displacement_jacobian(bad_disp, sp)
    with pytest.raises(ContractViolationError, match="real numeric"):
        warp_image_dvf(
            SpatialImage(array=src_small, geometry=src_g, intensity_unit="HU"),
            np.zeros((3, *src_g.shape), dtype=np.complex64),
        )
    bad_warp_disp = np.zeros((3, *src_g.shape), dtype=np.float32)
    bad_warp_disp[2, 9, 3, 4] = np.inf
    with pytest.raises(InputError, match="finite"):
        warp_image_dvf(
            SpatialImage(array=src_small, geometry=src_g, intensity_unit="HU"),
            bad_warp_disp,
            require_non_folding=False,
        )

    # 128^3 float32 memory bounds (< 60 MiB peak).
    g128 = SpatialGeometry(shape=(128, 128, 128), affine=np.diag([2.0, 1.0, 1.0, 1.0]))
    shift_tx = AffineTransform(
        matrix=np.array(
            [[1, 0, 0, 0.5], [0, 1, 0, 0.5], [0, 0, 1, 0.5], [0, 0, 0, 1]], dtype=np.float64
        )
    )
    arr128 = rng.normal(0.0, 100.0, size=g128.shape).astype(np.float32)
    img128 = SpatialImage(array=arr128, geometry=g128, intensity_unit="HU")

    tracemalloc.start()
    out_res = resample_image(img128, g128, interpolation="linear", transform=shift_tx)
    _, peak_res = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert out_res.array.dtype == np.float32
    assert not out_res.array.flags.writeable
    assert peak_res < 60 * _MIB

    disp128 = rng.normal(0.0, 0.05, size=(3, 128, 128, 128)).astype(np.float32)
    tracemalloc.start()
    jac128 = compute_displacement_jacobian(disp128, g128.spacing)
    _, peak_jac = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert jac128.dtype == np.float64
    assert not jac128.flags.writeable
    assert peak_jac < 60 * _MIB

    tracemalloc.start()
    warped128 = warp_image_dvf(img128, disp128, require_non_folding=True)
    _, peak_warp = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert warped128.array.dtype == np.float32
    assert not warped128.array.flags.writeable
    assert peak_warp < 60 * _MIB


# ---------------------------------------------------------------------------
# AUD-11: Streaming Welford ensemble uncertainty
# ---------------------------------------------------------------------------


def test_aud11_streaming_ensemble_uncertainty_parity_and_memory() -> None:
    rng = np.random.default_rng(11)
    # Parity against exact stacked float64 reference for categorical & binary modes.
    raw_members = [rng.random((2, 3, 8, 9, 10), dtype=np.float32) for _ in range(6)]
    members = [m / np.sum(m, axis=1, keepdims=True) for m in raw_members]
    got = ensemble_uncertainty(members, class_axis=1)

    stack = np.stack([m.astype(np.float64) for m in members], axis=0)
    mean_ref = np.mean(stack, axis=0)
    var_ref = np.var(stack, axis=0)
    tot_ent_ref = predictive_entropy(mean_ref, class_axis=1).astype(np.float64)
    exp_ent_ref = np.mean(
        [predictive_entropy(m, class_axis=1).astype(np.float64) for m in members], axis=0
    )
    mi_ref = np.maximum(0.0, tot_ent_ref - exp_ent_ref)

    np.testing.assert_allclose(got.mean_probabilities, mean_ref.astype(np.float32), atol=1e-6)
    np.testing.assert_allclose(got.probability_variance, var_ref.astype(np.float32), atol=1e-6)
    np.testing.assert_allclose(got.predictive_entropy, tot_ent_ref.astype(np.float32), atol=1e-6)
    np.testing.assert_allclose(got.expected_entropy, exp_ent_ref.astype(np.float32), atol=1e-6)
    np.testing.assert_allclose(got.mutual_information, mi_ref.astype(np.float32), atol=1e-6)

    # Binary mode (class_axis=None) and negative class_axis=-1.
    bin_members = [rng.random((12, 10, 8), dtype=np.float32) for _ in range(4)]
    bin_got = ensemble_uncertainty(bin_members, class_axis=None)
    bin_stack = np.stack([m.astype(np.float64) for m in bin_members], axis=0)
    np.testing.assert_allclose(
        bin_got.mean_probabilities, np.mean(bin_stack, axis=0).astype(np.float32), atol=1e-6
    )

    last_members = [np.moveaxis(m, 1, -1) for m in members]
    last_got = ensemble_uncertainty(last_members, class_axis=-1)
    np.testing.assert_allclose(
        np.moveaxis(last_got.mean_probabilities, -1, 1), got.mean_probabilities, atol=1e-6
    )

    # Zero-copy float32 views in EnsembleUncertainty.__post_init__.
    f32 = np.zeros((2, 4, 4), dtype=np.float32)
    eu = EnsembleUncertainty(f32, f32, f32, f32, f32, n_members=2)
    assert np.shares_memory(eu.mean_probabilities, f32)
    assert not eu.mean_probabilities.flags.writeable
    assert f32.flags.writeable

    # Validation edge cases.
    with pytest.raises(ContractViolationError, match="must not be empty"):
        ensemble_uncertainty([np.empty((0, 2)), np.empty((0, 2))])
    with pytest.raises(InputError, match="out of bounds"):
        ensemble_uncertainty(bin_members, class_axis=5)

    # 128^3 (M=5, C=2) memory bound (<< 250 MiB, O(V) independent of M).
    large_members = [rng.random((1, 2, 128, 128, 128), dtype=np.float32) for _ in range(5)]
    tracemalloc.start()
    large_res = ensemble_uncertainty(large_members, class_axis=1)
    _, peak_5 = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert large_res.n_members == 5
    assert peak_5 < 120 * _MIB


# ---------------------------------------------------------------------------
# AUD-25: Fast pure-NumPy EDT, separable float32 shift, cropped perturb_mask_mm
# ---------------------------------------------------------------------------


def test_aud25_fast_numpy_edt_shift_and_cropped_perturbation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ndimage = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(25)

    # EDT parity across random, all-empty, and all-full masks.
    sp = (3.0, 1.2, 0.8)
    m64 = rng.random((64, 64, 64)) > 0.15
    t0 = time.perf_counter()
    edt_got = _edt_3d_numpy(m64, sp)
    edt_elapsed = time.perf_counter() - t0
    assert edt_elapsed < 0.2
    edt_ref = ndimage.distance_transform_edt(m64, sampling=sp)
    np.testing.assert_allclose(edt_got, edt_ref, atol=1e-10, rtol=0.0)
    assert np.all(_edt_3d_numpy(np.zeros((4, 4, 4), dtype=np.bool_), sp) == 0.0)
    assert np.all(np.isinf(_edt_3d_numpy(np.ones((4, 4, 4), dtype=np.bool_), sp)))

    # Separable float32 shift parity including integer, zero, out-of-bounds, and fractional shifts.
    m_small = rng.random((10, 11, 12)) > 0.65
    for vox_shift in (
        (0.0, 0.0, 0.0),
        (1.0, -2.0, 3.0),
        (0.7, -1.25, 0.4),
        (20.0, 0.0, 0.0),
        (-1e-12, 0.5, 1e-12),
    ):
        got = _shift_trilinear_numpy(m_small, vox_shift)
        ref = (
            ndimage.shift(
                m_small.astype(np.float32), shift=vox_shift, order=1, mode="constant", cval=0.0
            )
            >= 0.5
        )
        np.testing.assert_array_equal(got, ref)

    # 128^3 shift peak memory < 30 MiB.
    m128 = np.zeros((128, 128, 128), dtype=np.bool_)
    m128[32:96, 32:96, 32:96] = True
    tracemalloc.start()
    shifted = _shift_trilinear_numpy(m128, (0.7, -1.3, 0.4))
    _, peak_shift = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert shifted.dtype == np.bool_
    assert peak_shift < 30 * _MIB

    # Cropped perturb_mask_mm parity with scipy blocked vs enabled.
    geom = SpatialGeometry(shape=(24, 28, 32), affine=np.diag([2.5, 1.0, 1.2, 1.0]))
    roi = np.zeros(geom.shape, dtype=np.bool_)
    roi[8:16, 10:18, 12:22] = True
    roi_img = SpatialImage(array=roi, geometry=geom, intensity_unit="mask")
    dil_sp = perturb_mask_mm(roi_img, mode="dilate", radius_mm=3.0)
    ero_sp = perturb_mask_mm(roi_img, mode="erode", radius_mm=2.0)

    _block_scipy(monkeypatch)
    dil_np = perturb_mask_mm(roi_img, mode="dilate", radius_mm=3.0)
    ero_np = perturb_mask_mm(roi_img, mode="erode", radius_mm=2.0)
    np.testing.assert_array_equal(dil_np.perturbed_mask.array, dil_sp.perturbed_mask.array)
    np.testing.assert_array_equal(ero_np.perturbed_mask.array, ero_sp.perturbed_mask.array)


# ---------------------------------------------------------------------------
# AUD-26: Single-pass instance morphometry & run-length union-find CCL
# ---------------------------------------------------------------------------


def test_aud26_single_pass_instances_and_union_find_ccl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ndimage = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(26)

    # Random 3D parity across 6-, 18-, and 26-connectivity.
    for _ in range(12):
        mask_r = rng.random((8, 9, 10)) < float(rng.uniform(0.15, 0.5))
        for conn, rank in ((6, 1), (18, 2), (26, 3)):
            struct = ndimage.generate_binary_structure(3, rank)
            sp_lbl, sp_cnt = ndimage.label(mask_r, structure=struct)
            np_lbl, np_cnt = _label_connected_components_3d_numpy(mask_r, conn)
            assert int(np_cnt) == int(sp_cnt)
            assert _reference_label_partition(np_lbl) == _reference_label_partition(
                np.asarray(sp_lbl)
            )

    # K=100 components on 128^3: verify parity and fast execution both with & without scipy.
    geom = SpatialGeometry(shape=(128, 128, 128), affine=np.diag([2.0, 1.0, 1.0, 1.0]))
    k100 = np.zeros(geom.shape, dtype=np.bool_)
    for i in range(100):
        z = 8 + (i // 25) * 28
        y = 10 + ((i % 25) // 5) * 24
        x = 10 + (i % 5) * 24
        k100[z : z + 4, y : y + 4, x : x + 4] = True
    mask_k100 = SpatialImage(array=k100, geometry=geom, intensity_unit="mask")

    res_sp = analyze_mask_instances(mask_k100, connectivity=26)
    assert res_sp.instance_count == 100

    # Direct fallback check for _find_label_bboxes_numpy and _build_instance_scratch without bbox.
    bboxes_np = _find_label_bboxes_numpy(res_sp.label_map, res_sp.instance_count)
    assert len(bboxes_np) == 100
    scratch_no_bbox = _build_instance_scratch(res_sp.label_map[:16, :24, :24], 1, geom, 2.0)
    assert scratch_no_bbox.voxel_count == 64

    _block_scipy(monkeypatch)
    t0 = time.perf_counter()
    res_np = analyze_mask_instances(mask_k100, connectivity=26)
    dt_np = time.perf_counter() - t0
    assert res_np.instance_count == 100
    assert dt_np < 5.0
    np.testing.assert_array_equal(res_np.label_map, res_sp.label_map)
    for rec_a, rec_b in zip(res_np.instances, res_sp.instances, strict=True):
        assert rec_a.bounding_box == rec_b.bounding_box
        assert rec_a.voxel_count == rec_b.voxel_count
        assert rec_a.centroid_index == pytest.approx(rec_b.centroid_index)
        assert rec_a.max_diameter_mm == pytest.approx(rec_b.max_diameter_mm, rel=1e-12)

    lbl_fb, cnt_fb = label_connected_components_3d(k100[:16, :32, :32], connectivity=6)
    assert cnt_fb >= 1
    assert lbl_fb.dtype == np.int32


# ---------------------------------------------------------------------------
# AUD-27: Vectorized _average_ranks
# ---------------------------------------------------------------------------


def test_aud27_vectorized_average_ranks_parity_and_speed() -> None:
    rng = np.random.default_rng(27)
    for case in (
        np.array([], dtype=np.float64),
        np.array([42.0], dtype=np.float64),
        np.array([3.0, 1.0, 2.0, 1.0, 3.0, 3.0], dtype=np.float64),
        np.array([-0.0, 0.0, 1.0, 1.0, -1.0], dtype=np.float64),
        np.array([np.inf, np.inf, -np.inf, -np.inf, 0.0], dtype=np.float64),
        np.array([np.nan, 1.0, np.nan, 1.0, 2.0], dtype=np.float64),
        rng.choice([0.0, 1.0, 2.0, 3.0], size=1000),
    ):
        np.testing.assert_array_equal(_average_ranks(case), _reference_average_ranks(case))

    big = rng.normal(size=128**3)
    t0 = time.perf_counter()
    ranks = _average_ranks(big)
    dt = time.perf_counter() - t0
    assert ranks.shape == big.shape
    # Generous wall-clock bound to avoid flakes on contended shared CI runners (macOS).
    assert dt < 5.0


# ---------------------------------------------------------------------------
# AUD-28: Chunked contiguous Gamma index
# ---------------------------------------------------------------------------


def test_aud28_chunked_gamma_index_parity_and_memory() -> None:
    rng = np.random.default_rng(28)
    geom = SpatialGeometry(shape=(24, 18, 20), affine=np.diag([2.5, 1.5, 1.2, 1.0]))
    ref_arr = np.maximum(0.0, rng.normal(40.0, 15.0, size=geom.shape)).astype(np.float32)
    pred_arr = np.maximum(0.0, ref_arr + rng.normal(0.0, 1.2, size=geom.shape)).astype(np.float32)
    ref_img = SpatialImage(array=ref_arr, geometry=geom, intensity_unit="Gy")
    pred_img = SpatialImage(array=pred_arr, geometry=geom, intensity_unit="Gy")

    for local_norm in (False, True):
        got = compute_gamma_index(
            pred_img,
            ref_img,
            dd_pct=3.0,
            dta_mm=3.0,
            dose_threshold_pct=10.0,
            local_normalization=local_norm,
            return_map=True,
        )
        pr, mg, mx, p95, g_map = _reference_gamma_index(
            pred_arr,
            ref_arr,
            geom.spacing,
            local_normalization=local_norm,
        )
        assert got.pass_rate == pytest.approx(pr, abs=1e-12)
        assert got.mean_gamma == pytest.approx(mg, abs=1e-12)
        assert got.max_gamma == pytest.approx(mx, abs=1e-12)
        assert got.p95_gamma == pytest.approx(p95, abs=1e-12)
        assert got.gamma_map is not None
        np.testing.assert_allclose(got.gamma_map.array, g_map, atol=1e-6, rtol=0.0)

    # 128^3 float32 memory bound.
    g128 = SpatialGeometry(shape=(128, 128, 128), affine=np.diag([2.0, 1.0, 1.0, 1.0]))
    r128 = np.maximum(0.0, rng.normal(50.0, 10.0, size=g128.shape)).astype(np.float32)
    p128 = r128 + np.float32(0.2)
    tracemalloc.start()
    gamma128 = compute_gamma_index(
        SpatialImage(array=p128, geometry=g128, intensity_unit="Gy"),
        SpatialImage(array=r128, geometry=g128, intensity_unit="Gy"),
    )
    _, peak_gamma = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert gamma128.pass_rate == pytest.approx(1.0)
    assert peak_gamma < 60 * _MIB


# ---------------------------------------------------------------------------
# AUD-38: Zero-copy hashing, in-place norm, frame-wise RTDOSE, bincount GLCM
# ---------------------------------------------------------------------------


def test_aud38_hashing_normalization_rtdose_and_glcm_parity(tmp_path) -> None:
    from fixtures.rt import build_synthetic_rtdose, save_rt_dataset

    # Zero-copy sha256_array on 256^3 float32 (< 1 MiB peak) and empty/scalar edge cases.
    arr256 = np.zeros((256, 256, 256), dtype=np.float32)
    tracemalloc.start()
    digest = sha256_array(arr256)
    _, peak_hash = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(digest) == 64
    assert peak_hash < 1 * _MIB
    assert len(sha256_array(np.empty((0, 3), dtype=np.float32))) == 64
    assert len(sha256_array(np.array(3.5, dtype=np.float32))) == 64

    # In-place float32 normalization and axis-any bbox extraction.
    rng = np.random.default_rng(38)
    geom = SpatialGeometry(shape=(16, 20, 24), affine=np.diag([2.0, 1.0, 1.0, 1.0]))
    vals = rng.normal(100.0, 25.0, size=geom.shape).astype(np.float32)
    img = SpatialImage(array=vals, geometry=geom, intensity_unit="HU")
    z_img = normalize_intensity(img, method="zscore")
    assert z_img.array.dtype == np.float32
    assert float(np.mean(z_img.array)) == pytest.approx(0.0, abs=1e-5)
    assert float(np.std(z_img.array)) == pytest.approx(1.0, abs=1e-5)
    # Confirm non-finite rejection on unmasked volume.
    bad_vals = vals.copy()
    bad_vals[12, 3, 4] = np.nan
    with pytest.raises(InputError, match="finite"):
        normalize_intensity(SpatialImage(array=bad_vals, geometry=geom, intensity_unit="HU"))

    m_arr = np.zeros(geom.shape, dtype=np.bool_)
    m_arr[3:10, 5:14, 7:19] = True
    mask_img = SpatialImage(array=m_arr, geometry=geom, intensity_unit="mask")
    bbox = compute_mask_bounding_box_mm(mask_img, margin_mm=(2.0, 1.0, 1.0))
    assert (bbox.slice_start, bbox.slice_stop) == (2, 11)
    assert (bbox.row_start, bbox.row_stop) == (4, 15)
    assert (bbox.col_start, bbox.col_stop) == (6, 20)

    # Frame-wise RTDOSE rescaling exact match.
    dose_arr = np.linspace(0.0, 60.0, 5 * 8 * 10, dtype=np.float64).reshape(5, 8, 10)
    ds = build_synthetic_rtdose(
        dose_arr,
        pixel_spacing=(1.5, 2.0),
        slice_spacing=3.0,
        origin=(-10.0, 0.0, -5.0),
        dose_grid_scaling=0.01,
    )
    dose_path = save_rt_dataset(ds, tmp_path / "rtdose_aud38.dcm")
    loaded = load_rtdose(dose_path)
    expected = (ds.pixel_array.astype(np.float64) * float(ds.DoseGridScaling)).astype(np.float32)
    np.testing.assert_array_equal(loaded.image.array, expected)

    # Bincount GLCM matches exact np.add.at formula bit-for-bit.
    rad_res = extract_radiomics_features(img, mask_img, bin_width=10.0, max_glcm_levels=16)
    sub_m = m_arr[3:10, 5:14, 7:19]
    sub_v = vals[3:10, 5:14, 7:19].astype(np.float64)
    lo = float(np.min(vals[m_arr].astype(np.float64)))
    raw_bins = np.floor((vals[m_arr].astype(np.float64) - lo) / 10.0).astype(np.int64)
    n_bins = int(np.max(raw_bins)) + 1
    n_g = min(max(n_bins, 2), 16)
    sub_q = np.clip(np.floor((sub_v - lo) / 10.0).astype(np.int64), 0, max(n_bins - 1, 0))
    if n_bins > n_g:
        sub_q = np.clip((sub_q * (n_g - 1)) // max(n_bins - 1, 1), 0, n_g - 1)
    glcm_ref = np.zeros((n_g, n_g), dtype=np.float64)
    for dz, dy, dx in ((0, 0, 1), (0, 1, 0), (1, 0, 0)):
        valid = (
            sub_m[: sub_m.shape[0] - dz, : sub_m.shape[1] - dy, : sub_m.shape[2] - dx]
            & sub_m[dz:, dy:, dx:]
        )
        a = sub_q[: sub_m.shape[0] - dz, : sub_m.shape[1] - dy, : sub_m.shape[2] - dx][valid]
        b = sub_q[dz:, dy:, dx:][valid]
        np.add.at(glcm_ref, (a, b), 1.0)
        np.add.at(glcm_ref, (b, a), 1.0)
    p = glcm_ref / float(np.sum(glcm_ref))
    ii, jj = np.meshgrid(np.arange(n_g), np.arange(n_g), indexing="ij")
    assert rad_res.features["glcm_contrast"] == pytest.approx(
        float(np.sum(p * (ii - jj) ** 2)), abs=1e-12
    )
    assert rad_res.features["glcm_energy"] == pytest.approx(float(np.sum(p**2)), abs=1e-12)
    assert rad_res.features["glcm_homogeneity"] == pytest.approx(
        float(np.sum(p / (1.0 + np.abs(ii - jj)))), abs=1e-12
    )


# ---------------------------------------------------------------------------
# CA-001 & CA-002 remediation regressions
# ---------------------------------------------------------------------------


def test_ca001_normalize_intensity_precision_and_overflow_safety() -> None:
    geom = SpatialGeometry(shape=(2, 2, 4), affine=np.eye(4))

    # (a) int32 high-offset zscore must match float64 reference without mantissa loss.
    arr_int32 = (100_000_000 + np.arange(16, dtype=np.int32)).reshape(geom.shape)
    ref_int32_64 = arr_int32.astype(np.float64)
    exp_int32 = (
        (ref_int32_64 - float(np.mean(ref_int32_64))) / float(np.std(ref_int32_64))
    ).astype(np.float32)
    got_int32 = normalize_intensity(
        SpatialImage(array=arr_int32, geometry=geom, intensity_unit="raw"), method="zscore"
    )
    assert got_int32.array.dtype == np.float32
    assert np.all(np.isfinite(got_int32.array))
    np.testing.assert_allclose(got_int32.array, exp_int32, atol=1e-5, rtol=0.0)

    # (b) float64 narrow-range zscore must match float64 reference without cancellation.
    arr_narrow = np.linspace(1.0, 1.0 + 1e-6, 16, dtype=np.float64).reshape(geom.shape)
    exp_narrow = ((arr_narrow - float(np.mean(arr_narrow))) / float(np.std(arr_narrow))).astype(
        np.float32
    )
    got_narrow = normalize_intensity(
        SpatialImage(array=arr_narrow, geometry=geom, intensity_unit="raw"), method="zscore"
    )
    assert got_narrow.array.dtype == np.float32
    assert np.all(np.isfinite(got_narrow.array))
    np.testing.assert_allclose(got_narrow.array, exp_narrow, atol=1e-5, rtol=0.0)

    # (c) float64 huge-range zscore (> float32 max) must not overflow or raise InputError.
    arr_huge = np.linspace(0.0, 1e40, 16, dtype=np.float64).reshape(geom.shape)
    exp_huge = ((arr_huge - float(np.mean(arr_huge))) / float(np.std(arr_huge))).astype(np.float32)
    got_huge = normalize_intensity(
        SpatialImage(array=arr_huge, geometry=geom, intensity_unit="raw"), method="zscore"
    )
    assert got_huge.array.dtype == np.float32
    assert np.all(np.isfinite(got_huge.array))
    np.testing.assert_allclose(got_huge.array, exp_huge, atol=1e-5, rtol=0.0)

    # (d) float32 extreme-range minmax (span > float32 max) must produce exact [0, 1], zero NaNs.
    arr_f32_ext = np.linspace(-2e38, 2e38, 16, dtype=np.float32).reshape(geom.shape)
    ref_ext_64 = arr_f32_ext.astype(np.float64)
    exp_ext = (
        (ref_ext_64 - float(np.min(ref_ext_64)))
        / (float(np.max(ref_ext_64)) - float(np.min(ref_ext_64)))
    ).astype(np.float32)
    got_ext = normalize_intensity(
        SpatialImage(array=arr_f32_ext, geometry=geom, intensity_unit="raw"), method="minmax"
    )
    assert got_ext.array.dtype == np.float32
    assert np.all(np.isfinite(got_ext.array))
    np.testing.assert_allclose(got_ext.array, exp_ext, atol=1e-5, rtol=0.0)

    # Masked float64 window + clip_percentiles + zero_outside_mask path.
    mask_arr = np.zeros(geom.shape, dtype=np.bool_)
    mask_arr[0, :, :] = True
    mask_img = SpatialImage(array=mask_arr, geometry=geom, intensity_unit="mask")
    got_masked_f64 = normalize_intensity(
        SpatialImage(array=arr_huge, geometry=geom, intensity_unit="raw"),
        method="minmax",
        mask=mask_img,
        window=(0.0, 9e39),
        clip_percentiles=(10.0, 90.0),
        zero_outside_mask=True,
    )
    assert np.all(np.isfinite(got_masked_f64.array))
    assert np.all(got_masked_f64.array[~mask_arr] == 0.0)


def test_ca002_sub_ulp_negative_shift_matches_scipy() -> None:
    ndimage = pytest.importorskip("scipy.ndimage")
    ones = np.ones((4, 5, 6), dtype=np.bool_)
    for eps in (1e-16, 1e-17, 1e-20):
        vox_shift = (0.0, -eps, 0.0)
        got = _shift_trilinear_numpy(ones, vox_shift)
        ref = (
            ndimage.shift(
                ones.astype(np.float32), shift=vox_shift, order=1, mode="constant", cval=0.0
            )
            >= 0.5
        )
        np.testing.assert_array_equal(got, ref)
