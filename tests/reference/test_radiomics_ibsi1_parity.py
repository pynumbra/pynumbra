# SPDX-License-Identifier: Apache-2.0
"""IBSI-1 5x4x4 digital phantom reference benchmark for ``pynumbra.core.radiomics``.

Encodes the official canonical IBSI-1 digital phantom verified directly from
``theibsi/data_sets`` (``ibsi_1_digital_phantom/nifti/image/phantom.nii.gz`` and
``mask/mask.nii.gz``; 5x4x4 ``(x, y, z)`` voxels, 2.0 x 2.0 x 2.0 mm isotropic
spacing, 74 active ROI voxels) laid out explicitly in PyNumbra's
``("slice", "row", "column")`` ``(z, y, x)`` axis order (shape ``(4, 4, 5)``).

Consensus reference values and four-character feature codes are verified
directly from ``theibsi/ibsi_1_data_analysis``
(``data/compare_tables/20191014.xlsx``, sheet ``digital phantom``),
``theibsi/ibsi_identifier/ibsi_concepts.csv``, and
``theibsi/ibsi-doc/docs/03_Image_features.rst`` (Zwanenburg et al., *Radiology*
2020). Note that the official IBSI-1 code for intensity-based mean is ``Q4LE``.

No external dependencies beyond NumPy and PyNumbra are required.

Intentional definitional deltas documented and verified algebraically:

1. ``fo_kurtosis`` computes Pearson (raw) kurtosis ``E[(x-mu)^4] / sigma^4``;
   IBSI-1 ``IPH6`` is excess kurtosis, so ``fo_kurtosis - 3.0 == IPH6``.
2. ``fo_energy`` computes voxel-volume-weighted total energy
   ``sum(x^2) * vox_vol_mm3`` (units ``intensity^2*mm^3``); IBSI-1 ``N8CA`` is
   unweighted ``sum(x^2)``, so ``fo_energy / 8.0 == N8CA``.
3. Shape features (``shape_surface_area_mm2``, ``shape_sphericity``,
   ``shape_surface_to_volume_ratio``) use an axis-aligned exposed voxel-face
   mesh rather than IBSI-1's marching-cubes surface mesh (``C0JK``, ``QCFX``,
   ``2PR5``). ``shape_volume_cc * 1000.0`` matches voxel-counting volume
   ``YEKZ`` exactly (``74 * 8.0 = 592.0 mm^3``).
4. GLCM features (``glcm_contrast``, ``glcm_homogeneity``, ``glcm_energy``,
   ``glcm_correlation``) use PyNumbra's documented 6-connected (3 axial offsets
   ``(0, 0, 1)``, ``(0, 1, 0)``, ``(1, 0, 0)``), symmetric, merged, unweighted
   matrix (with inverse difference ``1 / (1 + |i - j|)``), rather than IBSI-1
   13-direction 26-connected merged matrices (``IAZD``).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from pynumbra.core.image import SpatialGeometry, SpatialImage
from pynumbra.core.radiomics import extract_radiomics_features

pytestmark = pytest.mark.reference

_ATOL_EXACT = 1e-12

# Official IBSI-1 5x4x4 (x, y, z) phantom stored in PyNumbra (slice, row, column) = (z, y, x) order.
# Source: theibsi/data_sets/ibsi_1_digital_phantom/nifti/{image/phantom.nii.gz,mask/mask.nii.gz}
# (NIfTI axcodes ('L', 'P', 'S'), zooms (2.0, 2.0, 2.0) mm; transposed (2, 1, 0)).
_IBSI1_IMAGE_ZYX: NDArray[np.float64] = np.array(
    [
        # z = 0
        [
            [1, 4, 4, 1, 1],
            [1, 4, 6, 1, 1],
            [4, 1, 6, 4, 1],
            [4, 4, 6, 4, 1],
        ],
        # z = 1
        [
            [1, 4, 4, 1, 1],
            [1, 1, 6, 1, 1],
            [1, 1, 3, 1, 1],
            [4, 4, 6, 1, 1],
        ],
        # z = 2
        [
            [1, 4, 4, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 9, 1, 1],
            [1, 1, 6, 1, 1],
        ],
        # z = 3
        [
            [1, 4, 4, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 6, 1, 1],
        ],
    ],
    dtype=np.float64,
)

_IBSI1_MASK_ZYX: NDArray[np.bool_] = np.array(
    [
        # z = 0 (20 active)
        [
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ],
        # z = 1 (19 active; (1, 2, 0) excluded)
        [
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [0, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ],
        # z = 2 (17 active; (2, 0, 3), (2, 0, 4), (2, 2, 2) excluded)
        [
            [1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 0, 1, 1],
            [1, 1, 1, 1, 1],
        ],
        # z = 3 (18 active; (3, 0, 3), (3, 0, 4) excluded)
        [
            [1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ],
    ],
    dtype=np.bool_,
)

# Official 3-significant-figure consensus modes from
# theibsi/ibsi_1_data_analysis/data/compare_tables/20191014.xlsx (sheet: digital phantom).
_IBSI1_CONSENSUS: dict[str, float] = {
    "YEKZ_volume_voxel_mm3": 592.0,
    "C0JK_surface_area_mesh_mm2": 388.0,
    "2PR5_surface_to_volume_ratio_mesh": 0.698,
    "QCFX_sphericity_mesh": 0.843,
    "Q4LE_mean": 2.15,
    "ECT3_variance": 3.05,
    "KE2A_skewness": 1.08,
    "IPH6_excess_kurtosis": -0.355,
    "Y12H_median": 1.0,
    "QG58_p10": 1.0,
    "8DWT_p90": 4.0,
    "SALO_iqr": 3.0,
    "N8CA_energy": 567.0,
    "TLU2_entropy_bits": 1.27,
    "ACUI_IAZD_glcm_3d_merged_contrast": 5.12,
    "IB1Z_IAZD_glcm_3d_merged_inv_diff": 0.688,
    "8ZQL_IAZD_glcm_3d_merged_asm": 0.291,
    "NI2N_IAZD_glcm_3d_merged_correlation": 0.183,
}

_EXPECTED_FEATURE_KEYS: frozenset[str] = frozenset(
    {
        "fo_mean",
        "fo_std",
        "fo_median",
        "fo_p10",
        "fo_p90",
        "fo_iqr",
        "fo_skewness",
        "fo_kurtosis",
        "fo_entropy",
        "fo_energy",
        "shape_volume_cc",
        "shape_surface_area_mm2",
        "shape_sphericity",
        "shape_surface_to_volume_ratio",
        "glcm_contrast",
        "glcm_homogeneity",
        "glcm_energy",
        "glcm_correlation",
    }
)


def _make_ibsi1_phantom() -> tuple[SpatialImage, SpatialImage]:
    """Construct the canonical IBSI-1 phantom as LPS ``SpatialImage`` objects."""
    geom = SpatialGeometry(
        shape=_IBSI1_IMAGE_ZYX.shape,
        axes=("slice", "row", "column"),
        affine=np.diag([2.0, 2.0, 2.0, 1.0]),
        coordinate_system="LPS",
    )
    image = SpatialImage(array=_IBSI1_IMAGE_ZYX.copy(), geometry=geom, intensity_unit="intensity")
    mask = SpatialImage(array=_IBSI1_MASK_ZYX.copy(), geometry=geom, intensity_unit="mask")
    return image, mask


def _independent_voxel_face_surface_area(
    mask: NDArray[np.bool_],
    spacing_zyx: tuple[float, float, float],
) -> float:
    """Count exposed axis-aligned voxel faces by direct 6-neighbor iteration."""
    sz, sy, sx = spacing_zyx
    nz, ny, nx = mask.shape
    face_areas = (
        ((-1, 0, 0), sy * sx),
        ((1, 0, 0), sy * sx),
        ((0, -1, 0), sz * sx),
        ((0, 1, 0), sz * sx),
        ((0, 0, -1), sz * sy),
        ((0, 0, 1), sz * sy),
    )
    total = 0.0
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                if not mask[z, y, x]:
                    continue
                for (dz, dy, dx), area in face_areas:
                    zz, yy, xx = z + dz, y + dy, x + dx
                    if (
                        zz < 0
                        or zz >= nz
                        or yy < 0
                        or yy >= ny
                        or xx < 0
                        or xx >= nx
                        or not mask[zz, yy, xx]
                    ):
                        total += area
    return total


def _independent_glcm_6_connected(
    image: NDArray[np.float64],
    mask: NDArray[np.bool_],
    *,
    bin_width: float = 1.0,
) -> dict[str, float]:
    """Compute symmetric merged 6-connected unweighted GLCM features via direct loops."""
    roi_vals = image[mask]
    lo = float(np.min(roi_vals))
    q = np.floor((image - lo) / bin_width).astype(np.int64)
    n_g = int(np.max(q[mask])) + 1
    counts = np.zeros((n_g, n_g), dtype=np.float64)
    nz, ny, nx = mask.shape
    offsets = ((0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0))
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                if not mask[z, y, x]:
                    continue
                gi = int(q[z, y, x])
                for dz, dy, dx in offsets:
                    zz, yy, xx = z + dz, y + dy, x + dx
                    if 0 <= zz < nz and 0 <= yy < ny and 0 <= xx < nx and mask[zz, yy, xx]:
                        gj = int(q[zz, yy, xx])
                        counts[gi, gj] += 1.0
    p = counts / float(np.sum(counts))
    contrast = 0.0
    homogeneity = 0.0
    energy = 0.0
    mu = 0.0
    for i in range(n_g):
        for j in range(n_g):
            pij = float(p[i, j])
            contrast += pij * float((i - j) ** 2)
            homogeneity += pij / float(1 + abs(i - j))
            energy += pij * pij
            mu += float(i) * pij
    var = 0.0
    cov = 0.0
    for i in range(n_g):
        for j in range(n_g):
            pij = float(p[i, j])
            var += pij * ((float(i) - mu) ** 2)
            cov += pij * (float(i) - mu) * (float(j) - mu)
    return {
        "glcm_contrast": contrast,
        "glcm_homogeneity": homogeneity,
        "glcm_energy": energy,
        "glcm_correlation": cov / var,
    }


def test_ibsi1_phantom_geometry_and_roi_integrity() -> None:
    """Verify canonical 5x4x4 IBSI-1 phantom layout, excluded voxels, and intensity counts."""
    assert _IBSI1_IMAGE_ZYX.shape == (4, 4, 5)
    assert _IBSI1_MASK_ZYX.shape == (4, 4, 5)
    assert int(np.count_nonzero(_IBSI1_MASK_ZYX)) == 74
    roi_vals = _IBSI1_IMAGE_ZYX[_IBSI1_MASK_ZYX].astype(np.int64)
    unique, counts = np.unique(roi_vals, return_counts=True)
    assert dict(zip(unique.tolist(), counts.tolist(), strict=True)) == {1: 50, 3: 1, 4: 16, 6: 7}
    # Excluded internal voxel (z=2, y=2, x=2) carries outlier intensity 9.
    assert not bool(_IBSI1_MASK_ZYX[2, 2, 2])
    assert _IBSI1_IMAGE_ZYX[2, 2, 2] == 9.0


def test_radiomics_ibsi1_digital_phantom_all_18_features() -> None:
    """Benchmark all 18 ``extract_radiomics_features`` outputs on the IBSI-1 phantom."""
    image, mask = _make_ibsi1_phantom()
    result = extract_radiomics_features(image, mask, roi_name="ibsi1_phantom", bin_width=1.0)
    feats = result.features

    assert set(feats.keys()) == _EXPECTED_FEATURE_KEYS
    assert result.voxel_count == 74
    assert result.n_gray_levels == 6  # Range [1, 6] with bin_width=1.0 (levels 2 and 5 absent).

    # Exact hand-derived ROI distribution: {1: 50, 3: 1, 4: 16, 6: 7}, N = 74, vox_vol = 8.0 mm^3.
    roi_vals = _IBSI1_IMAGE_ZYX[_IBSI1_MASK_ZYX]
    vox_vol_mm3 = 2.0 * 2.0 * 2.0
    exact_mean = 159.0 / 74.0
    exact_var = float(np.mean((roi_vals - exact_mean) ** 2))
    exact_std = math.sqrt(exact_var)
    exact_skew = float(np.mean((roi_vals - exact_mean) ** 3) / (exact_std**3))
    exact_pearson_kurt = float(np.mean((roi_vals - exact_mean) ** 4) / (exact_std**4))
    exact_entropy = -sum((c / 74.0) * math.log2(c / 74.0) for c in (50, 1, 16, 7))

    # 1. Exact/consensus parity for matching intensity statistics and voxel-count volume.
    np.testing.assert_allclose(feats["fo_mean"], exact_mean, atol=_ATOL_EXACT, rtol=0.0)
    np.testing.assert_allclose(feats["fo_mean"], _IBSI1_CONSENSUS["Q4LE_mean"], atol=0.005)

    np.testing.assert_allclose(feats["fo_std"] ** 2, exact_var, atol=_ATOL_EXACT, rtol=0.0)
    np.testing.assert_allclose(feats["fo_std"] ** 2, _IBSI1_CONSENSUS["ECT3_variance"], atol=0.005)

    np.testing.assert_allclose(feats["fo_skewness"], exact_skew, atol=_ATOL_EXACT, rtol=0.0)
    np.testing.assert_allclose(feats["fo_skewness"], _IBSI1_CONSENSUS["KE2A_skewness"], atol=0.005)

    np.testing.assert_allclose(
        feats["fo_median"], _IBSI1_CONSENSUS["Y12H_median"], atol=_ATOL_EXACT
    )
    np.testing.assert_allclose(feats["fo_p10"], _IBSI1_CONSENSUS["QG58_p10"], atol=_ATOL_EXACT)
    np.testing.assert_allclose(feats["fo_p90"], _IBSI1_CONSENSUS["8DWT_p90"], atol=_ATOL_EXACT)
    np.testing.assert_allclose(feats["fo_iqr"], _IBSI1_CONSENSUS["SALO_iqr"], atol=_ATOL_EXACT)

    np.testing.assert_allclose(feats["fo_entropy"], exact_entropy, atol=_ATOL_EXACT, rtol=0.0)
    np.testing.assert_allclose(
        feats["fo_entropy"], _IBSI1_CONSENSUS["TLU2_entropy_bits"], atol=0.005
    )

    np.testing.assert_allclose(
        feats["shape_volume_cc"] * 1000.0,
        _IBSI1_CONSENSUS["YEKZ_volume_voxel_mm3"],
        atol=_ATOL_EXACT,
        rtol=0.0,
    )

    # 2. Intentional definitional deltas verified algebraically against IBSI-1.
    # Pearson kurtosis vs. IBSI-1 excess kurtosis IPH6.
    np.testing.assert_allclose(feats["fo_kurtosis"], exact_pearson_kurt, atol=_ATOL_EXACT, rtol=0.0)
    np.testing.assert_allclose(
        feats["fo_kurtosis"] - 3.0,
        _IBSI1_CONSENSUS["IPH6_excess_kurtosis"],
        atol=0.001,
    )

    # Volume-weighted total energy (intensity^2 * mm^3) vs. IBSI-1 unweighted N8CA (sum(x^2)=567).
    np.testing.assert_allclose(feats["fo_energy"], 567.0 * vox_vol_mm3, atol=_ATOL_EXACT, rtol=0.0)
    np.testing.assert_allclose(
        feats["fo_energy"] / vox_vol_mm3,
        _IBSI1_CONSENSUS["N8CA_energy"],
        atol=_ATOL_EXACT,
        rtol=0.0,
    )

    # Exposed axis-aligned voxel-face mesh vs. IBSI-1 marching-cubes surface mesh.
    expected_area = _independent_voxel_face_surface_area(_IBSI1_MASK_ZYX, (2.0, 2.0, 2.0))
    vol_mm3 = 74.0 * vox_vol_mm3
    expected_svr = expected_area / vol_mm3
    expected_sphericity = (
        (math.pi ** (1.0 / 3.0)) * ((6.0 * vol_mm3) ** (2.0 / 3.0)) / expected_area
    )

    np.testing.assert_allclose(
        feats["shape_surface_area_mm2"], expected_area, atol=_ATOL_EXACT, rtol=0.0
    )
    np.testing.assert_allclose(
        feats["shape_surface_to_volume_ratio"], expected_svr, atol=_ATOL_EXACT, rtol=0.0
    )
    np.testing.assert_allclose(
        feats["shape_sphericity"], expected_sphericity, atol=_ATOL_EXACT, rtol=0.0
    )
    # Voxel-face area exceeds marching-cubes mesh area (488 vs. 388 mm^2), lowering sphericity.
    assert feats["shape_surface_area_mm2"] > _IBSI1_CONSENSUS["C0JK_surface_area_mesh_mm2"]
    assert (
        feats["shape_surface_to_volume_ratio"]
        > _IBSI1_CONSENSUS["2PR5_surface_to_volume_ratio_mesh"]
    )
    assert feats["shape_sphericity"] < _IBSI1_CONSENSUS["QCFX_sphericity_mesh"]

    # 3. Documented 6-connected symmetric merged unweighted GLCM oracle vs. IBSI-1 13-dir IAZD.
    glcm_oracle = _independent_glcm_6_connected(_IBSI1_IMAGE_ZYX, _IBSI1_MASK_ZYX, bin_width=1.0)
    for key, expected_val in glcm_oracle.items():
        np.testing.assert_allclose(feats[key], expected_val, atol=_ATOL_EXACT, rtol=0.0)
    # Confirm expected divergence from IBSI-1 26-connected (13-direction) merged GLCM (IAZD).
    assert not math.isclose(
        feats["glcm_contrast"],
        _IBSI1_CONSENSUS["ACUI_IAZD_glcm_3d_merged_contrast"],
        abs_tol=0.5,
    )
    assert not math.isclose(
        feats["glcm_homogeneity"],
        _IBSI1_CONSENSUS["IB1Z_IAZD_glcm_3d_merged_inv_diff"],
        abs_tol=0.05,
    )
    assert not math.isclose(
        feats["glcm_energy"],
        _IBSI1_CONSENSUS["8ZQL_IAZD_glcm_3d_merged_asm"],
        abs_tol=0.02,
    )
    assert not math.isclose(
        feats["glcm_correlation"],
        _IBSI1_CONSENSUS["NI2N_IAZD_glcm_3d_merged_correlation"],
        abs_tol=0.1,
    )
