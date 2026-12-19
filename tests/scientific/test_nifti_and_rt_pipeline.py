# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fixtures.rt import (
    build_synthetic_rtdose,
    build_synthetic_rtstruct,
    rect_contour_lps,
    save_rt_dataset,
)
from pynumbra.cli import main
from pynumbra.core import CaseRef, SpatialGeometry, SpatialImage
from pynumbra.errors import ContractViolationError, GeometryError, InputError, UnsupportedInputError
from pynumbra.imaging import (
    SyntheticCTSpec,
    align_rt_case,
    export_for_slicer,
    load_ct_series,
    load_nifti,
    load_rtdose,
    load_rtstruct,
    save_nifti,
    write_synthetic_ct_series,
)
from pynumbra.imaging import nifti as nifti_mod


def test_nifti_missing_extra_raises_helpful_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ct_dir = tmp_path / "ct"
    write_synthetic_ct_series(ct_dir, spec=SyntheticCTSpec(shape=(3, 8, 8)))
    ct = load_ct_series(ct_dir)

    def _raise_import(name: str) -> Any:
        raise ImportError(f"No module named {name}")

    monkeypatch.setattr(nifti_mod.importlib, "import_module", _raise_import)
    with pytest.raises(UnsupportedInputError, match=r"pynumbra\[nifti\]"):
        save_nifti(ct.image, tmp_path / "out.nii.gz")


def test_nifti_roundtrip_double_oblique_and_cli_export(tmp_path: Path) -> None:
    pytest.importorskip("nibabel")
    ct_dir = tmp_path / "oblique_ct"
    spec = SyntheticCTSpec(
        shape=(5, 12, 10),
        pixel_spacing=(0.5, 0.75),
        slice_spacing=2.0,
        origin=(10.0, -20.0, 30.0),
        row_direction=(0.36, 0.48, 0.8),
        column_direction=(0.8, -0.6, 0.0),
    )
    write_synthetic_ct_series(ct_dir, spec=spec)
    ct = load_ct_series(ct_dir)

    nii_path = tmp_path / "oblique.nii.gz"
    save_nifti(ct.image, nii_path)
    reloaded = load_nifti(nii_path, intensity_unit="HU")

    assert reloaded.geometry.shape == ct.image.geometry.shape
    assert reloaded.geometry.coordinate_system == "LPS"
    np.testing.assert_allclose(reloaded.geometry.affine, ct.image.geometry.affine, atol=1e-5)
    np.testing.assert_allclose(reloaded.array, ct.image.array, atol=1e-4)

    # Reject overwrite unless overwrite=True and reject invalid extension
    with pytest.raises(InputError, match="already exists"):
        save_nifti(ct.image, nii_path, overwrite=False)
    with pytest.raises(InputError, match=r"\.nii"):
        save_nifti(ct.image, tmp_path / "wrong.nrrd")

    # CLI `pynumbra ct export-nifti`
    cli_out = tmp_path / "cli_ct.nii.gz"
    assert main(["ct", "export-nifti", str(ct_dir), "--out", str(cli_out)]) == 0
    assert cli_out.is_file()


def test_align_rt_case_coarser_dose_resampling_and_slicer_export(tmp_path: Path) -> None:
    pytest.importorskip("nibabel")
    # 1) Planning CT: 8 x 16 x 16 at 1.0 x 1.0 x 1.0 mm
    ct_dir = tmp_path / "ct"
    spec = SyntheticCTSpec(
        shape=(8, 16, 16),
        pixel_spacing=(1.0, 1.0),
        slice_spacing=1.0,
        origin=(0.0, 0.0, 0.0),
    )
    write_synthetic_ct_series(ct_dir, spec=spec)
    ct = load_ct_series(ct_dir)
    for_uid = ct.image.geometry.frame_of_reference_uid
    assert for_uid is not None

    # 2) Coarser RTDOSE: 4 x 8 x 8 at 2.0 x 2.0 x 2.0 mm, uniform 60 Gy across FOV
    dose_arr = np.full((4, 8, 8), 60.0, dtype=np.float64)
    dose_path = save_rt_dataset(
        build_synthetic_rtdose(
            dose_arr,
            pixel_spacing=(2.0, 2.0),
            slice_spacing=2.0,
            origin=(0.0, 0.0, 0.0),
            frame_of_reference_uid=for_uid,
        ),
        tmp_path / "rtdose.dcm",
    )
    rtdose = load_rtdose(dose_path)

    # 3) RTSTRUCT on CT slices 1..4 (4 slices x 6 x 6 = 144 voxels = 0.144 cc)
    polys = [rect_contour_lps(ct.image.geometry, k, (2.5, 8.5), (2.5, 8.5)) for k in range(1, 5)]
    struct_path = save_rt_dataset(
        build_synthetic_rtstruct([(1, "PTV_6000", "PTV", polys)], frame_of_reference_uid=for_uid),
        tmp_path / "rtstruct.dcm",
    )
    rtstruct = load_rtstruct(struct_path)

    aligned = align_rt_case(ct, rtstruct=rtstruct, rtdose=rtdose)
    assert aligned.dose_was_resampled is True
    assert any(f.code == "rtdose_resampled_to_ct_grid" for f in aligned.findings)
    assert aligned.dose is not None
    assert aligned.dose.geometry.shape == ct.image.geometry.shape
    assert "PTV_6000" in aligned.dvhs
    assert aligned.dvhs["PTV_6000"].volume_cc == pytest.approx(0.144, abs=1e-9)
    assert aligned.dvhs["PTV_6000"].mean_gy == pytest.approx(60.0, abs=1e-4)

    # Export Slicer-ready NIfTI bundle + manifest
    slicer_dir = tmp_path / "slicer_bundle"
    files = export_for_slicer(
        aligned,
        slicer_dir,
        case=CaseRef(case_id="HNC-ALIGN-01", timepoint="sim"),
    )
    assert files["ct"].is_file()
    assert files["dose"].is_file()
    assert files["mask:PTV_6000"].is_file()
    assert files["manifest"].is_file()

    # Reload exported mask and confirm exact boolean equality
    reloaded_mask = load_nifti(files["mask:PTV_6000"], intensity_unit="mask")
    np.testing.assert_array_equal(reloaded_mask.array, aligned.masks["PTV_6000"].array)

    manifest_json = json.loads(files["manifest"].read_text(encoding="utf-8"))
    assert manifest_json["outputs"]["dose"]["resampled_to_ct_grid"] is True
    assert manifest_json["outputs"]["dvhs"]["PTV_6000"]["mean_gy"] == pytest.approx(60.0, abs=1e-4)

    # Mismatched FrameOfReferenceUID between CT and RTDOSE must fail loudly
    bad_dose_path = save_rt_dataset(
        build_synthetic_rtdose(dose_arr, frame_of_reference_uid="1.2.3.99999"),
        tmp_path / "bad_rtdose.dcm",
    )
    with pytest.raises(GeometryError, match="FrameOfReferenceUID"):
        align_rt_case(ct, rtdose=load_rtdose(bad_dose_path))


def test_export_for_slicer_extra_maps_roundtrip_validation_and_safety(tmp_path: Path) -> None:
    """extra_maps round-trip, reject grid mismatches, disambiguate slugs, and block traversal."""
    pytest.importorskip("nibabel")
    ct_dir = tmp_path / "ct"
    write_synthetic_ct_series(ct_dir, spec=SyntheticCTSpec(shape=(5, 10, 10)))
    ct = load_ct_series(ct_dir)
    ref_geom = ct.image.geometry
    aligned = align_rt_case(ct)

    pred_arr = np.zeros(ref_geom.shape, dtype=np.bool_)
    pred_arr[1:4, 2:6, 3:7] = True
    pred_img = SpatialImage(array=pred_arr, geometry=ref_geom, intensity_unit="mask")

    err_arr = np.linspace(0.0, 2.0, num=int(np.prod(ref_geom.shape)), dtype=np.float32).reshape(
        ref_geom.shape
    )
    err_img = SpatialImage(array=err_arr, geometry=ref_geom, intensity_unit="code")

    out_dir = tmp_path / "slicer_extra"
    written = export_for_slicer(
        aligned,
        out_dir,
        case=CaseRef(case_id="EXTRA-01", timepoint="tp0"),
        extra_maps={
            "prediction_mask": pred_img,
            "error_map": err_img,
            "pred/mask": pred_img,
            "pred mask": err_img,
            "../escape_map": err_img,
            "..": pred_img,
        },
    )

    # All files must reside strictly inside out_dir (no path traversal)
    resolved_out = out_dir.resolve()
    assert not (tmp_path / "escape_map.nii.gz").exists()
    for p in written.values():
        assert p.is_file()
        assert p.resolve().is_relative_to(resolved_out)

    # Slug collision disambiguation: all written filenames must be unique
    all_names = [p.name for p in written.values()]
    assert len(all_names) == len(set(all_names))

    # Round-trip check via load_nifti
    reloaded_pred = load_nifti(written["extra:prediction_mask"], intensity_unit="mask")
    np.testing.assert_array_equal(reloaded_pred.array, pred_arr)
    reloaded_err = load_nifti(written["extra:error_map"], intensity_unit="code")
    np.testing.assert_allclose(reloaded_err.array, err_arr, atol=1e-5)

    # Manifest records extra_maps metadata cleanly without host paths
    manifest_text = written["manifest"].read_text(encoding="utf-8")
    assert str(tmp_path) not in manifest_text
    manifest_json = json.loads(manifest_text)
    assert set(manifest_json["outputs"]["extra_maps"]) == {
        "..",
        "../escape_map",
        "error_map",
        "pred mask",
        "pred/mask",
        "prediction_mask",
    }
    assert manifest_json["outputs"]["extra_maps"]["prediction_mask"]["shape"] == [5, 10, 10]

    # Overwrite=False fails loudly before partial writes
    with pytest.raises(InputError, match="already exists"):
        export_for_slicer(
            aligned,
            out_dir,
            extra_maps={"prediction_mask": pred_img},
            overwrite=False,
        )

    # Validation failures: shape, coordinate_system, affine, blank key, non-SpatialImage
    bad_shape_geom = SpatialGeometry(
        shape=(4, 10, 10),
        affine=ref_geom.affine,
        axes=ref_geom.axes,
        coordinate_system=ref_geom.coordinate_system,
    )
    bad_shape = SpatialImage(
        array=np.zeros((4, 10, 10), dtype=np.float32),
        geometry=bad_shape_geom,
        intensity_unit="score",
    )
    with pytest.raises(GeometryError, match="shape"):
        export_for_slicer(aligned, tmp_path / "bad_shape", extra_maps={"bad": bad_shape})
    assert not (tmp_path / "bad_shape").exists()

    ras_geom = ref_geom.to_coordinate_system("RAS")
    bad_cs = SpatialImage(array=err_arr, geometry=ras_geom, intensity_unit="score")
    with pytest.raises(GeometryError, match="coordinate_system"):
        export_for_slicer(aligned, tmp_path / "bad_cs", extra_maps={"bad": bad_cs})

    shifted_aff = ref_geom.affine.copy()
    shifted_aff[0, 3] += 2.0
    bad_aff_geom = SpatialGeometry(
        shape=ref_geom.shape,
        affine=shifted_aff,
        axes=ref_geom.axes,
        coordinate_system=ref_geom.coordinate_system,
    )
    bad_aff = SpatialImage(array=err_arr, geometry=bad_aff_geom, intensity_unit="score")
    with pytest.raises(GeometryError, match="affine"):
        export_for_slicer(aligned, tmp_path / "bad_aff", extra_maps={"bad": bad_aff})

    with pytest.raises(ContractViolationError, match="non-empty"):
        export_for_slicer(aligned, tmp_path / "bad_key", extra_maps={"   ": err_img})

    with pytest.raises(ContractViolationError, match="SpatialImage"):
        export_for_slicer(
            aligned,
            tmp_path / "bad_type",
            extra_maps={"bad": err_arr},  # type: ignore[dict-item]
        )

    # Mismatched axes tuple with matching shape/affine/coordinate_system must fail loudly (CA-004)
    bad_axes_geom = SpatialGeometry(
        shape=ref_geom.shape,
        affine=ref_geom.affine,
        axes=("row", "slice", "column"),
        coordinate_system=ref_geom.coordinate_system,
    )
    bad_axes = SpatialImage(array=err_arr, geometry=bad_axes_geom, intensity_unit="score")
    with pytest.raises(GeometryError, match="axes"):
        export_for_slicer(aligned, tmp_path / "bad_axes", extra_maps={"bad": bad_axes})
    assert not (tmp_path / "bad_axes").exists()


def test_export_for_slicer_missing_nibabel_creates_no_empty_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing optional 'nifti' extra fails before creating output_dir (CA-006)."""
    ct_dir = tmp_path / "ct"
    write_synthetic_ct_series(ct_dir, spec=SyntheticCTSpec(shape=(3, 8, 8)))
    aligned = align_rt_case(load_ct_series(ct_dir))

    def _raise_import(name: str) -> Any:
        raise ImportError(f"No module named {name}")

    monkeypatch.setattr(nifti_mod.importlib, "import_module", _raise_import)
    out_dir = tmp_path / "must_not_exist"
    with pytest.raises(UnsupportedInputError, match=r"pynumbra\[nifti\]"):
        export_for_slicer(aligned, out_dir)
    assert not out_dir.exists()
