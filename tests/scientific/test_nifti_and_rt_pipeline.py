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
from pynumbra.core import CaseRef
from pynumbra.errors import GeometryError, InputError, UnsupportedInputError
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
