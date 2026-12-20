# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydicom.dataset import Dataset
from pydicom.uid import generate_uid

from fixtures.dicom import write_mutated_ct_series
from pynumbra import __version__
from pynumbra.cli import main
from pynumbra.imaging import (
    SyntheticCTSpec,
    build_case_manifest,
    load_ct_series,
    write_synthetic_ct_series,
)


def test_cli_end_to_end_and_exit_codes(tmp_path, capsys) -> None:
    phantom_dir = tmp_path / "phantom"
    manifest_path = tmp_path / "case.manifest.json"

    assert main(["ct", "phantom", str(phantom_dir)]) == 0
    capsys.readouterr()

    assert main(["discover", str(phantom_dir)]) == 0
    disc_plain = capsys.readouterr().out
    assert "CT Image Storage" in disc_plain

    empty_dir = tmp_path / "empty_cli"
    empty_dir.mkdir()
    (empty_dir / "readme.txt").write_text("hi", encoding="utf-8")
    assert main(["discover", str(empty_dir)]) == 0
    empty_out = capsys.readouterr().out
    assert "No DICOM series discovered." in empty_out
    assert "not_dicom_part10=1" in empty_out

    assert main(["discover", str(phantom_dir), "--json"]) == 0
    disc_out = json.loads(capsys.readouterr().out)
    assert len(disc_out["series"]) == 1
    assert disc_out["series"][0]["modality"] == "CT"

    assert main(["ct", "inspect", str(phantom_dir)]) == 0
    insp_plain = capsys.readouterr().out
    assert "PyNumbra CT Series Summary" in insp_plain

    # Inspect with reversed series to exercise CLI plain-text findings output
    rev_dir = tmp_path / "rev_cli"
    write_synthetic_ct_series(
        rev_dir,
        spec=SyntheticCTSpec(shape=(4, 8, 8), slice_spacing=-2.5),
        filename_order="physical",
    )
    assert main(["ct", "inspect", str(rev_dir)]) == 0
    assert "instance_number_order_differs" in capsys.readouterr().out

    assert (
        main(
            [
                "ct",
                "inspect",
                str(phantom_dir),
                "--case-id",
                "CASE-CLI-01",
                "--timepoint",
                "tp1",
                "--manifest",
                str(manifest_path),
                "--json",
            ]
        )
        == 0
    )
    summary_out = json.loads(capsys.readouterr().out)
    assert summary_out["geometry"]["shape"] == [24, 48, 40]
    assert manifest_path.is_file()

    # Overwrite refusal returns exit code 3 (PyNumbraError)
    rc_overwrite = main(
        [
            "ct",
            "inspect",
            str(phantom_dir),
            "--manifest",
            str(manifest_path),
        ]
    )
    assert rc_overwrite == 3
    assert "error:" in capsys.readouterr().err

    # --timepoint without --case-id returns exit code 2
    assert main(["ct", "inspect", str(phantom_dir), "--timepoint", "tp1"]) == 2
    capsys.readouterr()

    # Invalid argparse command raises SystemExit(2)
    with pytest.raises(SystemExit) as exc_info:
        main(["--definitely-invalid-flag"])
    assert exc_info.value.code == 2


def test_cli_subprocess_entrypoint(tmp_path) -> None:
    res = subprocess.run(
        [sys.executable, "-m", "pynumbra", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert __version__ in res.stdout

    oblique_dir = tmp_path / "oblique"
    res2 = subprocess.run(
        [sys.executable, "-m", "pynumbra", "ct", "phantom", str(oblique_dir), "--oblique"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0
    res3 = subprocess.run(
        [sys.executable, "-m", "pynumbra", "ct", "inspect", str(oblique_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res3.returncode == 0
    assert "PyNumbra CT Series Summary" in res3.stdout


def test_privacy_sentinel_fields_never_leak(tmp_path, capsys) -> None:
    sentinels = [
        "SENTINEL_PATIENT_NAME",
        "SENTINEL_MRN_998877",
        "19800102",
        "SENTINEL_HOSPITAL_NAME",
        "SENTINEL_REFERRING_MD",
        "ACC_SENTINEL_99",
        "SENTINEL_STUDY_DESC",
        "SENTINEL_SERIES_DESC",
        "SENTINEL_OPERATOR_NAME",
    ]
    sentinel_dir = tmp_path / "SENTINEL_DIR_XYZ"
    study_uid = generate_uid(entropy_srcs=["sentinel-study"])
    series_uid = generate_uid(entropy_srcs=["sentinel-series"])
    for_uid = generate_uid(entropy_srcs=["sentinel-for"])
    sop_uids = [generate_uid(entropy_srcs=["sentinel-sop", str(k)]) for k in range(4)]

    def mut(datasets: list[Dataset]) -> None:
        for k, ds in enumerate(datasets):
            ds.PatientName = sentinels[0]
            ds.PatientID = sentinels[1]
            ds.PatientBirthDate = sentinels[2]
            ds.InstitutionName = sentinels[3]
            ds.ReferringPhysicianName = sentinels[4]
            ds.AccessionNumber = sentinels[5]
            ds.StudyDescription = sentinels[6]
            ds.SeriesDescription = sentinels[7]
            ds.OperatorsName = sentinels[8]
            ds.StudyInstanceUID = study_uid
            ds.SeriesInstanceUID = series_uid
            ds.FrameOfReferenceUID = for_uid
            ds.SOPInstanceUID = sop_uids[k]
            ds.file_meta.MediaStorageSOPInstanceUID = sop_uids[k]

    write_mutated_ct_series(sentinel_dir, spec=SyntheticCTSpec(shape=(4, 6, 5)), mutator=mut)
    # Rename files to sentinel filenames
    for idx, p in enumerate(sorted(sentinel_dir.glob("*.dcm"))):
        p.rename(sentinel_dir / f"SENTINEL_FILE_{idx}.dcm")

    manifest_path = tmp_path / "privacy.manifest.json"
    assert main(["discover", str(sentinel_dir)]) == 0
    disc_text = capsys.readouterr().out
    assert main(["discover", str(sentinel_dir), "--json"]) == 0
    disc_json = capsys.readouterr().out
    assert main(["ct", "inspect", str(sentinel_dir), "--manifest", str(manifest_path)]) == 0
    insp_text = capsys.readouterr().out
    assert main(["ct", "inspect", str(sentinel_dir), "--json"]) == 0
    insp_json = capsys.readouterr().out
    manifest_text = manifest_path.read_text(encoding="utf-8")

    forbidden = [
        *sentinels,
        "SENTINEL_DIR_XYZ",
        "SENTINEL_FILE_",
        str(sentinel_dir),
        study_uid,
        series_uid,
        for_uid,
        *sop_uids,
    ]
    for payload in (disc_text, disc_json, insp_text, insp_json, manifest_text):
        for token in forbidden:
            assert token not in payload, f"Privacy leak detected for token {token!r}"


def test_reproducibility_of_phantom_bytes_and_manifests(tmp_path) -> None:
    d1 = tmp_path / "p1"
    d2 = tmp_path / "p2"
    files1 = write_synthetic_ct_series(d1)
    files2 = write_synthetic_ct_series(d2)
    assert [f.name for f in files1] == [f.name for f in files2]
    for f1, f2 in zip(files1, files2, strict=True):
        assert f1.read_bytes() == f2.read_bytes()

    m1 = build_case_manifest(load_ct_series(d1)).to_json()
    m2 = build_case_manifest(load_ct_series(d2)).to_json()
    assert m1 == m2


def test_example_script_runs_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    example = repo_root / "examples" / "inspect_synthetic_ct.py"
    if not example.is_file():
        pytest.skip("examples/inspect_synthetic_ct.py not present (e.g., wheel test outside repo).")
    res = subprocess.run(
        [sys.executable, str(example)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "LPS" in res.stdout
    assert "RAS" in res.stdout


def test_rt_export_slicer_cli_roundtrip_privacy_and_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`pynumbra rt export-slicer` exports aligned CT+RT+SEG cleanly with strict sanitization."""
    pytest.importorskip("nibabel")
    import numpy as np
    import pydicom
    from pydicom.dataset import FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import UID, ImplicitVRLittleEndian

    from fixtures.rt import (
        build_synthetic_rtdose,
        build_synthetic_rtstruct,
        rect_contour_lps,
        save_rt_dataset,
    )
    from pynumbra.imaging import load_nifti
    from pynumbra.imaging import nifti as nifti_mod

    ds_dir = tmp_path / "SENTINEL_SLICER_SRC"
    write_synthetic_ct_series(ds_dir, spec=SyntheticCTSpec(shape=(4, 16, 16)))

    ct_files = sorted(ds_dir.glob("*.dcm"))
    ct0 = pydicom.dcmread(ct_files[0])
    study_uid = str(ct0.StudyInstanceUID)
    for_uid = str(ct0.FrameOfReferenceUID)
    pixel_spacing = [float(x) for x in ct0.PixelSpacing]
    origin_xy = (float(ct0.ImagePositionPatient[0]), float(ct0.ImagePositionPatient[1]))
    slice_z = sorted(float(pydicom.dcmread(p).ImagePositionPatient[2]) for p in ct_files)

    sentinels = ("DOE^SLICER_SECRET", "MRN_SLICER_9999", "20240506", "SECRET_HOSP_RT")
    ct_series_uids: set[str] = set()
    for p in ct_files:
        ds = pydicom.dcmread(p)
        ds.PatientName = sentinels[0]
        ds.PatientID = sentinels[1]
        ds.StudyDate = sentinels[2]
        ds.InstitutionName = sentinels[3]
        ct_series_uids.add(str(ds.SeriesInstanceUID))
        ds.save_as(p, enforce_file_format=True)

    ct = load_ct_series(ds_dir)
    polys = [rect_contour_lps(ct.image.geometry, k, (2.5, 8.5), (2.5, 8.5)) for k in range(1, 3)]
    rt_ds = build_synthetic_rtstruct([(1, "PTV_1", "PTV", polys)], frame_of_reference_uid=for_uid)
    rt_ds.StudyInstanceUID = study_uid
    rt_ds.PatientName = sentinels[0]
    rt_ds.PatientID = sentinels[1]
    rt_series_uid = str(rt_ds.SeriesInstanceUID)
    save_rt_dataset(rt_ds, ds_dir / "rtstruct.dcm")

    dose_arr = np.full((4, 16, 16), 50.0, dtype=np.float64)
    dose_ds = build_synthetic_rtdose(
        dose_arr,
        pixel_spacing=(pixel_spacing[0], pixel_spacing[1]),
        slice_spacing=slice_z[1] - slice_z[0],
        origin=(origin_xy[0], origin_xy[1], slice_z[0]),
        frame_of_reference_uid=for_uid,
    )
    dose_ds.StudyInstanceUID = study_uid
    dose_ds.PatientName = sentinels[0]
    dose_ds.PatientID = sentinels[1]
    dose_series_uid = str(dose_ds.SeriesInstanceUID)
    save_rt_dataset(dose_ds, ds_dir / "rtdose.dcm")

    # Binary DICOM SEG matching CT FrameOfReferenceUID
    seg_ds = Dataset()
    seg_ds.file_meta = FileMetaDataset()
    seg_ds.file_meta.MediaStorageSOPClassUID = UID("1.2.840.10008.5.1.4.1.1.66.4")
    seg_ds.file_meta.MediaStorageSOPInstanceUID = generate_uid(None)
    seg_ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
    seg_ds.SOPClassUID = seg_ds.file_meta.MediaStorageSOPClassUID
    seg_ds.SOPInstanceUID = seg_ds.file_meta.MediaStorageSOPInstanceUID
    seg_ds.Modality = "SEG"
    seg_ds.SegmentationType = "BINARY"
    seg_ds.StudyInstanceUID = study_uid
    seg_ds.SeriesInstanceUID = generate_uid(None)
    seg_series_uid = str(seg_ds.SeriesInstanceUID)
    seg_ds.FrameOfReferenceUID = for_uid
    seg_ds.PatientName = sentinels[0]
    seg_ds.PatientID = sentinels[1]
    seg_ds.Rows = 16
    seg_ds.Columns = 16
    seg_ds.NumberOfFrames = "1"
    seg_ds.BitsAllocated = 1
    seg_ds.BitsStored = 1
    seg_ds.HighBit = 0
    seg_ds.PixelRepresentation = 0
    seg_ds.SamplesPerPixel = 1
    seg_ds.PhotometricInterpretation = "MONOCHROME2"
    seg_item = Dataset()
    seg_item.SegmentNumber = 1
    seg_item.SegmentLabel = "GTV-SEG"
    seg_ds.SegmentSequence = Sequence([seg_item])
    sfg = Dataset()
    pm = Dataset()
    pm.PixelSpacing = pixel_spacing
    pm.SliceThickness = slice_z[1] - slice_z[0]
    sfg.PixelMeasuresSequence = Sequence([pm])
    po = Dataset()
    po.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    sfg.PlaneOrientationSequence = Sequence([po])
    seg_ds.SharedFunctionalGroupsSequence = Sequence([sfg])
    pfg = Dataset()
    pp = Dataset()
    pp.ImagePositionPatient = [origin_xy[0], origin_xy[1], slice_z[1]]
    pfg.PlanePositionSequence = Sequence([pp])
    seg_id = Dataset()
    seg_id.ReferencedSegmentNumber = 1
    pfg.SegmentIdentificationSequence = Sequence([seg_id])
    seg_ds.PerFrameFunctionalGroupsSequence = Sequence([pfg])
    frame_mask = np.zeros((16, 16), dtype=np.uint8)
    frame_mask[3:7, 3:7] = 1
    seg_ds.PixelData = np.packbits(frame_mask.ravel(), bitorder="little").tobytes()
    seg_ds.save_as(ds_dir / "seg.dcm", enforce_file_format=True)

    out_dir = tmp_path / "SENTINEL_SLICER_OUT"
    rc = main(
        [
            "rt",
            "export-slicer",
            str(ds_dir),
            "--out",
            str(out_dir),
            "--case-id",
            "CLI-RT-01",
            "--json",
        ]
    )
    assert rc == 0
    raw_json = capsys.readouterr().out
    payload = json.loads(raw_json)
    assert payload["case_id"] == "CLI-RT-01"
    assert payload["modality"] == "CT"
    assert payload["shape"] == [4, 16, 16]
    assert payload["n_masks"] == 2
    assert payload["n_dvhs"] == 2
    assert payload["has_dose"] is True
    assert payload["has_seg"] is True
    assert all("/" not in name and "\\" not in name for name in payload["files"].values())
    assert "ct" in payload["files"]
    assert "dose" in payload["files"]
    assert "manifest" in payload["files"]

    manifest_text = (out_dir / "case.manifest.json").read_text(encoding="utf-8")
    forbidden = [
        *sentinels,
        "SENTINEL_SLICER_SRC",
        "SENTINEL_SLICER_OUT",
        str(tmp_path),
        study_uid,
        for_uid,
        rt_series_uid,
        dose_series_uid,
        seg_series_uid,
        *ct_series_uids,
    ]
    for blob in (raw_json, manifest_text):
        for token in forbidden:
            assert token not in blob, f"Privacy leak detected for token {token!r}"

    reloaded_ct = load_nifti(out_dir / payload["files"]["ct"], intensity_unit="HU")
    assert reloaded_ct.geometry.shape == (4, 16, 16)

    # Without --overwrite -> exit code 3
    assert (
        main(
            [
                "rt",
                "export-slicer",
                str(ds_dir),
                "--out",
                str(out_dir),
                "--case-id",
                "CLI-RT-01",
            ]
        )
        == 3
    )
    capsys.readouterr()

    # With --overwrite -> exit code 0 and deterministic manifest bytes
    assert (
        main(
            [
                "rt",
                "export-slicer",
                str(ds_dir),
                "--out",
                str(out_dir),
                "--case-id",
                "CLI-RT-01",
                "--overwrite",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (out_dir / "case.manifest.json").read_text(encoding="utf-8") == manifest_text

    # Mismatched FrameOfReferenceUID on RTDOSE -> omitted with warning in manifest & JSON
    mismatch_dir = tmp_path / "mismatch_study"
    write_synthetic_ct_series(mismatch_dir, spec=SyntheticCTSpec(shape=(4, 16, 16)))
    bad_dose = build_synthetic_rtdose(dose_arr, frame_of_reference_uid="1.2.3.999999")
    save_rt_dataset(bad_dose, mismatch_dir / "bad_dose.dcm")
    mismatch_out = tmp_path / "mismatch_out"
    assert (
        main(
            [
                "rt",
                "export-slicer",
                str(mismatch_dir),
                "--out",
                str(mismatch_out),
                "--json",
            ]
        )
        == 0
    )
    mm_payload = json.loads(capsys.readouterr().out)
    assert mm_payload["has_dose"] is False
    assert "dose" not in mm_payload["files"]
    assert "rtdose_frame_of_reference_mismatch" in mm_payload["finding_codes"]

    # Error paths -> exit code 3
    assert (
        main(["rt", "export-slicer", str(tmp_path / "missing"), "--out", str(tmp_path / "x")]) == 3
    )
    assert (
        main(
            [
                "rt",
                "export-slicer",
                str(ds_dir),
                "--out",
                str(tmp_path / "bad_seg"),
                "--seg-series",
                "deadbeef",
            ]
        )
        == 3
    )

    def _raise_import(name: str) -> object:
        raise ImportError(f"No module named {name}")

    monkeypatch.setattr(nifti_mod.importlib, "import_module", _raise_import)
    assert main(["rt", "export-slicer", str(ds_dir), "--out", str(tmp_path / "no_nib")]) == 3
    capsys.readouterr()
