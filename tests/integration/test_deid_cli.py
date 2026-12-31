# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import csv
import hashlib
import json
import os
import stat
from pathlib import Path

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence as DicomSequence
from pydicom.tag import Tag
from pydicom.uid import UID, ExplicitVRLittleEndian, generate_uid

from fixtures.rt import (
    build_synthetic_rtdose,
    build_synthetic_rtstruct,
    rect_contour_lps,
    save_rt_dataset,
)
from pynumbra.cli import main
from pynumbra.core import compute_dvh
from pynumbra.imaging.ct import load_ct_series
from pynumbra.imaging.rt import load_rtdose, load_rtstruct


def test_end_to_end_deid_cli_and_report_publish_chain(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw_dcm = tmp_path / "raw_dcm"
    raw_dcm.mkdir()
    raw_csv = tmp_path / "raw_clinical.csv"
    clean_out = tmp_path / "deid_workspace"
    q_dir = tmp_path / "quarantine"
    vault_path = tmp_path / "vault" / "linkage.json"
    bundle_dir = tmp_path / "pub_bundle"

    raw_mrn = "MRN-E2E-991122"
    raw_name = "CANARY^ENDTOEND"
    raw_dob = "19310115"
    raw_zip = "03601"
    raw_study_date = "2024-03-10"
    raw_dicom_date = "20240310"

    from pynumbra.imaging.synthetic import SyntheticCTSpec, build_synthetic_ct_datasets

    spec = SyntheticCTSpec(
        shape=(4, 16, 16), pixel_spacing=(1.0, 1.0), slice_spacing=2.5, uid_seed=77
    )
    ct_list = build_synthetic_ct_datasets(spec)
    ct_study_uid = str(ct_list[0].StudyInstanceUID)
    ct_for_uid = str(ct_list[0].FrameOfReferenceUID)
    ct_sop_uids = [str(ds.SOPInstanceUID) for ds in ct_list]

    for idx, ds in enumerate(ct_list):
        ds.PatientID = raw_mrn
        ds.PatientName = raw_name
        ds.PatientBirthDate = raw_dob
        ds.StudyDate = raw_dicom_date
        ds.add_new(Tag(0x0011, 0x1010), "LO", "PRIVATE_E2E_CANARY")
        ds.add_new(Tag(0x6000, 0x0010), "US", 16)
        save_rt_dataset(ds, raw_dcm / f"slice_{idx}.dcm")

    dose_arr = np.full((4, 16, 16), 40.0, dtype=np.float64)
    dose_ds = build_synthetic_rtdose(
        dose_arr,
        pixel_spacing=(1.0, 1.0),
        slice_spacing=2.5,
        origin=spec.origin,
        frame_of_reference_uid=ct_for_uid,
    )
    dose_ds.StudyInstanceUID = UID(ct_study_uid)
    dose_ds.PatientID = raw_mrn
    dose_ds.PatientName = raw_name
    raw_dose_path = save_rt_dataset(dose_ds, raw_dcm / "dose.dcm")
    orig_dose = load_rtdose(raw_dose_path)

    polys = [
        rect_contour_lps(orig_dose.image.geometry, k, (3.5, 11.5), (3.5, 11.5)) for k in range(1, 3)
    ]
    struct_ds = build_synthetic_rtstruct(
        [(1, "ROI_A", "PTV", polys)],
        frame_of_reference_uid=ct_for_uid,
    )
    for c_idx, c_item in enumerate(struct_ds.ROIContourSequence[0].ContourSequence):
        ci = Dataset()
        ci.ReferencedSOPClassUID = UID("1.2.840.10008.5.1.4.1.1.2")
        ci.ReferencedSOPInstanceUID = UID(ct_sop_uids[c_idx + 1])
        c_item.ContourImageSequence = DicomSequence([ci])
    struct_ds.StudyInstanceUID = UID(ct_study_uid)
    struct_ds.PatientID = raw_mrn
    struct_ds.PatientName = raw_name
    raw_struct_path = save_rt_dataset(struct_ds, raw_dcm / "struct.dcm")
    orig_mask = load_rtstruct(raw_struct_path).rasterize("ROI_A", orig_dose.image.geometry)
    orig_dvh = compute_dvh(orig_dose.image, orig_mask, roi_name="ROI_A", bin_width_gy=0.5)

    # Secondary capture with BurnedInAnnotation='YES' must be quarantined.
    sc_sop = str(generate_uid(entropy_srcs=["e2e-sc"]))
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = UID("1.2.840.10008.5.1.4.1.1.7")
    meta.MediaStorageSOPInstanceUID = UID(sc_sop)
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = UID(generate_uid(entropy_srcs=["e2e-impl"]))
    sc = Dataset()
    sc.file_meta = meta
    sc.SOPClassUID = meta.MediaStorageSOPClassUID
    sc.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    sc.StudyInstanceUID = UID(ct_study_uid)
    sc.SeriesInstanceUID = UID(generate_uid(entropy_srcs=["e2e-sc-ser"]))
    sc.Modality = "SC"
    sc.BurnedInAnnotation = "YES"
    sc.PatientID = raw_mrn
    sc.Rows = 2
    sc.Columns = 2
    sc.BitsAllocated = 8
    sc.BitsStored = 8
    sc.HighBit = 7
    sc.PixelRepresentation = 0
    sc.SamplesPerPixel = 1
    sc.PhotometricInterpretation = "MONOCHROME2"
    sc.PixelData = b"\x00\x00\x00\x00"
    save_rt_dataset(sc, raw_dcm / "screenshot.dcm")

    with raw_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["mrn", "patient_name", "dob", "age", "zip", "study_date", "outcome"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "mrn": raw_mrn,
                "patient_name": raw_name,
                "dob": raw_dob,
                "age": "93",
                "zip": raw_zip,
                "study_date": raw_study_date,
                "outcome": "1",
            }
        )

    rc = main(
        [
            "deid",
            "--dicom-in",
            str(raw_dcm),
            "--csv-in",
            str(raw_csv),
            "--out",
            str(clean_out),
            "--vault-out",
            str(vault_path),
            "--vault-format",
            "json",
            "--quarantine-dir",
            str(q_dir),
            "--patient-col",
            "mrn",
            "--date-cols",
            "study_date",
            "--age-col",
            "age",
            "--zip-col",
            "zip",
            "--drop-cols",
            "patient_name,dob",
            "--date-mode",
            "shift",
            "--retain-modified-dates",
            "--seed",
            "2026",
            "--json",
        ]
    )
    assert rc == 0
    stdout_receipt = json.loads(capsys.readouterr().out)
    receipt_path = clean_out / "deid_receipt.json"
    assert receipt_path.exists()
    receipt_text = receipt_path.read_text(encoding="utf-8")
    assert stdout_receipt == json.loads(receipt_text)
    assert stdout_receipt["patient_identity_removed"] == "NO"
    assert stdout_receipt["n_quarantined"] == 1
    assert stdout_receipt["vault_mode"] == "json"
    assert stdout_receipt["vault_digest"] is not None

    if os.name == "posix":
        assert stat.S_IMODE(vault_path.stat().st_mode) == 0o600

    # Zero canary tokens in receipt or scrubbed CSV.
    scrubbed_csv = clean_out / "tabular" / "table_01.csv"
    csv_text = scrubbed_csv.read_text(encoding="utf-8")
    canaries = (
        raw_mrn,
        raw_name,
        raw_dob,
        raw_zip,
        raw_study_date,
        raw_dicom_date,
        "PRIVATE_E2E_CANARY",
        ct_study_uid,
        ct_for_uid,
        *ct_sop_uids,
    )
    for token in canaries:
        assert token not in receipt_text
        assert token not in csv_text

    with scrubbed_csv.open("r", encoding="utf-8", newline="") as handle:
        out_rows = list(csv.DictReader(handle))
    assert out_rows[0]["mrn"] == "PAT_0001"
    assert out_rows[0]["age"] == "90+"
    assert out_rows[0]["zip"] == "000"
    shifted_csv_date = out_rows[0]["study_date"]

    # Reload scrubbed CT + RTSTRUCT + RTDOSE and confirm matching ID, date, geometry, DVH.
    dcm_out = clean_out / "dicom"
    new_ct = load_ct_series(dcm_out)
    ct_ds0 = pydicom.dcmread(new_ct.sorted_files[0])
    assert ct_ds0.PatientID == "PAT_0001"
    assert ct_ds0.StudyDate == shifted_csv_date.replace("-", "")
    assert Tag(0x0011, 0x1010) not in ct_ds0
    assert Tag(0x6000, 0x0010) not in ct_ds0

    new_dose = load_rtdose(next(dcm_out.glob("RTDOSE_*.dcm")))
    new_struct = load_rtstruct(next(dcm_out.glob("RTSTRUCT_*.dcm")))
    np.testing.assert_allclose(new_dose.image.array, orig_dose.image.array)
    np.testing.assert_allclose(new_dose.image.geometry.affine, orig_dose.image.geometry.affine)
    new_mask = new_struct.rasterize("ROI_A", new_dose.image.geometry)
    new_dvh = compute_dvh(new_dose.image, new_mask, roi_name="ROI_A", bin_width_gy=0.5)
    assert new_dvh.voxel_count == orig_dvh.voxel_count
    assert new_dvh.mean_gy == pytest.approx(orig_dvh.mean_gy)
    assert len(list(q_dir.glob("*.dcm"))) == 1

    # Chain deid_receipt.json into ADR-0030 `pynumbra report --publish-bundle --deid-receipt`.
    expected_sha256 = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    rc_rep = main(
        [
            "report",
            "--report-id",
            "REP_DEID_CHAIN",
            "--title",
            "Deid Chain Verification",
            "--publish-bundle",
            str(bundle_dir),
            "--deid-receipt",
            str(receipt_path),
            "--skip-figures",
        ]
    )
    assert rc_rep == 0
    manifest = json.loads((bundle_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["input_digests"]["deid_receipt_sha256"] == expected_sha256
    assert manifest["outputs"]["deid_receipt_sha256"] == expected_sha256


def test_deid_cli_error_guards_and_one_way_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_csv = tmp_path / "in.csv"
    raw_csv.write_text("mrn,age\nMRN-1,45\n", encoding="utf-8")
    out_dir = tmp_path / "out_one_way"

    # Missing both --dicom-in and --csv-in.
    assert main(["deid", "--out", str(out_dir), "--no-vault"]) == 3
    # Missing explicit --vault-out or --no-vault.
    assert main(["deid", "--csv-in", str(raw_csv), "--out", str(out_dir)]) == 3
    # Vault inside --out rejected.
    assert (
        main(
            [
                "deid",
                "--csv-in",
                str(raw_csv),
                "--out",
                str(out_dir),
                "--vault-out",
                str(out_dir / "vault.json"),
            ]
        )
        == 3
    )
    # Encrypted vault without passphrase env fails cleanly.
    monkeypatch.delenv("PYNUMBRA_VAULT_PASSPHRASE", raising=False)
    assert (
        main(
            [
                "deid",
                "--csv-in",
                str(raw_csv),
                "--out",
                str(out_dir),
                "--vault-out",
                str(tmp_path / "v.enc"),
            ]
        )
        == 3
    )
    assert not out_dir.exists()

    # One-way mode succeeds cleanly and prints text summary.
    rc = main(
        [
            "deid",
            "--csv-in",
            str(raw_csv),
            "--out",
            str(out_dir),
            "--no-vault",
            "--patient-col",
            "mrn",
            "--age-col",
            "age",
        ]
    )
    assert rc == 0
    assert "vault_mode=none" in capsys.readouterr().out
    assert (out_dir / "deid_receipt.json").exists()


def test_deid_cli_ca001_ca009_ca010_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pynumbra.imaging.synthetic import SyntheticCTSpec, build_synthetic_ct_datasets

    # CA-001: --out as ancestor of --dicom-in or --csv-in with --overwrite must fail cleanly
    # and never delete input data.
    parent = tmp_path / "parent_ws"
    raw_sub = parent / "raw_dcm"
    raw_sub.mkdir(parents=True)
    ct_ds = build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 8, 8), uid_seed=401))[0]
    slice_path = save_rt_dataset(ct_ds, raw_sub / "slice0.dcm")
    csv_nested = parent / "raw.csv"
    csv_nested.write_text("mrn,age\nM1,40\n", encoding="utf-8")

    assert (
        main(
            [
                "deid",
                "--dicom-in",
                str(raw_sub),
                "--out",
                str(parent),
                "--no-vault",
                "--overwrite",
            ]
        )
        == 3
    )
    assert slice_path.exists()
    assert (
        main(
            [
                "deid",
                "--csv-in",
                str(csv_nested),
                "--out",
                str(parent),
                "--no-vault",
                "--overwrite",
            ]
        )
        == 3
    )
    assert csv_nested.exists()

    # CA-009: --overwrite with existing --vault-out preserves old vault & out on receipt failure.
    in_csv = tmp_path / "ok.csv"
    in_csv.write_text("mrn,age\nM1,40\n", encoding="utf-8")
    out_ws = tmp_path / "out_ws"
    vault_file = tmp_path / "broker_vault.json"
    assert (
        main(
            [
                "deid",
                "--csv-in",
                str(in_csv),
                "--out",
                str(out_ws),
                "--vault-out",
                str(vault_file),
                "--vault-format",
                "json",
                "--patient-col",
                "mrn",
                "--age-col",
                "age",
                "--seed",
                "1",
            ]
        )
        == 0
    )
    original_vault_bytes = vault_file.read_bytes()

    def _fail_receipt(*args: object, **kwargs: object) -> None:
        from pynumbra.errors import ContractViolationError

        raise ContractViolationError("simulated receipt failure")

    import importlib

    cli_main_mod = importlib.import_module("pynumbra.cli.main")
    monkeypatch.setattr(cli_main_mod, "write_deid_receipt", _fail_receipt)
    assert (
        main(
            [
                "deid",
                "--csv-in",
                str(in_csv),
                "--out",
                str(out_ws),
                "--vault-out",
                str(vault_file),
                "--vault-format",
                "json",
                "--patient-col",
                "mrn",
                "--age-col",
                "age",
                "--seed",
                "99",
                "--overwrite",
            ]
        )
        == 3
    )
    assert vault_file.read_bytes() == original_vault_bytes
    monkeypatch.undo()

    # CA-010: --no-recursive skips nested DICOM subdirectories.
    rec_root = tmp_path / "rec_root"
    nested_dir = rec_root / "nested"
    nested_dir.mkdir(parents=True)
    save_rt_dataset(
        build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 8, 8), uid_seed=501))[0],
        rec_root / "top.dcm",
    )
    save_rt_dataset(
        build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 8, 8), uid_seed=502))[0],
        nested_dir / "deep.dcm",
    )
    rec_out = tmp_path / "rec_out"
    assert (
        main(
            [
                "deid",
                "--dicom-in",
                str(rec_root),
                "--out",
                str(rec_out),
                "--no-vault",
                "--no-recursive",
            ]
        )
        == 0
    )
    assert len(list((rec_out / "dicom").glob("*.dcm"))) == 1


def test_deid_cli_ca014_quarantine_dir_clean_after_cross_step_failure(
    tmp_path: Path,
) -> None:
    raw_dcm = tmp_path / "raw_dcm"
    raw_dcm.mkdir()
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = UID("1.2.840.10008.5.1.4.1.1.7")
    meta.MediaStorageSOPInstanceUID = UID(generate_uid(entropy_srcs=["ca014-sc"]))
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = UID(generate_uid(entropy_srcs=["ca014-impl"]))
    sc = Dataset()
    sc.file_meta = meta
    sc.SOPClassUID = meta.MediaStorageSOPClassUID
    sc.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    sc.StudyInstanceUID = UID(generate_uid(entropy_srcs=["ca014-study"]))
    sc.SeriesInstanceUID = UID(generate_uid(entropy_srcs=["ca014-series"]))
    sc.Modality = "SC"
    sc.BurnedInAnnotation = "YES"
    sc.PatientID = "MRN-CA014"
    sc.Rows = 2
    sc.Columns = 2
    sc.BitsAllocated = 8
    sc.BitsStored = 8
    sc.HighBit = 7
    sc.PixelRepresentation = 0
    sc.SamplesPerPixel = 1
    sc.PhotometricInterpretation = "MONOCHROME2"
    sc.PixelData = b"\x00\x00\x00\x00"
    save_rt_dataset(sc, raw_dcm / "screenshot.dcm")

    # Tabular step fails (DOB retained under shift) after DICOM quarantine copied a file.
    raw_csv = tmp_path / "bad.csv"
    raw_csv.write_text("mrn,dob\nMRN-CA014,1930-01-01\n", encoding="utf-8")

    q_dir = tmp_path / "quarantine"
    out_dir = tmp_path / "out"
    argv_base = [
        "deid",
        "--dicom-in",
        str(raw_dcm),
        "--csv-in",
        str(raw_csv),
        "--out",
        str(out_dir),
        "--no-vault",
        "--quarantine-dir",
        str(q_dir),
        "--patient-col",
        "mrn",
        "--date-cols",
        "dob",
        "--date-mode",
        "shift",
    ]
    assert main(argv_base) == 3
    assert not out_dir.exists()
    assert not q_dir.exists() or list(q_dir.iterdir()) == []

    # Pre-existing quarantine content is preserved; only newly copied files are removed.
    q_dir.mkdir(exist_ok=True)
    keep = q_dir / "preexisting.dcm"
    keep.write_bytes(b"keep")
    assert main(argv_base) == 3
    assert sorted(p.name for p in q_dir.iterdir()) == ["preexisting.dcm"]
    assert keep.read_bytes() == b"keep"
