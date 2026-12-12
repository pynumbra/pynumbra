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
