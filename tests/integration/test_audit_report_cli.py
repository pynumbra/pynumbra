# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pynumbra.artifacts import AUDIT_REPORT_SCHEMA, build_run_manifest, write_run_manifest
from pynumbra.cli.main import main
from pynumbra.core.findings import Finding


def test_report_cli_stdout_and_file_outputs_no_raw_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_dir = tmp_path / "private_sensitive_folder_name"
    secret_dir.mkdir()
    manifest_path = secret_dir / "run_01.json"
    cal_path = secret_dir / "calibration.json"

    manifest = build_run_manifest(
        run_id="cli_run_01",
        workflow="evaluation.classification",
        status="completed",
        seed=7,
        split_digest="c" * 64,
        findings=(Finding(code="cli_info", message="All good.", severity="info"),),
    )
    write_run_manifest(manifest, manifest_path)
    cal_path.write_text(
        json.dumps(
            {
                "n_samples": 40,
                "brier_score": 0.14,
                "expected_calibration_error": 0.04,
                "oe_ratio": 1.02,
                "calibration_intercept": 0.01,
                "calibration_slope": 0.98,
                "converged": True,
                "bin_counts": [20, 20],
                "bin_confidences": [0.2, 0.8],
                "bin_accuracies": [0.2, 0.8],
                "findings": [],
            }
        ),
        encoding="utf-8",
    )

    # Stdout mode when no file output flag is given.
    rc = main(
        [
            "report",
            "--report-id",
            "cli_rep_01",
            "--title",
            "CLI Audit Report",
            "--task-type",
            "classification",
            "--manifest",
            str(manifest_path),
            "--calibration",
            str(cal_path),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    payload = json.loads(stdout)
    assert payload["schema"] == AUDIT_REPORT_SCHEMA
    assert payload["checklist_summary"]["failed"] == 0
    assert str(secret_dir) not in stdout
    assert "private_sensitive_folder_name" not in stdout
    assert "run_01.json" not in stdout
    assert "calibration.json" not in stdout

    # File outputs (--json, --markdown, --csv-dir).
    out_json = tmp_path / "out" / "audit.json"
    out_md = tmp_path / "out" / "audit.md"
    out_csv = tmp_path / "out" / "csv"
    rc_files = main(
        [
            "report",
            "--report-id",
            "cli_rep_01",
            "--title",
            "CLI Audit Report",
            "--task-type",
            "classification",
            "--manifest",
            str(manifest_path),
            "--calibration",
            str(cal_path),
            "--json",
            str(out_json),
            "--markdown",
            str(out_md),
            "--csv-dir",
            str(out_csv),
        ]
    )
    assert rc_files == 0
    assert out_json.read_text(encoding="utf-8") == stdout
    md_text = out_md.read_text(encoding="utf-8")
    assert "Research Use Only" in md_text
    assert "private_sensitive_folder_name" not in md_text
    assert (out_csv / "calibration_bins.csv").exists()
    for csv_file in sorted(out_csv.glob("*.csv")):
        content = csv_file.read_text(encoding="utf-8")
        assert "private_sensitive_folder_name" not in content
        assert "PatientName" not in content

    # Existing output without --overwrite returns exit code 3.
    rc_exists = main(
        [
            "report",
            "--report-id",
            "cli_rep_01",
            "--title",
            "CLI Audit Report",
            "--json",
            str(out_json),
        ]
    )
    assert rc_exists == 3

    # --overwrite succeeds cleanly.
    rc_overwrite = main(
        [
            "report",
            "--report-id",
            "cli_rep_01",
            "--title",
            "CLI Audit Report",
            "--json",
            str(out_json),
            "--overwrite",
        ]
    )
    assert rc_overwrite == 0


def test_report_cli_exit_codes_for_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Missing required argparse option -> exit code 2.
    with pytest.raises(SystemExit) as exc_info:
        main(["report", "--report-id", "x"])
    assert exc_info.value.code == 2

    # Missing input JSON file -> exit code 3.
    rc_missing = main(
        [
            "report",
            "--report-id",
            "err_01",
            "--title",
            "Error Test",
            "--calibration",
            str(tmp_path / "does_not_exist.json"),
        ]
    )
    assert rc_missing == 3

    # Directory passed as JSON input -> exit code 3.
    rc_dir = main(
        [
            "report",
            "--report-id",
            "err_01",
            "--title",
            "Error Test",
            "--calibration",
            str(tmp_path),
        ]
    )
    assert rc_dir == 3

    # Invalid JSON syntax -> exit code 3.
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{bad json", encoding="utf-8")
    rc_bad = main(
        [
            "report",
            "--report-id",
            "err_01",
            "--title",
            "Error Test",
            "--calibration",
            str(bad_json),
        ]
    )
    assert rc_bad == 3

    # Non-object JSON -> exit code 3.
    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    rc_list = main(
        [
            "report",
            "--report-id",
            "err_01",
            "--title",
            "Error Test",
            "--calibration",
            str(list_json),
        ]
    )
    assert rc_list == 3

    # PHI key rejected -> exit code 3 without echoing secret value.
    phi_json = tmp_path / "phi.json"
    phi_json.write_text(json.dumps({"PatientName": "DO_NOT_ECHO_VALUE"}), encoding="utf-8")
    capsys.readouterr()
    rc_phi = main(
        [
            "report",
            "--report-id",
            "err_01",
            "--title",
            "Error Test",
            "--calibration",
            str(phi_json),
        ]
    )
    assert rc_phi == 3
    err_text = capsys.readouterr().err
    assert "PatientName" in err_text
    assert "DO_NOT_ECHO_VALUE" not in err_text


def test_report_cli_ca004_utf8_and_oserror_do_not_leak_paths(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_dir = tmp_path / "very_secret_patient_dir"
    secret_dir.mkdir()
    bad_utf8 = secret_dir / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    capsys.readouterr()
    rc_utf8 = main(
        [
            "report",
            "--report-id",
            "err_utf8",
            "--title",
            "UTF8 Test",
            "--calibration",
            str(bad_utf8),
        ]
    )
    assert rc_utf8 == 3
    err_utf8 = capsys.readouterr().err
    assert "valid UTF-8" in err_utf8
    assert "very_secret_patient_dir" not in err_utf8
    assert "bad_utf8.json" not in err_utf8

    unreadable = secret_dir / "locked.json"
    unreadable.write_text("{}", encoding="utf-8")
    orig_read_text = Path.read_text

    def _raise_perm(self: Path, *args: object, **kwargs: object) -> str:
        if self == unreadable:
            raise PermissionError(13, "Permission denied", str(unreadable))
        return orig_read_text(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", _raise_perm)
    capsys.readouterr()
    rc_perm = main(
        [
            "report",
            "--report-id",
            "err_perm",
            "--title",
            "OSError Test",
            "--calibration",
            str(unreadable),
        ]
    )
    assert rc_perm == 3
    err_perm = capsys.readouterr().err
    assert "Permission denied" in err_perm
    assert "very_secret_patient_dir" not in err_perm
    assert "locked.json" not in err_perm
