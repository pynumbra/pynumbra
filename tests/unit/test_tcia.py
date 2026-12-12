# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from pynumbra.artifacts import sha256_file
from pynumbra.cli import main
from pynumbra.errors import InputError, UnsupportedInputError
from pynumbra.imaging import (
    SyntheticCTSpec,
    discover_dicom_series,
    download_tcia_manifest,
    is_tcia_manifest,
    write_synthetic_ct_series,
)
from pynumbra.imaging import tcia as tcia_mod


class _FakeDownloadError(RuntimeError):
    pass


def _make_fake_tdr(
    *,
    write_phantom: bool = False,
    fail: bool = False,
) -> tuple[SimpleNamespace, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []

    def fake_download(
        manifest: Path,
        output_directory: Path,
        *,
        accept_data_policy: bool = False,
        credential_file: Path | None = None,
        processes: int = 8,
        max_retries: int = 3,
        skip_existing: bool = False,
        directory_mode: str = "descriptive",
        progress: str = "auto",
    ) -> dict[str, Any]:
        calls.append(
            {
                "manifest": manifest,
                "output_directory": output_directory,
                "accept_data_policy": accept_data_policy,
                "credential_file": credential_file,
                "processes": processes,
                "max_retries": max_retries,
                "skip_existing": skip_existing,
                "directory_mode": directory_mode,
                "progress": progress,
            }
        )
        if fail:
            raise _FakeDownloadError("simulated transfer error")
        if write_phantom:
            nested = Path(output_directory) / "Collection" / "Subj-01" / "CT-Series"
            if not nested.exists():
                write_synthetic_ct_series(nested, spec=SyntheticCTSpec(shape=(4, 16, 16)))
        return {"schema_version": 2, "status": "success", "total": 1, "downloaded": 1, "failed": 0}

    fake = SimpleNamespace(
        DownloadError=_FakeDownloadError,
        build_info=lambda: {"version": "0.1.0-fake", "git_commit": "abc", "sha256": "0" * 64},
        download=fake_download,
    )
    return fake, calls


def test_is_tcia_manifest_and_discover_guidance(tmp_path: Path) -> None:
    manifest = tmp_path / "cohort.tcia"
    manifest.write_text("downloadServerUrl=https://example.invalid\n", encoding="utf-8")
    csv_manifest = tmp_path / "GC_manifest.csv"
    csv_manifest.write_text("SeriesInstanceUID\n1.2.3\n", encoding="utf-8")
    assert is_tcia_manifest(manifest) is True
    assert is_tcia_manifest(csv_manifest) is True
    assert is_tcia_manifest(tmp_path / "cohort.s5cmd") is True
    assert is_tcia_manifest(tmp_path / "cohort.jsonld") is True
    assert is_tcia_manifest(tmp_path / "series.dcm") is False

    with pytest.raises(UnsupportedInputError, match="TCIA manifest file"):
        discover_dicom_series(manifest)
    with pytest.raises(UnsupportedInputError, match="TCIA manifest file"):
        discover_dicom_series(csv_manifest)


def test_download_tcia_validation_and_missing_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "sample.tcia"
    manifest.write_text("ListOfSeriesToDownload=\n1.2.3\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    with pytest.raises(InputError, match="does not exist"):
        download_tcia_manifest(tmp_path / "missing.tcia", out_dir, accept_data_policy=True)

    with pytest.raises(InputError, match="not a file"):
        download_tcia_manifest(tmp_path, out_dir, accept_data_policy=True)

    with pytest.raises(InputError, match="TCIA Data Usage Policy"):
        download_tcia_manifest(manifest, out_dir, accept_data_policy=False)

    with pytest.raises(InputError, match="processes"):
        download_tcia_manifest(manifest, out_dir, accept_data_policy=True, processes=0)

    with pytest.raises(InputError, match="max_retries"):
        download_tcia_manifest(manifest, out_dir, accept_data_policy=True, max_retries=-1)

    with pytest.raises(InputError, match="directory_mode"):
        download_tcia_manifest(
            manifest,
            out_dir,
            accept_data_policy=True,
            directory_mode=cast(Any, "flat"),
        )

    with pytest.raises(InputError, match="progress"):
        download_tcia_manifest(
            manifest,
            out_dir,
            accept_data_policy=True,
            progress=cast(Any, "verbose"),
        )

    with pytest.raises(InputError, match="credential file"):
        download_tcia_manifest(
            manifest,
            out_dir,
            accept_data_policy=True,
            credential_file=tmp_path / "missing_creds.json",
        )

    def _raise_import_error(name: str) -> Any:
        raise ImportError(f"No module named {name}")

    monkeypatch.setattr(tcia_mod.importlib, "import_module", _raise_import_error)
    with pytest.raises(UnsupportedInputError, match=r"pynumbra\[tcia\]"):
        download_tcia_manifest(manifest, out_dir, accept_data_policy=True)


def test_download_tcia_manifest_success_privacy_and_error_wrapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "cohort.tcia"
    manifest.write_text("ListOfSeriesToDownload=\n1.2.840.10008.1\n", encoding="utf-8")
    cred = tmp_path / "SECRET_CRED_FILE.json"
    cred.write_text('{"token": "secret"}', encoding="utf-8")
    out_dir = tmp_path / "SENTINEL_OUT_DIR"

    fake_tdr, calls = _make_fake_tdr()
    monkeypatch.setattr(tcia_mod, "_import_tcia_data_retriever", lambda: fake_tdr)

    result = download_tcia_manifest(
        manifest,
        out_dir,
        accept_data_policy=True,
        credential_file=cred,
        processes=4,
        max_retries=2,
        skip_existing=True,
        directory_mode="classic",
        progress="plain",
    )
    assert result.status == "success"
    assert result.total == 1
    assert result.downloaded == 1
    assert result.failed == 0
    assert result.tdr_version == "0.1.0-fake"
    assert result.manifest_sha256 == sha256_file(manifest)
    assert len(calls) == 1
    assert calls[0]["credential_file"] == cred.resolve()
    assert calls[0]["processes"] == 4
    assert calls[0]["directory_mode"] == "classic"

    # Sanitized dict must not leak local paths or credential filenames
    serialized = json.dumps(result.to_dict())
    assert "SENTINEL_OUT_DIR" not in serialized
    assert "SECRET_CRED_FILE" not in serialized

    failing_tdr, _ = _make_fake_tdr(fail=True)
    monkeypatch.setattr(tcia_mod, "_import_tcia_data_retriever", lambda: failing_tdr)
    with pytest.raises(InputError, match="simulated transfer error"):
        download_tcia_manifest(manifest, out_dir, accept_data_policy=True)


def test_cli_tcia_download_and_direct_discover_inspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "hnc_cohort.tcia"
    manifest.write_text("ListOfSeriesToDownload=\n1.2.3.4\n", encoding="utf-8")
    default_dl_dir = tmp_path / "hnc_cohort_dicom"

    fake_tdr, _ = _make_fake_tdr(write_phantom=True)
    monkeypatch.setattr(tcia_mod, "_import_tcia_data_retriever", lambda: fake_tdr)

    # Explicit --no-accept-data-policy blocks download -> exit code 3
    assert main(["discover", str(manifest), "--no-accept-data-policy"]) == 3
    assert "--no-accept-data-policy" in capsys.readouterr().err

    assert main(["tcia", "download", str(manifest), "--no-accept-data-policy"]) == 3
    assert "TCIA Data Usage Policy" in capsys.readouterr().err

    # `pynumbra tcia download --json` uses default sibling output dir and policy=True
    assert main(["tcia", "download", str(manifest), "--json"]) == 0
    dl_json = json.loads(capsys.readouterr().out)
    assert dl_json["status"] == "success"
    assert dl_json["downloaded"] == 1
    assert default_dl_dir.is_dir()

    # Direct `pynumbra discover <file.tcia>` with no extra flags uses default sibling dir
    assert main(["discover", str(manifest), "--json"]) == 0
    disc_json = json.loads(capsys.readouterr().out)
    assert len(disc_json["series"]) == 1
    assert disc_json["series"][0]["modality"] == "CT"

    # Direct `pynumbra discover <manifest.csv>` also triggers TCIA download + recursive scan
    csv_manifest = tmp_path / "gc_cohort.csv"
    csv_manifest.write_text("SeriesInstanceUID\n1.2.3.4\n", encoding="utf-8")
    assert main(["discover", str(csv_manifest), "--json"]) == 0
    csv_disc_json = json.loads(capsys.readouterr().out)
    assert len(csv_disc_json["series"]) == 1
    assert (tmp_path / "gc_cohort_dicom").is_dir()

    # Direct `pynumbra ct inspect <file.tcia>` with no --download-dir / --accept-data-policy flags
    manifest_out = tmp_path / "tcia_case.manifest.json"
    assert (
        main(
            [
                "ct",
                "inspect",
                str(manifest),
                "--case-id",
                "TCIA-001",
                "--manifest",
                str(manifest_out),
                "--json",
            ]
        )
        == 0
    )
    insp_json = json.loads(capsys.readouterr().out)
    assert insp_json["geometry"]["shape"] == [4, 16, 16]
    assert manifest_out.is_file()
