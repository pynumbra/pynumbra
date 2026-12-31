# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import base64
import csv
import datetime as dt
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence as DicomSequence
from pydicom.tag import Tag
from pydicom.uid import UID, ExplicitVRLittleEndian, generate_uid

import pynumbra
import pynumbra.artifacts as artifacts_pkg
import pynumbra.imaging as imaging_pkg
from fixtures.rt import (
    build_synthetic_rtdose,
    build_synthetic_rtplan,
    build_synthetic_rtstruct,
    rect_contour_lps,
    save_rt_dataset,
)
from pynumbra.artifacts.deid import (
    HIPAA_LOW_POPULATION_ZIP3_PREFIXES,
    DeidAuditReceipt,
    DeidPolicy,
    PseudonymRegistry,
    QuarantinedItem,
    TabularDeidConfig,
    build_deid_receipt,
    deidentify_tabular_csv,
    validate_vault_path,
    write_deid_receipt,
)
from pynumbra.core import compute_dvh
from pynumbra.errors import ContractViolationError, InputError, UnsupportedInputError
from pynumbra.imaging.ct import load_ct_series
from pynumbra.imaging.deid import deidentify_dicom_directory
from pynumbra.imaging.rt import load_rtdose, load_rtplan, load_rtstruct
from pynumbra.imaging.seg import load_dicom_seg
from pynumbra.imaging.synthetic import SyntheticCTSpec, build_synthetic_ct_datasets


def _make_sc_dataset(
    *,
    modality: str = "SC",
    sop_class_uid: str = "1.2.840.10008.5.1.4.1.1.7",
    burned_in: str | None = "YES",
    patient_id: str = "MRN-998877",
) -> Dataset:
    sop_uid = str(generate_uid(entropy_srcs=["deid-test", modality, burned_in or "none"]))
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = UID(sop_class_uid)
    meta.MediaStorageSOPInstanceUID = UID(sop_uid)
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = UID(generate_uid(entropy_srcs=["deid-test", "impl"]))

    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = UID(sop_class_uid)
    ds.SOPInstanceUID = UID(sop_uid)
    ds.StudyInstanceUID = UID(generate_uid(entropy_srcs=["deid-test", "study", modality]))
    ds.SeriesInstanceUID = UID(generate_uid(entropy_srcs=["deid-test", "series", modality]))
    ds.Modality = modality
    ds.PatientID = patient_id
    ds.PatientName = "CANARY^SCREENSHOT"
    ds.Rows = 4
    ds.Columns = 4
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    if burned_in is not None:
        ds.BurnedInAnnotation = burned_in
    ds.PixelData = np.zeros((4, 4), dtype=np.uint8).tobytes()
    return ds


def _make_seg_dataset(
    *,
    ref_ct_series_uid: str,
    ref_ct_sop_uids: list[str],
    for_uid: str,
    study_uid: str,
    patient_id: str,
) -> Dataset:
    seg_sop_uid = str(generate_uid(entropy_srcs=["deid-test", "seg-sop"]))
    seg_series_uid = str(generate_uid(entropy_srcs=["deid-test", "seg-series"]))
    seg_class_uid = "1.2.840.10008.5.1.4.1.1.66.4"

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = UID(seg_class_uid)
    meta.MediaStorageSOPInstanceUID = UID(seg_sop_uid)
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = UID(generate_uid(entropy_srcs=["deid-test", "impl"]))

    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = UID(seg_class_uid)
    ds.SOPInstanceUID = UID(seg_sop_uid)
    ds.StudyInstanceUID = UID(study_uid)
    ds.SeriesInstanceUID = UID(seg_series_uid)
    ds.FrameOfReferenceUID = UID(for_uid)
    ds.Modality = "SEG"
    ds.SegmentationType = "BINARY"
    ds.PatientID = patient_id
    ds.PatientName = "CANARY^ALPHA"
    ds.Rows = 4
    ds.Columns = 4
    ds.BitsAllocated = 1
    ds.BitsStored = 1
    ds.HighBit = 0
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.NumberOfFrames = 2

    seg_item = Dataset()
    seg_item.SegmentNumber = 1
    seg_item.SegmentLabel = "TARGET_ROI"
    seg_item.SegmentAlgorithmType = "MANUAL"
    ds.SegmentSequence = DicomSequence([seg_item])

    shared = Dataset()
    ori = Dataset()
    ori.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    shared.PlaneOrientationSequence = DicomSequence([ori])
    pm = Dataset()
    pm.PixelSpacing = [1.0, 1.0]
    pm.SliceThickness = 2.0
    shared.PixelMeasuresSequence = DicomSequence([pm])
    ds.SharedFunctionalGroupsSequence = DicomSequence([shared])

    frames: list[Dataset] = []
    for idx, z in enumerate((0.0, 2.0)):
        fg = Dataset()
        pos = Dataset()
        pos.ImagePositionPatient = [0.0, 0.0, z]
        fg.PlanePositionSequence = DicomSequence([pos])
        sid = Dataset()
        sid.ReferencedSegmentNumber = 1
        fg.SegmentIdentificationSequence = DicomSequence([sid])
        deriv = Dataset()
        src = Dataset()
        src.ReferencedSOPClassUID = UID("1.2.840.10008.5.1.4.1.1.2")
        src.ReferencedSOPInstanceUID = UID(ref_ct_sop_uids[idx])
        deriv.SourceImageSequence = DicomSequence([src])
        fg.DerivationImageSequence = DicomSequence([deriv])
        frames.append(fg)
    ds.PerFrameFunctionalGroupsSequence = DicomSequence(frames)

    ref_series = Dataset()
    ref_series.SeriesInstanceUID = UID(ref_ct_series_uid)
    ref_insts = []
    for sop in ref_ct_sop_uids[:2]:
        ri = Dataset()
        ri.ReferencedSOPClassUID = UID("1.2.840.10008.5.1.4.1.1.2")
        ri.ReferencedSOPInstanceUID = UID(sop)
        ref_insts.append(ri)
    ref_series.ReferencedInstanceSequence = DicomSequence(ref_insts)
    ds.ReferencedSeriesSequence = DicomSequence([ref_series])

    mask_bits = np.zeros((2, 4, 4), dtype=np.uint8)
    mask_bits[:, 1:3, 1:3] = 1
    ds.PixelData = np.packbits(mask_bits.ravel(), bitorder="little").tobytes()
    return ds


def _collect_header_strings(ds: Dataset) -> list[str]:
    values: list[str] = []

    def _walk(node: Dataset) -> None:
        for elem in node:
            if elem.tag == Tag(0x7FE0, 0x0010):
                continue
            if elem.VR == "SQ":
                for item in elem.value:
                    _walk(item)
            elif elem.value is not None and not isinstance(elem.value, bytes | bytearray):
                values.append(str(elem.value))

    _walk(ds)
    return values


def _make_fake_cryptography_modules() -> dict[str, Any]:
    """Build deterministic XOR-stream + tag test double for mocked cryptography tests."""

    class _FakeScrypt:
        def __init__(self, *, salt: bytes, length: int, n: int, r: int, p: int) -> None:
            self.salt = salt
            self.length = length
            self.params = (n, r, p)

        def derive(self, passphrase: bytes) -> bytes:
            return hashlib.sha256(passphrase + self.salt).digest()[: self.length]

    class _FakeAESGCM:
        def __init__(self, key: bytes) -> None:
            self.key = key

        def _stream(self, nonce: bytes, size: int) -> bytes:
            out = bytearray()
            counter = 0
            while len(out) < size:
                out.extend(hashlib.sha256(self.key + nonce + counter.to_bytes(4, "big")).digest())
                counter += 1
            return bytes(out[:size])

        def encrypt(self, nonce: bytes, data: bytes, aad: bytes) -> bytes:
            ks = self._stream(nonce, len(data))
            ct = bytes(a ^ b for a, b in zip(data, ks, strict=True))
            tag = hashlib.sha256(self.key + nonce + aad + ct).digest()[:16]
            return ct + tag

        def decrypt(self, nonce: bytes, payload: bytes, aad: bytes) -> bytes:
            ct, tag = payload[:-16], payload[-16:]
            expected = hashlib.sha256(self.key + nonce + aad + ct).digest()[:16]
            if tag != expected:
                raise ValueError("Invalid authentication tag")
            ks = self._stream(nonce, len(ct))
            return bytes(a ^ b for a, b in zip(ct, ks, strict=True))

    return {
        "cryptography.hazmat.primitives.kdf.scrypt": SimpleNamespace(Scrypt=_FakeScrypt),
        "cryptography.hazmat.primitives.ciphers.aead": SimpleNamespace(AESGCM=_FakeAESGCM),
    }


def test_exports_and_blocked_optional_imports() -> None:
    expected_artifacts = {
        "DEID_DISCLAIMER",
        "DEID_RECEIPT_SCHEMA",
        "DEID_RECEIPT_SCHEMA_VERSION",
        "DICOM_CID_7050_MEANINGS",
        "HIPAA_LOW_POPULATION_ZIP3_PREFIXES",
        "DeidAuditReceipt",
        "DeidPolicy",
        "PseudonymRegistry",
        "QuarantinedItem",
        "TabularDeidConfig",
        "TabularDeidResult",
        "VaultFormat",
        "build_deid_receipt",
        "deidentify_tabular_csv",
        "validate_vault_path",
        "write_deid_receipt",
    }
    expected_imaging = {"DicomDeidResult", "deidentify_dicom_directory"}
    assert expected_artifacts.issubset(set(artifacts_pkg.__all__))
    assert expected_imaging.issubset(set(imaging_pkg.__all__))
    assert (expected_artifacts | expected_imaging).issubset(set(pynumbra.__all__))

    code = (
        "import importlib.abc, sys, types\n"
        "from pathlib import Path\n"
        "BLOCKED = {\n"
        "    'pydicom','cryptography','matplotlib','scipy','pandas',\n"
        "    'torch','monai','sklearn','nibabel','SimpleITK',\n"
        "}\n"
        "class Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ModuleNotFoundError(f'Blocked: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        f"src_root = Path({str(Path(__file__).resolve().parents[2] / 'src' / 'pynumbra')!r})\n"
        "pkg = types.ModuleType('pynumbra'); pkg.__path__ = [str(src_root)]\n"
        "art = types.ModuleType('pynumbra.artifacts')\n"
        "art.__path__ = [str(src_root / 'artifacts')]\n"
        "sys.modules['pynumbra'] = pkg\n"
        "sys.modules['pynumbra.artifacts'] = art\n"
        "import pynumbra.artifacts.deid as d\n"
        "assert d.DEID_RECEIPT_SCHEMA == 'pynumbra.deid_receipt'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_deid_policy_and_config_validation() -> None:
    default = DeidPolicy()
    assert default.cid_7050_codes() == ("113100",)
    assert default.to_dict()["cid_7050_codes"] == ["113100"]

    full = DeidPolicy(
        clean_descriptors=True,
        retain_modified_dates=True,
        retain_patient_characteristics=True,
        retain_device_identity=True,
        retain_safe_private=True,
        safe_private_allowlist=((0x0011, 0x1010),),
    )
    assert full.cid_7050_codes() == ("113100", "113105", "113107", "113108", "113109", "113111")

    with pytest.raises(InputError, match="safe_private_allowlist"):
        DeidPolicy(retain_safe_private=True)
    with pytest.raises(InputError, match="odd private group"):
        DeidPolicy(safe_private_allowlist=((0x0010, 0x0010),))
    with pytest.raises(InputError, match=r"0x0000\.\.0xFFFF"):
        DeidPolicy(safe_private_allowlist=((0x0011, 0x10000),))
    with pytest.raises(InputError, match="2-tuples"):
        DeidPolicy(safe_private_allowlist=((0x0011,),))  # type: ignore[arg-type]
    with pytest.raises(InputError, match="integer"):
        DeidPolicy(safe_private_allowlist=((0x0011, "1010"),))  # type: ignore[arg-type]
    with pytest.raises(InputError, match="date_shift_min_days"):
        DeidPolicy(date_shift_min_days=10, date_shift_max_days=-1)
    with pytest.raises(InputError, match="non-empty string"):
        DeidPolicy(profile="")
    with pytest.raises(InputError, match="date_mode"):
        TabularDeidConfig(date_mode="invalid")  # type: ignore[arg-type]

    t_cfg = TabularDeidConfig(patient_col="mrn", date_cols=("study_date",), date_mode="relative")
    assert t_cfg.to_dict()["has_patient_col"] is True
    assert t_cfg.to_dict()["date_mode"] == "relative"


def test_pseudonym_registry_and_vault_separation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg1 = PseudonymRegistry(date_shift_min_days=-365, date_shift_max_days=-1, seed=42)
    reg2 = PseudonymRegistry(date_shift_min_days=-365, date_shift_max_days=-1, seed=99)

    p1 = reg1.pseudonym_for_patient("MRN-111")
    assert p1 == "PAT_0001"
    assert reg1.pseudonym_for_patient(" MRN-111 ") == p1
    assert reg1.pseudonym_for_case("C-01") == "CASE_0001"
    assert reg1.pseudonym_for_identifier("ACC-9", scope="accession") == "ID_0001"
    assert reg1.pseudonym_for_identifier("ACC-9", scope="accession") == "ID_0001"

    off1 = reg1.date_offset_days("MRN-111")
    off2 = reg2.date_offset_days("MRN-111")
    assert -365 <= off1 <= -1
    assert -365 <= off2 <= -1
    assert off1 == reg1.date_offset_days("MRN-111")

    uid1 = reg1.remap_uid("1.2.840.10008.9.1")
    uid2 = reg2.remap_uid("1.2.840.10008.9.1")
    assert uid1.startswith("2.25.")
    assert len(uid1) <= 64
    assert uid1 != uid2
    assert uid1 == reg1.remap_uid("1.2.840.10008.9.1")

    with pytest.raises(InputError, match="must not be empty"):
        reg1.pseudonym_for_patient("   ")
    with pytest.raises(InputError, match="must be a string"):
        reg1.pseudonym_for_patient(123)  # type: ignore[arg-type]

    # Strict vault path separation (direct, traversal, symlink, input_dir, quarantine_dir).
    in_dir = tmp_path / "raw_in"
    out_dir = tmp_path / "clean_out"
    q_dir = tmp_path / "quarantine"
    in_dir.mkdir()
    out_dir.mkdir()
    q_dir.mkdir()

    for bad_vault in (
        out_dir / "vault.json",
        out_dir / "sub" / ".." / "vault.json",
        in_dir / "vault.json",
        q_dir / "vault.json",
        out_dir,
    ):
        with pytest.raises(ContractViolationError):
            validate_vault_path(
                bad_vault, input_dirs=[in_dir], output_dir=out_dir, quarantine_dir=q_dir
            )

    sym = tmp_path / "link_to_out"
    sym.symlink_to(out_dir)
    with pytest.raises(ContractViolationError):
        validate_vault_path(sym / "vault.json", output_dir=out_dir)

    # Plaintext JSON vault: 0o600 permissions + OS-encryption warning finding + round-trip.
    vault_json = tmp_path / "broker" / "vault.json"
    saved_path, digest, findings = reg1.save_vault(
        vault_json,
        vault_format="json",
        input_dirs=[in_dir],
        output_dir=out_dir,
    )
    assert saved_path == vault_json.resolve()
    assert len(digest) == 64
    assert any(f.code == "vault_unencrypted_json_os_encryption_required" for f in findings)
    if os.name == "posix":
        assert stat.S_IMODE(saved_path.stat().st_mode) == 0o600

    reloaded = PseudonymRegistry.load_vault(vault_json)
    assert reloaded.pseudonym_for_patient("MRN-111") == "PAT_0001"
    assert reloaded.date_offset_days("MRN-111") == off1
    assert reloaded.remap_uid("1.2.840.10008.9.1") == uid1
    assert reloaded.pseudonym_for_identifier("ACC-9", scope="accession") == "ID_0001"

    # Encrypted vault with missing cryptography fails loudly.
    enc_path = tmp_path / "broker" / "vault.enc.json"
    real_import = __import__("importlib").import_module

    def _missing_crypto(name: str, package: str | None = None) -> Any:
        if name.startswith("cryptography"):
            raise ModuleNotFoundError("No module named 'cryptography'")
        return real_import(name, package)

    monkeypatch.setattr("importlib.import_module", _missing_crypto)
    with pytest.raises(UnsupportedInputError, match="cryptography"):
        reg1.save_vault(enc_path, vault_format="encrypted", passphrase="test-passphrase-123")

    # Missing passphrase fails before importing cryptography.
    with pytest.raises(InputError, match="passphrase"):
        reg1.save_vault(enc_path, vault_format="encrypted", passphrase=None)
    with pytest.raises(InputError, match="empty"):
        reg1.save_vault(enc_path, vault_format="encrypted", passphrase="   ")

    # Encrypted vault round-trip using test double (or real cryptography if installed).
    fake_mods = _make_fake_cryptography_modules()

    def _fake_crypto(name: str, package: str | None = None) -> Any:
        if name in fake_mods:
            return fake_mods[name]
        return real_import(name, package)

    monkeypatch.setattr("importlib.import_module", _fake_crypto)
    enc_saved, enc_digest, enc_findings = reg1.save_vault(
        enc_path,
        vault_format="encrypted",
        passphrase="broker-secret-passphrase",
        input_dirs=[in_dir],
        output_dir=out_dir,
    )
    assert enc_saved.exists()
    assert len(enc_digest) == 64
    assert enc_findings == ()
    enc_payload = json.loads(enc_saved.read_text(encoding="utf-8"))
    assert enc_payload["cipher"] == "AES-256-GCM"
    assert enc_payload["kdf"] == "scrypt"
    assert "MRN-111" not in enc_saved.read_text(encoding="utf-8")
    assert base64.b64decode(enc_payload["salt_b64"])

    dec = PseudonymRegistry.load_vault(enc_saved, passphrase="broker-secret-passphrase")
    assert dec.pseudonym_for_patient("MRN-111") == "PAT_0001"
    assert dec.date_offset_days("MRN-111") == off1
    with pytest.raises(InputError, match="decrypt"):
        PseudonymRegistry.load_vault(enc_saved, passphrase="wrong-passphrase")

    # Bad vault file / format errors.
    bad_vault_file = tmp_path / "broker" / "bad.json"
    bad_vault_file.write_text('{"format": "unknown"}', encoding="utf-8")
    with pytest.raises(InputError, match="Unrecognized"):
        PseudonymRegistry.load_vault(bad_vault_file)


def test_tabular_deid_hipaa_safe_harbor_and_fail_closed(tmp_path: Path) -> None:
    assert len(HIPAA_LOW_POPULATION_ZIP3_PREFIXES) == 17
    in_csv = tmp_path / "raw_clinical.csv"
    out_csv = tmp_path / "scrubbed.csv"

    restricted_prefixes = sorted(HIPAA_LOW_POPULATION_ZIP3_PREFIXES)
    rows = [
        {
            "mrn": "MRN-77001",
            "acc": "ACC-500",
            "case": "RAW_CASE_A",
            "age": "93",
            "zip": f"{restricted_prefixes[0]}01",
            "study_date": "2024-06-15",
            "followup_date": "2024-07-15",
            "patient_name": "CANARY_ALICE",
            "clinical_note": "Free text note mentioning patient follow up status today.",
            "score": "0.72",
        },
        {
            "mrn": "MRN-77002",
            "acc": "ACC-501",
            "case": "RAW_CASE_B",
            "age": "65",
            "zip": "94107-1234",
            "study_date": "20240501",
            "followup_date": "20240511",
            "patient_name": "CANARY_BOB",
            "clinical_note": "Another brief note with several words inside it here.",
            "score": "0.31",
        },
    ]
    # Add remaining 16 restricted prefixes so every single one is tested.
    for idx, pfx in enumerate(restricted_prefixes[1:], start=3):
        rows.append(
            {
                "mrn": f"MRN-77{idx:03d}",
                "acc": f"ACC-{500 + idx}",
                "case": f"RAW_CASE_{idx}",
                "age": "89" if idx == 3 else ">89" if idx == 4 else "",
                "zip": f"{pfx}99" if idx % 2 == 0 else pfx,
                "study_date": "",
                "followup_date": "",
                "patient_name": f"CANARY_{idx}",
                "clinical_note": "",
                "score": "0.50",
            }
        )

    with in_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    reg = PseudonymRegistry(date_shift_min_days=-120, date_shift_max_days=-10, seed=7)

    # Free text fails closed unless dropped or explicitly allowed.
    with pytest.raises(ContractViolationError, match="free-text"):
        deidentify_tabular_csv(
            in_csv,
            out_csv,
            registry=reg,
            config=TabularDeidConfig(
                patient_col="mrn",
                case_col="case",
                id_cols=("acc",),
                date_cols=("study_date", "followup_date"),
                age_col="age",
                zip_col="zip",
                drop_cols=("patient_name",),
            ),
        )

    # Unconfigured suspected PHI column fails closed.
    with pytest.raises(ContractViolationError, match="PHI"):
        deidentify_tabular_csv(
            in_csv,
            out_csv,
            registry=reg,
            config=TabularDeidConfig(
                patient_col="mrn",
                case_col="case",
                id_cols=("acc",),
                date_cols=("study_date", "followup_date"),
                age_col="age",
                zip_col="zip",
                drop_cols=("clinical_note",),
            ),
        )

    # Shift mode with dropped free text & name.
    res = deidentify_tabular_csv(
        in_csv,
        out_csv,
        registry=reg,
        config=TabularDeidConfig(
            patient_col="mrn",
            case_col="case",
            id_cols=("acc",),
            date_cols=("study_date", "followup_date"),
            age_col="age",
            zip_col="zip",
            drop_cols=("patient_name", "clinical_note"),
            date_mode="shift",
        ),
    )
    assert res.n_rows == len(rows)
    assert res.n_ages_aggregated == 2
    assert res.n_zips_masked_zero == 17
    assert res.residual_phi_verified is True

    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        out_rows = list(csv.DictReader(handle))

    assert out_rows[0]["mrn"] == "PAT_0001"
    assert out_rows[0]["case"] == "CASE_0001"
    assert out_rows[0]["acc"] == "ID_0001"
    assert out_rows[0]["age"] == "90+"
    assert out_rows[0]["zip"] == "000"
    assert out_rows[1]["age"] == "65"
    assert out_rows[1]["zip"] == "941"
    assert out_rows[2]["age"] == "89"
    assert out_rows[3]["age"] == "90+"
    assert "patient_name" not in out_rows[0]
    assert "clinical_note" not in out_rows[0]

    # Check exact date shift interval preservation matching shared registry.
    expected_off = reg.date_offset_days("MRN-77001")
    d0 = dt.date(2024, 6, 15) + dt.timedelta(days=expected_off)
    d1 = dt.date(2024, 7, 15) + dt.timedelta(days=expected_off)
    assert out_rows[0]["study_date"] == d0.isoformat()
    assert out_rows[0]["followup_date"] == d1.isoformat()

    # Relative mode + explicit allow_free_text_cols emits mandatory human-QA warning.
    rel_csv = tmp_path / "relative.csv"
    rel_res = deidentify_tabular_csv(
        in_csv,
        rel_csv,
        registry=reg,
        config=TabularDeidConfig(
            patient_col="mrn",
            date_cols=("study_date", "followup_date"),
            index_date_col="study_date",
            age_col="age",
            zip_col="zip",
            drop_cols=("patient_name",),
            allow_free_text_cols=("clinical_note",),
            date_mode="relative",
        ),
    )
    assert any(f.code == "free_text_human_qa_required" for f in rel_res.findings)
    with rel_csv.open("r", encoding="utf-8", newline="") as handle:
        rel_rows = list(csv.DictReader(handle))
    assert rel_rows[0]["study_date"] == "0"
    assert rel_rows[0]["followup_date"] == "30"
    assert rel_rows[1]["followup_date"] == "10"

    # Drop date mode removes date columns completely.
    drop_csv = tmp_path / "drop_dates.csv"
    deidentify_tabular_csv(
        in_csv,
        drop_csv,
        registry=reg,
        config=TabularDeidConfig(
            patient_col="mrn",
            date_cols=("study_date", "followup_date"),
            drop_cols=("patient_name", "clinical_note"),
            date_mode="drop",
        ),
    )
    with drop_csv.open("r", encoding="utf-8", newline="") as handle:
        hdr = next(csv.reader(handle))
    assert "study_date" not in hdr
    assert "followup_date" not in hdr

    # In-place overwrite rejection.
    with pytest.raises(ContractViolationError, match="in place"):
        deidentify_tabular_csv(in_csv, in_csv, registry=reg, config=TabularDeidConfig())


def test_dicom_deid_uid_graph_quarantine_and_dvh_parity(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_dcm"
    raw_dir.mkdir()
    clean_dir = tmp_path / "clean_dcm"
    q_dir = tmp_path / "quarantine_dcm"

    raw_mrn = "MRN-CANARY-4242"
    raw_name = "CANARY^ZELDA"
    raw_dob = "19320419"
    raw_inst = "CANARY_HOSPITAL_WEST"
    raw_acc = "ACC-CANARY-88"

    spec = SyntheticCTSpec(
        shape=(4, 16, 16), pixel_spacing=(1.0, 1.0), slice_spacing=2.5, uid_seed=11
    )
    ct_datasets = build_synthetic_ct_datasets(spec)
    ct_study_uid = str(ct_datasets[0].StudyInstanceUID)
    ct_series_uid = str(ct_datasets[0].SeriesInstanceUID)
    ct_for_uid = str(ct_datasets[0].FrameOfReferenceUID)
    ct_sop_uids = [str(ds.SOPInstanceUID) for ds in ct_datasets]

    for idx, ds in enumerate(ct_datasets):
        ds.PatientID = raw_mrn
        ds.PatientName = raw_name
        ds.PatientBirthDate = raw_dob
        ds.PatientAge = "093Y"
        ds.PatientSex = "F"
        ds.InstitutionName = raw_inst
        ds.AccessionNumber = raw_acc
        ds.StudyDate = "20240615"
        ds.SeriesDate = "20240615"
        ds.AcquisitionDateTime = "20240615143022"
        ds.BodyPartExamined = "HEAD"
        ds.SeriesDescription = "Clean axial phantom"
        ds.add_new(Tag(0x0011, 0x0010), "LO", "PYNUMBRA_TEST_CREATOR")
        ds.add_new(Tag(0x0011, 0x1010), "LO", "PRIVATE_CANARY_SECRET")
        ds.add_new(Tag(0x6000, 0x0010), "US", 16)
        ds.add_new(Tag(0x5000, 0x0010), "US", 4)
        save_rt_dataset(ds, raw_dir / f"CT_RAW_{idx}.dcm")

    # RTDOSE + RTSTRUCT + RTPLAN linked to CT FoR and SOP UIDs.
    dose_arr = np.full((4, 16, 16), 50.0, dtype=np.float64)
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
    plan_ds = build_synthetic_rtplan(frame_of_reference_uid=ct_for_uid)
    plan_ds.StudyInstanceUID = UID(ct_study_uid)
    plan_ds.PatientID = raw_mrn
    plan_ds.PatientName = raw_name
    ref_plan_item = Dataset()
    ref_plan_item.ReferencedSOPClassUID = plan_ds.SOPClassUID
    ref_plan_item.ReferencedSOPInstanceUID = plan_ds.SOPInstanceUID
    dose_ds.ReferencedRTPlanSequence = DicomSequence([ref_plan_item])
    ref_dose_item = Dataset()
    ref_dose_item.ReferencedSOPClassUID = dose_ds.SOPClassUID
    ref_dose_item.ReferencedSOPInstanceUID = dose_ds.SOPInstanceUID
    plan_ds.ReferencedDoseSequence = DicomSequence([ref_dose_item])

    raw_dose_path = save_rt_dataset(dose_ds, raw_dir / "RTDOSE_RAW.dcm")
    save_rt_dataset(plan_ds, raw_dir / "RTPLAN_RAW.dcm")
    orig_dose = load_rtdose(raw_dose_path)

    polys = [
        rect_contour_lps(orig_dose.image.geometry, k, (3.5, 11.5), (3.5, 11.5)) for k in range(1, 3)
    ]
    struct_ds = build_synthetic_rtstruct(
        [(1, "PTV_TARGET", "PTV", polys)],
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
    # Add ReferencedFrameOfReference -> RTReferencedStudy -> RTReferencedSeries link.
    ref_for_item = Dataset()
    ref_for_item.FrameOfReferenceUID = UID(ct_for_uid)
    rt_ref_study = Dataset()
    rt_ref_study.ReferencedSOPClassUID = UID("1.2.840.10008.3.1.2.3.1")
    rt_ref_study.ReferencedSOPInstanceUID = UID(ct_study_uid)
    rt_ref_series = Dataset()
    rt_ref_series.SeriesInstanceUID = UID(ct_series_uid)
    rt_ref_study.RTReferencedSeriesSequence = DicomSequence([rt_ref_series])
    ref_for_item.RTReferencedStudySequence = DicomSequence([rt_ref_study])
    struct_ds.ReferencedFrameOfReferenceSequence = DicomSequence([ref_for_item])
    raw_struct_path = save_rt_dataset(struct_ds, raw_dir / "RTSTRUCT_RAW.dcm")
    orig_struct = load_rtstruct(raw_struct_path)
    orig_mask = orig_struct.rasterize("PTV_TARGET", orig_dose.image.geometry)
    orig_dvh = compute_dvh(orig_dose.image, orig_mask, roi_name="PTV_TARGET", bin_width_gy=0.5)

    # SEG referencing CT series and SOP UIDs.
    seg_ds = _make_seg_dataset(
        ref_ct_series_uid=ct_series_uid,
        ref_ct_sop_uids=ct_sop_uids,
        for_uid=ct_for_uid,
        study_uid=ct_study_uid,
        patient_id=raw_mrn,
    )
    save_rt_dataset(seg_ds, raw_dir / "SEG_RAW.dcm")

    # High-risk modalities quarantined fail-closed.
    save_rt_dataset(
        _make_sc_dataset(modality="SC", burned_in="YES", patient_id=raw_mrn), raw_dir / "SC.dcm"
    )
    save_rt_dataset(
        _make_sc_dataset(
            modality="US",
            sop_class_uid="1.2.840.10008.5.1.4.1.1.6.1",
            burned_in=None,
            patient_id=raw_mrn,
        ),
        raw_dir / "US.dcm",
    )
    save_rt_dataset(
        _make_sc_dataset(
            modality="DOC",
            sop_class_uid="1.2.840.10008.5.1.4.1.1.104.1",
            burned_in="NO",
            patient_id=raw_mrn,
        ),
        raw_dir / "DOC.dcm",
    )

    # Non-DICOM file ignored gracefully.
    (raw_dir / "README.txt").write_text("ignore me", encoding="utf-8")

    # Reject quarantine_dir inside output_dir or input_dir.
    with pytest.raises(ContractViolationError, match="quarantine_dir"):
        deidentify_dicom_directory(
            raw_dir, clean_dir, registry=PseudonymRegistry(seed=1), quarantine_dir=clean_dir / "q"
        )

    reg = PseudonymRegistry(date_shift_min_days=-100, date_shift_max_days=-10, seed=123)
    policy = DeidPolicy(
        retain_modified_dates=True,
        retain_patient_characteristics=True,
        clean_descriptors=True,
        pixel_phi_verified=True,  # MUST STILL STAY 'NO' because 3 files were quarantined!
    )
    res = deidentify_dicom_directory(
        raw_dir,
        clean_dir,
        registry=reg,
        policy=policy,
        quarantine_dir=q_dir,
    )

    assert res.n_files_scanned == 11  # 4 CT + RTDOSE + RTPLAN + RTSTRUCT + SEG + SC + US + DOC
    assert res.n_files_written == 8
    assert len(res.quarantined_items) == 3
    assert all(q.copied_to_quarantine and q.quarantine_filename for q in res.quarantined_items)
    assert res.patient_identity_removed == "NO"  # truthful even though pixel_phi_verified=True!
    assert res.private_tags_stripped >= 4
    assert res.overlay_groups_stripped == 4
    assert res.curve_groups_stripped == 4
    assert any(f.code == "facial_anatomy_defacing_review_required" for f in res.findings)
    assert any(f.code == "dicom_high_risk_files_quarantined" for f in res.findings)

    # Check zero canary tokens, private tags, overlays, curves in all emitted DICOM files.
    canaries = (
        raw_mrn,
        raw_name,
        raw_dob,
        raw_inst,
        raw_acc,
        "PRIVATE_CANARY_SECRET",
        ct_study_uid,
        ct_series_uid,
        ct_for_uid,
        *ct_sop_uids,
    )
    expected_offset = reg.date_offset_days(raw_mrn)
    expected_shifted_da = (dt.date(2024, 6, 15) + dt.timedelta(days=expected_offset)).strftime(
        "%Y%m%d"
    )
    for dcm_path in sorted(clean_dir.glob("*.dcm")):
        ds = pydicom.dcmread(dcm_path)
        assert ds.PatientIdentityRemoved == "NO"
        cid_codes = [item.CodeValue for item in ds.DeidentificationMethodCodeSequence]
        assert cid_codes == ["113100", "113105", "113107", "113108"]
        all_hdr = "\n".join(_collect_header_strings(ds))
        for token in canaries:
            assert token not in all_hdr, f"Canary leaked in {dcm_path.name}"
        if ds.Modality == "CT":
            assert ds.PatientID == "PAT_0001"
            assert ds.PatientName == ""
            assert ds.PatientBirthDate == ""
            assert ds.PatientAge == "090Y"
            assert ds.PatientSex == "F"
            assert ds.StudyDate == expected_shifted_da
            assert ds.AcquisitionDateTime == f"{expected_shifted_da}000000"
            assert ds.SeriesDescription == "Clean axial phantom"

    # Reload scrubbed CT + RTSTRUCT + RTDOSE + RTPLAN + SEG and verify geometry + DVH parity!
    new_ct = load_ct_series(clean_dir)
    orig_ct = load_ct_series(raw_dir)
    np.testing.assert_allclose(new_ct.image.array, orig_ct.image.array)
    np.testing.assert_allclose(new_ct.image.geometry.affine, orig_ct.image.geometry.affine)

    dose_files = sorted(clean_dir.glob("RTDOSE_*.dcm"))
    struct_files = sorted(clean_dir.glob("RTSTRUCT_*.dcm"))
    plan_files = sorted(clean_dir.glob("RTPLAN_*.dcm"))
    seg_files = sorted(clean_dir.glob("SEG_*.dcm"))
    assert len(dose_files) == 1
    assert len(struct_files) == 1
    assert len(plan_files) == 1
    assert len(seg_files) == 1

    new_dose = load_rtdose(dose_files[0])
    new_struct = load_rtstruct(struct_files[0])
    new_plan = load_rtplan(plan_files[0])
    new_seg = load_dicom_seg(seg_files[0])

    assert new_plan.n_beams == 2
    assert new_seg.segment_labels == ("TARGET_ROI",)
    assert new_ct.image.geometry.shape == orig_ct.image.geometry.shape
    assert new_dose.image.geometry.shape == orig_dose.image.geometry.shape
    np.testing.assert_allclose(new_dose.image.array, orig_dose.image.array)
    np.testing.assert_allclose(new_dose.image.geometry.affine, orig_dose.image.geometry.affine)

    # Verify coherent remapped UID graph across CT / RTSTRUCT / RTDOSE / RTPLAN / SEG.
    new_ct_ds = pydicom.dcmread(new_ct.sorted_files[0])
    new_struct_ds = pydicom.dcmread(struct_files[0])
    new_dose_ds = pydicom.dcmread(dose_files[0])
    new_plan_ds = pydicom.dcmread(plan_files[0])
    new_seg_ds = pydicom.dcmread(seg_files[0])
    assert (
        new_struct_ds.ReferencedFrameOfReferenceSequence[0].FrameOfReferenceUID
        == new_ct_ds.FrameOfReferenceUID
    )
    assert (
        new_struct_ds.ReferencedFrameOfReferenceSequence[0]
        .RTReferencedStudySequence[0]
        .RTReferencedSeriesSequence[0]
        .SeriesInstanceUID
        == new_ct_ds.SeriesInstanceUID
    )
    assert (
        new_dose_ds.ReferencedRTPlanSequence[0].ReferencedSOPInstanceUID
        == new_plan_ds.SOPInstanceUID
    )
    assert (
        new_plan_ds.ReferencedDoseSequence[0].ReferencedSOPInstanceUID == new_dose_ds.SOPInstanceUID
    )
    assert new_seg_ds.ReferencedSeriesSequence[0].SeriesInstanceUID == new_ct_ds.SeriesInstanceUID

    new_mask = new_struct.rasterize("PTV_TARGET", new_dose.image.geometry)
    new_dvh = compute_dvh(new_dose.image, new_mask, roi_name="PTV_TARGET", bin_width_gy=0.5)
    assert new_dvh.voxel_count == orig_dvh.voxel_count
    assert new_dvh.volume_cc == pytest.approx(orig_dvh.volume_cc)
    assert new_dvh.mean_gy == pytest.approx(orig_dvh.mean_gy)
    assert new_dvh.d95_gy == pytest.approx(orig_dvh.d95_gy)

    # Clean directory with NO quarantined files + pixel_phi_verified=True -> (0012,0062) = 'YES'.
    clean_only_in = tmp_path / "clean_only_in"
    clean_only_in.mkdir()
    ct_single = build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 8, 8), uid_seed=99))[0]
    ct_single.PatientID = "SAFE-01"
    ct_single.add_new(Tag(0x0011, 0x0010), "LO", "SAFE_CREATOR")
    ct_single.add_new(Tag(0x0011, 0x1010), "LO", "ALLOWLISTED_VAL")
    ct_single.SeriesDescription = "Contains SAFE-01 identifier"
    save_rt_dataset(ct_single, clean_only_in / "ct0.dcm")

    yes_out = tmp_path / "yes_out"
    yes_res = deidentify_dicom_directory(
        clean_only_in,
        yes_out,
        registry=PseudonymRegistry(seed=5),
        policy=DeidPolicy(
            clean_descriptors=True,
            retain_safe_private=True,
            safe_private_allowlist=((0x0011, 0x1010),),
            pixel_phi_verified=True,
        ),
    )
    assert yes_res.patient_identity_removed == "YES"
    out_ds = pydicom.dcmread(next(yes_out.glob("*.dcm")))
    assert out_ds.PatientIdentityRemoved == "YES"
    assert Tag(0x0011, 0x1010) in out_ds
    assert Tag(0x0008, 0x103E) not in out_ds  # leaky description stripped
    assert "113111" in [item.CodeValue for item in out_ds.DeidentificationMethodCodeSequence]


def test_build_and_write_deid_receipt(tmp_path: Path) -> None:
    reg = PseudonymRegistry(seed=10)
    reg.pseudonym_for_patient("MRN-SECRET-001")
    policy = DeidPolicy()

    receipt = build_deid_receipt(
        policy=policy,
        registry=reg,
        emitted_files={"dicom/CT_S001_0001.dcm": "a" * 64},
        n_cases=1,
        n_series=1,
        quarantined_items=(
            QuarantinedItem(
                sha256="b" * 64,
                modality="SC",
                reason_code="burned_in_annotation_yes",
                reason="Quarantined SC instance.",
                copied_to_quarantine=True,
                quarantine_filename="bbbbbbbbbbbbbbbb.dcm",
            ),
        ),
        vault_mode="none",
    )
    assert isinstance(receipt, DeidAuditReceipt)
    assert receipt.patient_identity_removed == "NO"
    data = json.loads(receipt.to_json())
    assert data["schema"] == "pynumbra.deid_receipt"
    assert data["n_quarantined"] == 1
    assert "MRN-SECRET-001" not in receipt.to_json()
    md = receipt.to_markdown()
    assert "De-Identification Audit Receipt" in md
    assert "Quarantined Items" in md
    assert "honest broker is an organizational role" in md

    out_path = tmp_path / "deid_receipt.json"
    write_deid_receipt(receipt, out_path)
    assert out_path.exists()
    with pytest.raises(InputError, match="already exists"):
        write_deid_receipt(receipt, out_path)

    with pytest.raises(ContractViolationError, match="YES"):
        build_deid_receipt(
            policy=policy,
            registry=reg,
            emitted_files={"a.dcm": "a" * 64},
            patient_identity_removed="YES",
        )


def test_artifacts_deid_edge_cases_and_error_contracts(tmp_path: Path) -> None:
    # _sanitize_filename fallback, policy validation, vault path & load errors.
    in_file = tmp_path / "input.csv"
    in_file.write_text("mrn,age\nM1,50\n", encoding="utf-8")
    with pytest.raises(ContractViolationError, match="empty"):
        validate_vault_path("   ")
    with pytest.raises(ContractViolationError, match="overwriting an input file"):
        validate_vault_path(in_file, input_dirs=[in_file])

    with pytest.raises(InputError, match="non-empty string"):
        DeidPolicy(policy_version="")
    with pytest.raises(InputError, match="integer"):
        PseudonymRegistry(seed="not-an-int")  # type: ignore[arg-type]
    with pytest.raises(InputError, match="date_shift_min_days"):
        PseudonymRegistry(date_shift_min_days=5, date_shift_max_days=1)

    reg = PseudonymRegistry(seed=1)
    reg.pseudonym_for_patient("PAT_RAW_01")
    with pytest.raises(InputError, match="vault_format"):
        reg.save_vault(tmp_path / "v.json", vault_format="xml")  # type: ignore[arg-type]
    v_path = tmp_path / "v.json"
    reg.save_vault(v_path, vault_format="json")
    with pytest.raises(InputError, match="already exists"):
        reg.save_vault(v_path, vault_format="json")

    with pytest.raises(InputError, match="does not exist"):
        PseudonymRegistry.load_vault(tmp_path / "missing_vault.json")
    bad_json = tmp_path / "bad_json.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(InputError, match="not valid UTF-8 JSON"):
        PseudonymRegistry.load_vault(bad_json)
    list_json = tmp_path / "list_json.json"
    list_json.write_text("[]", encoding="utf-8")
    with pytest.raises(InputError, match="must be an object"):
        PseudonymRegistry.load_vault(list_json)
    with pytest.raises(InputError, match="Unsupported linkage vault payload"):
        PseudonymRegistry.from_vault_dict({"format": "other"})
    with pytest.raises(InputError, match="date_shift_range_days"):
        PseudonymRegistry.from_vault_dict(
            {"format": "pynumbra.deid_vault.json", "date_shift_range_days": [1]}
        )

    # Encrypted vault missing kdf_params.
    bad_enc = tmp_path / "bad_enc.json"
    bad_enc.write_text(
        json.dumps({"format": "pynumbra.deid_vault.encrypted", "version": 1}),
        encoding="utf-8",
    )
    with pytest.raises(InputError, match="passphrase"):
        PseudonymRegistry.load_vault(bad_enc)

    # Tabular CSV error contracts.
    out_csv = tmp_path / "out.csv"
    with pytest.raises(InputError, match="does not exist"):
        deidentify_tabular_csv(tmp_path / "no.csv", out_csv, registry=reg)
    dir_target = tmp_path / "dir_target"
    dir_target.mkdir()
    with pytest.raises(InputError, match="directory"):
        deidentify_tabular_csv(in_file, dir_target, registry=reg)
    out_csv.write_text("existing", encoding="utf-8")
    with pytest.raises(InputError, match="already exists"):
        deidentify_tabular_csv(in_file, out_csv, registry=reg)

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(InputError, match="empty"):
        deidentify_tabular_csv(empty_csv, tmp_path / "e_out.csv", registry=reg)

    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("mrn,mrn\nM1,M2\n", encoding="utf-8")
    with pytest.raises(InputError, match="duplicate column"):
        deidentify_tabular_csv(dup_csv, tmp_path / "d_out.csv", registry=reg)

    miss_col_csv = tmp_path / "miss.csv"
    miss_col_csv.write_text("mrn,score\nM1,1.0\n", encoding="utf-8")
    with pytest.raises(InputError, match="not found"):
        deidentify_tabular_csv(
            miss_col_csv,
            tmp_path / "m_out.csv",
            registry=reg,
            config=TabularDeidConfig(age_col="age"),
        )

    shift_no_pat = tmp_path / "shift_no_pat.csv"
    shift_no_pat.write_text("dt\n2024-01-01\n", encoding="utf-8")
    with pytest.raises(InputError, match="requires patient_col"):
        deidentify_tabular_csv(
            shift_no_pat,
            tmp_path / "s_out.csv",
            registry=reg,
            config=TabularDeidConfig(date_cols=("dt",), date_mode="shift"),
        )

    all_drop = tmp_path / "all_drop.csv"
    all_drop.write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(InputError, match="All columns were dropped"):
        deidentify_tabular_csv(
            all_drop,
            tmp_path / "ad_out.csv",
            registry=reg,
            config=TabularDeidConfig(drop_cols=("a",)),
        )

    bad_vals = tmp_path / "bad_vals.csv"
    bad_vals.write_text("mrn,age,zip,dt\nM1,abc,99999,2024-01-01\n", encoding="utf-8")
    with pytest.raises(InputError, match="Non-numeric age"):
        deidentify_tabular_csv(
            bad_vals,
            tmp_path / "bv_out.csv",
            registry=reg,
            config=TabularDeidConfig(patient_col="mrn", age_col="age"),
        )
    bad_neg = tmp_path / "bad_neg.csv"
    bad_neg.write_text("mrn,age\nM1,-5\n", encoding="utf-8")
    with pytest.raises(InputError, match="non-negative"):
        deidentify_tabular_csv(
            bad_neg,
            tmp_path / "bn_out.csv",
            registry=reg,
            config=TabularDeidConfig(patient_col="mrn", age_col="age"),
        )
    bad_zip = tmp_path / "bad_zip.csv"
    bad_zip.write_text("mrn,zip\nM1,XYZ\n", encoding="utf-8")
    with pytest.raises(InputError, match="Unrecognized ZIP"):
        deidentify_tabular_csv(
            bad_zip,
            tmp_path / "bz_out.csv",
            registry=reg,
            config=TabularDeidConfig(patient_col="mrn", zip_col="zip"),
        )
    bad_dt = tmp_path / "bad_dt.csv"
    bad_dt.write_text("mrn,dt\nM1,not-a-date\n", encoding="utf-8")
    with pytest.raises(InputError, match="Unrecognized date"):
        deidentify_tabular_csv(
            bad_dt,
            tmp_path / "bd_out.csv",
            registry=reg,
            config=TabularDeidConfig(patient_col="mrn", date_cols=("dt",)),
        )

    # Prose-content free-text detection (column name looks harmless, value is a sentence).
    prose_csv = tmp_path / "prose.csv"
    prose_csv.write_text(
        "mrn,col_x\nM1,This harmless looking column contains a full multi word sentence here\n",
        encoding="utf-8",
    )
    with pytest.raises(ContractViolationError, match="free-text"):
        deidentify_tabular_csv(
            prose_csv,
            tmp_path / "pr_out.csv",
            registry=reg,
            config=TabularDeidConfig(patient_col="mrn"),
        )

    # Fractional age + valid 3-digit non-restricted ZIP + relative date without index_date_col.
    misc_csv = tmp_path / "misc.csv"
    misc_csv.write_text(
        "mrn,case_x,id_x,age,zip,d1,d2\nM1,C1,I1,42.5,941,2024-03-10,2024-03-25\n",
        encoding="utf-8",
    )
    misc_out = tmp_path / "misc_out.csv"
    misc_res = deidentify_tabular_csv(
        misc_csv,
        misc_out,
        registry=reg,
        config=TabularDeidConfig(
            patient_col="mrn",
            case_col="case_x",
            id_cols=("id_x",),
            age_col="age",
            zip_col="zip",
            date_cols=("d1", "d2"),
            date_mode="relative",
        ),
    )
    assert misc_res.n_zips_truncated == 1
    assert misc_res.n_zips_masked_zero == 0
    with misc_out.open("r", encoding="utf-8", newline="") as handle:
        mrow = next(csv.DictReader(handle))
    assert mrow["age"] == "42.5"
    assert mrow["zip"] == "941"
    assert mrow["d1"] == "0"
    assert mrow["d2"] == "15"

    # write_deid_receipt rejects directory target.
    rec = build_deid_receipt(policy=DeidPolicy(), registry=reg, emitted_files={"a": "0" * 64})
    with pytest.raises(InputError, match="directory"):
        write_deid_receipt(rec, dir_target)


def test_dicom_deid_edge_cases_options_and_error_contracts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_edge"
    raw_dir.mkdir()
    reg = PseudonymRegistry(seed=21)

    with pytest.raises(InputError, match="does not exist"):
        deidentify_dicom_directory(tmp_path / "missing", tmp_path / "out", registry=reg)
    with pytest.raises(ContractViolationError, match="strictly separated from input_dir"):
        deidentify_dicom_directory(raw_dir, raw_dir / "nested_out", registry=reg)
    with pytest.raises(ContractViolationError, match="quarantine_dir"):
        deidentify_dicom_directory(
            raw_dir, tmp_path / "out2", registry=reg, quarantine_dir=raw_dir / "nested_q"
        )

    # CT with device identity, missing PatientID/Name, young age, Type-3 dates,
    # RequestAttributesSequence, invalid date value, and file_meta private tag.
    ct_ds = build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 8, 8), uid_seed=55))[0]
    del ct_ds.PatientID
    del ct_ds.PatientName
    ct_ds.PatientAge = "045Y"
    ct_ds.PatientWeight = "72"
    ct_ds.PatientSex = "M"
    ct_ds.Manufacturer = "TestVendor"
    ct_ds.InstitutionName = "TestHospital"
    ct_ds.StudyDate = "20240501"
    ct_ds.SeriesDate = "20240502"
    ct_ds.AcquisitionDate = "20240503"
    ct_ds.AcquisitionDateTime = "20240230000000"  # invalid calendar day (Feb 30)
    ct_ds.BodyPartExamined = "NECK"
    ct_ds.SeriesDescription = "H&N planning"
    req_item = Dataset()
    req_item.RequestedProcedureID = "PROC-1"
    ct_ds.RequestAttributesSequence = DicomSequence([req_item])
    save_rt_dataset(ct_ds, raw_dir / "ct_edge.dcm")

    # Add CT slice with BurnedInAnnotation='YES' to confirm quarantine on CT too.
    ct_burned = build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 8, 8), uid_seed=56))[0]
    ct_burned.BurnedInAnnotation = "YES"
    save_rt_dataset(ct_burned, raw_dir / "ct_burned.dcm")

    # 1) Default profile: strips device identity, patient chars, descriptors, Type-3 dates.
    out_default = tmp_path / "out_default"
    res_def = deidentify_dicom_directory(raw_dir, out_default, registry=reg)
    assert res_def.n_files_written == 1
    assert len(res_def.quarantined_items) == 1
    assert any(f.code == "facial_anatomy_defacing_review_required" for f in res_def.findings)
    ds_def = pydicom.dcmread(next(out_default.glob("*.dcm")))
    assert ds_def.PatientID == "PAT_0001"
    assert ds_def.PatientName == ""
    assert ds_def.PatientSex == ""
    assert "PatientAge" not in ds_def
    assert "PatientWeight" not in ds_def
    assert "Manufacturer" not in ds_def
    assert "InstitutionName" not in ds_def
    assert "SeriesDate" not in ds_def
    assert "AcquisitionDate" not in ds_def
    assert "RequestAttributesSequence" not in ds_def
    assert ds_def.StudyDate == ""

    # Output already exists without overwrite=True fails loudly.
    with pytest.raises(InputError, match="already exists"):
        deidentify_dicom_directory(raw_dir, out_default, registry=reg)

    # 2) Retain device identity + patient chars + modified dates + overwrite=True.
    res_ret = deidentify_dicom_directory(
        raw_dir,
        out_default,
        registry=reg,
        policy=DeidPolicy(
            retain_device_identity=True,
            retain_patient_characteristics=True,
            retain_modified_dates=True,
        ),
        overwrite=True,
    )
    assert res_ret.n_files_written == 1
    assert any(f.code == "dicom_modified_dates_retained" for f in res_ret.findings)
    ds_ret = pydicom.dcmread(next(out_default.glob("*.dcm")))
    assert ds_ret.Manufacturer == "TestVendor"
    assert ds_ret.PatientAge == "045Y"
    assert ds_ret.PatientWeight == "72"
    assert ds_ret.PatientSex == "M"
    assert ds_ret.StudyDate != ""
    assert "AcquisitionDateTime" not in ds_ret  # invalid DT dropped cleanly

    # 3) Direct unit check of _verify_scrubbed_dataset catching leftover tags & canaries.
    from pynumbra.imaging.deid import _verify_scrubbed_dataset

    bad_priv = pydicom.dcmread(next(out_default.glob("*.dcm")))
    bad_priv.add_new(Tag(0x0013, 0x1010), "LO", "LEAK")
    with pytest.raises(ContractViolationError, match="private tag"):
        _verify_scrubbed_dataset(
            bad_priv,
            policy=DeidPolicy(),
            allowlist_with_creators=set(),
            expected_pir="NO",
            raw_canaries=frozenset(),
        )

    bad_ov = pydicom.dcmread(next(out_default.glob("*.dcm")))
    bad_ov.add_new(Tag(0x6000, 0x0010), "US", 8)
    with pytest.raises(ContractViolationError, match="overlay tag"):
        _verify_scrubbed_dataset(
            bad_ov,
            policy=DeidPolicy(),
            allowlist_with_creators=set(),
            expected_pir="NO",
            raw_canaries=frozenset(),
        )

    bad_cv = pydicom.dcmread(next(out_default.glob("*.dcm")))
    bad_cv.add_new(Tag(0x5000, 0x0010), "US", 4)
    with pytest.raises(ContractViolationError, match="curve tag"):
        _verify_scrubbed_dataset(
            bad_cv,
            policy=DeidPolicy(),
            allowlist_with_creators=set(),
            expected_pir="NO",
            raw_canaries=frozenset(),
        )

    bad_canary = pydicom.dcmread(next(out_default.glob("*.dcm")))
    bad_canary.SeriesDescription = "LEAK_TOKEN_999"
    with pytest.raises(ContractViolationError, match="canary"):
        _verify_scrubbed_dataset(
            bad_canary,
            policy=DeidPolicy(),
            allowlist_with_creators=set(),
            expected_pir="NO",
            raw_canaries=frozenset({"LEAK_TOKEN_999"}),
        )

    with pytest.raises(ContractViolationError, match="mismatch"):
        _verify_scrubbed_dataset(
            pydicom.dcmread(next(out_default.glob("*.dcm"))),
            policy=DeidPolicy(),
            allowlist_with_creators=set(),
            expected_pir="YES",
            raw_canaries=frozenset(),
        )

    # 4) Verify invalid date/age helper edge cases and non-DICOM/missing tag resilience.
    from pynumbra.imaging.deid import (
        _aggregate_dicom_age,
        _is_facial_anatomy,
        _shift_dicom_date,
        _shift_dicom_datetime,
    )

    assert _shift_dicom_date("bad", -5) is None
    assert _shift_dicom_date("20240230", -5) is None
    assert _shift_dicom_datetime("bad", -5) is None
    assert _shift_dicom_datetime("20240230000000", -5) is None
    assert _aggregate_dicom_age("ABC") is None
    assert _aggregate_dicom_age("095Y") == "090Y"
    plain_ds = Dataset()
    plain_ds.BodyPartExamined = "ABDOMEN"
    assert not _is_facial_anatomy(plain_ds)
    plain_ds.SeriesDescription = "Head/Neck protocol"
    assert _is_facial_anatomy(plain_ds)


def test_audit_regressions_ca001_to_ca013(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # CA-001: output_dir as parent of input_dir with overwrite=True must fail closed
    # without deleting raw inputs.
    parent = tmp_path / "ca001_parent"
    raw_nested = parent / "raw_dcm"
    raw_nested.mkdir(parents=True)
    nested_ct = build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 8, 8), uid_seed=101))[0]
    raw_slice = save_rt_dataset(nested_ct, raw_nested / "slice0.dcm")
    with pytest.raises(ContractViolationError, match="ancestor"):
        deidentify_dicom_directory(
            raw_nested,
            parent,
            registry=PseudonymRegistry(seed=1),
            overwrite=True,
        )
    assert raw_slice.exists()

    # CA-002: (300E,*) review tags removed while (300A,000C) RTPlanGeometry &
    # (300A,000E) PrescriptionDescription are preserved.
    ca002_in = tmp_path / "ca002_in"
    ca002_out = tmp_path / "ca002_out"
    ca002_in.mkdir()
    plan_ds = build_synthetic_rtplan()
    plan_ds.RTPlanGeometry = "PATIENT"
    plan_ds.PrescriptionDescription = "Standard plan prescription"
    plan_ds.add_new(Tag(0x300E, 0x0004), "DA", "20240601")  # ReviewDate
    plan_ds.add_new(Tag(0x300E, 0x0005), "TM", "120000")  # ReviewTime
    plan_ds.add_new(Tag(0x300E, 0x0008), "PN", "DR^CANARY")  # ReviewerName
    save_rt_dataset(plan_ds, ca002_in / "plan.dcm")
    deidentify_dicom_directory(ca002_in, ca002_out, registry=PseudonymRegistry(seed=2))
    out_plan = pydicom.dcmread(next(ca002_out.glob("*.dcm")))
    assert out_plan.RTPlanGeometry == "PATIENT"
    assert out_plan.PrescriptionDescription == "Standard plan prescription"
    assert Tag(0x300E, 0x0004) not in out_plan
    assert Tag(0x300E, 0x0005) not in out_plan
    assert Tag(0x300E, 0x0008) not in out_plan

    # CA-003: file_meta scrubbing, missing PS3.15 Annex E X tags, and UI remapping.
    ca003_in = tmp_path / "ca003_in"
    ca003_out = tmp_path / "ca003_out"
    ca003_in.mkdir()
    ct_ds = build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 8, 8), uid_seed=103))[0]
    orig_for = str(ct_ds.FrameOfReferenceUID)
    orig_irr = str(generate_uid(entropy_srcs=["ca003", "irr"]))
    orig_dose_ref = str(generate_uid(entropy_srcs=["ca003", "doseref"]))
    ct_ds.file_meta.SourceApplicationEntityTitle = "HOSP_WEST_CT01"
    ct_ds.file_meta.PrivateInformationCreatorUID = UID(generate_uid(entropy_srcs=["ca003", "pi"]))
    ct_ds.file_meta.PrivateInformation = b"secret"
    mod_attr = Dataset()
    mod_attr.ModifyingSystem = "HOSP_WEST_PACS"
    mod_attr.SourceOfPreviousValues = "DR_JONES_WS"
    ct_ds.add_new(Tag(0x0400, 0x0561), "SQ", DicomSequence([mod_attr]))
    ct_ds.add_new(Tag(0x0010, 0x0024), "SQ", DicomSequence([Dataset()]))
    ct_ds.add_new(Tag(0x0010, 0x2297), "PN", "RESP^PERSON")
    ct_ds.add_new(Tag(0x0010, 0x2299), "LO", "RESP_ORG")
    ct_ds.add_new(Tag(0x0012, 0x0010), "LO", "TRIAL_SPONSOR")
    ct_ds.add_new(Tag(0x0012, 0x0031), "LO", "TRIAL_SITE_NAME")
    ct_ds.add_new(Tag(0x0012, 0x0040), "LO", "TRIAL_SUBJ_99")
    ct_ds.add_new(Tag(0x0008, 0x009C), "PN", "CONSULT^PHYS")
    ct_ds.add_new(Tag(0x0008, 0x3010), "UI", orig_irr)
    ct_ds.add_new(Tag(0x300A, 0x0013), "UI", orig_dose_ref)
    ct_ds.add_new(Tag(0x3006, 0x00C2), "UI", orig_for)
    save_rt_dataset(ct_ds, ca003_in / "ct.dcm")
    deidentify_dicom_directory(ca003_in, ca003_out, registry=PseudonymRegistry(seed=3))
    out_ct3 = pydicom.dcmread(next(ca003_out.glob("*.dcm")))
    assert Tag(0x0002, 0x0016) not in out_ct3.file_meta
    assert Tag(0x0002, 0x0100) not in out_ct3.file_meta
    assert Tag(0x0002, 0x0102) not in out_ct3.file_meta
    for removed_tag in (
        Tag(0x0400, 0x0561),
        Tag(0x0010, 0x0024),
        Tag(0x0010, 0x2297),
        Tag(0x0010, 0x2299),
        Tag(0x0012, 0x0010),
        Tag(0x0012, 0x0031),
        Tag(0x0012, 0x0040),
        Tag(0x0008, 0x009C),
    ):
        assert removed_tag not in out_ct3
    assert str(out_ct3[Tag(0x0008, 0x3010)].value) != orig_irr
    assert str(out_ct3[Tag(0x300A, 0x0013)].value) != orig_dose_ref
    assert str(out_ct3[Tag(0x3006, 0x00C2)].value) == str(out_ct3.FrameOfReferenceUID)

    # CA-005 & CA-013: 113109 excludes InstitutionName/Code/Department; 113112 retains them;
    # (0012,0063) never truncates mid-code even when all 7 codes are enabled.
    ca005_in = tmp_path / "ca005_in"
    ca005_out_dev = tmp_path / "ca005_out_dev"
    ca005_out_all = tmp_path / "ca005_out_all"
    ca005_in.mkdir()
    inst_ct = build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 8, 8), uid_seed=105))[0]
    inst_ct.Manufacturer = "ScannerMaker"
    inst_ct.InstitutionName = "MEMORIAL_GENERAL_HOSPITAL"
    inst_ct.InstitutionCodeSequence = DicomSequence([Dataset()])
    inst_ct.InstitutionalDepartmentName = "DEPT_RAD"
    inst_ct.add_new(Tag(0x0011, 0x1010), "LO", "KEEP_ME")
    save_rt_dataset(inst_ct, ca005_in / "inst.dcm")

    deidentify_dicom_directory(
        ca005_in,
        ca005_out_dev,
        registry=PseudonymRegistry(seed=5),
        policy=DeidPolicy(retain_device_identity=True),
    )
    ds_dev = pydicom.dcmread(next(ca005_out_dev.glob("*.dcm")))
    assert ds_dev.Manufacturer == "ScannerMaker"
    assert Tag(0x0008, 0x0080) not in ds_dev
    assert Tag(0x0008, 0x0082) not in ds_dev
    assert Tag(0x0008, 0x1040) not in ds_dev
    assert [i.CodeValue for i in ds_dev.DeidentificationMethodCodeSequence] == ["113100", "113109"]

    deidentify_dicom_directory(
        ca005_in,
        ca005_out_all,
        registry=PseudonymRegistry(seed=5),
        policy=DeidPolicy(
            clean_descriptors=True,
            retain_modified_dates=True,
            retain_patient_characteristics=True,
            retain_device_identity=True,
            retain_safe_private=True,
            safe_private_allowlist=((0x0011, 0x1010),),
            retain_institution_identity=True,
        ),
    )
    ds_all = pydicom.dcmread(next(ca005_out_all.glob("*.dcm")))
    assert ds_all.InstitutionName == "MEMORIAL_GENERAL_HOSPITAL"
    assert ds_all.InstitutionalDepartmentName == "DEPT_RAD"
    all_codes = [i.CodeValue for i in ds_all.DeidentificationMethodCodeSequence]
    assert all_codes == ["113100", "113105", "113107", "113108", "113109", "113111", "113112"]
    method_text = " | ".join(str(x) for x in ds_all.DeidentificationMethod)
    for code in all_codes:
        assert code in method_text
    assert all(len(str(x)) <= 64 for x in ds_all.DeidentificationMethod)

    # CA-007 & CA-012: missing PatientID scoped per study; patient IDs shuffled via RNG.
    ca007_in = tmp_path / "ca007_in"
    ca007_out = tmp_path / "ca007_out"
    ca007_in.mkdir()
    s1 = build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 8, 8), uid_seed=201))[0]
    s2 = build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 8, 8), uid_seed=202))[0]
    del s1.PatientID
    del s2.PatientID
    save_rt_dataset(s1, ca007_in / "s1.dcm")
    save_rt_dataset(s2, ca007_in / "s2.dcm")
    res_ca007 = deidentify_dicom_directory(ca007_in, ca007_out, registry=PseudonymRegistry(seed=7))
    assert res_ca007.n_cases == 2
    assert any(f.code == "dicom_missing_patient_id_scoped_to_study" for f in res_ca007.findings)
    pids = {pydicom.dcmread(p).PatientID for p in ca007_out.glob("*.dcm")}
    assert pids == {"PAT_0001", "PAT_0002"}

    # Verify shuffling gives distinct order for distinct seeds across 6 patients.
    ca012_in = tmp_path / "ca012_in"
    ca012_in.mkdir()
    for idx in range(6):
        ds_p = build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 8, 8), uid_seed=300 + idx))[0]
        ds_p.PatientID = f"RAW_PAT_{idx:02d}"
        save_rt_dataset(ds_p, ca012_in / f"p{idx}.dcm")
    orders: list[tuple[str, ...]] = []
    for seed_val in (1, 42):
        reg_s = PseudonymRegistry(seed=seed_val)
        deidentify_dicom_directory(ca012_in, tmp_path / f"ca012_out_{seed_val}", registry=reg_s)
        orders.append(tuple(reg_s.pseudonym_for_patient(f"RAW_PAT_{i:02d}") for i in range(6)))
    assert orders[0] != orders[1]

    # CA-008: corrupt .dcm quarantined & empty directory never gets (0012,0062)='YES'.
    ca008_in = tmp_path / "ca008_in"
    ca008_q = tmp_path / "ca008_q"
    ca008_in.mkdir()
    (ca008_in / "corrupt.dcm").write_bytes(b"\x00" * 128 + b"DICM" + b"garbage")
    res_corrupt = deidentify_dicom_directory(
        ca008_in,
        tmp_path / "ca008_out",
        registry=PseudonymRegistry(seed=8),
        policy=DeidPolicy(pixel_phi_verified=True),
        quarantine_dir=ca008_q,
    )
    assert res_corrupt.n_files_scanned == 1
    assert res_corrupt.n_files_written == 0
    assert res_corrupt.patient_identity_removed == "NO"
    assert res_corrupt.quarantined_items[0].reason_code == "unreadable_or_corrupt_dicom"
    assert len(list(ca008_q.glob("*.dcm"))) == 1

    empty_dir = tmp_path / "ca008_empty"
    empty_dir.mkdir()
    res_empty = deidentify_dicom_directory(
        empty_dir,
        tmp_path / "ca008_empty_out",
        registry=PseudonymRegistry(seed=8),
        policy=DeidPolicy(pixel_phi_verified=True),
    )
    assert res_empty.patient_identity_removed == "NO"
    with pytest.raises(ContractViolationError, match="at least one file"):
        build_deid_receipt(
            policy=DeidPolicy(pixel_phi_verified=True),
            registry=PseudonymRegistry(seed=8),
            emitted_files={},
            patient_identity_removed="YES",
        )

    # CA-009 (part 2): Pass 2 failure cleans up newly copied quarantine files.
    ca009_in = tmp_path / "ca009_in"
    ca009_q = tmp_path / "ca009_q"
    ca009_in.mkdir()
    save_rt_dataset(
        _make_sc_dataset(modality="SC", burned_in="YES"),
        ca009_in / "sc.dcm",
    )
    save_rt_dataset(
        build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 8, 8), uid_seed=909))[0],
        ca009_in / "ct.dcm",
    )

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise ContractViolationError("simulated pass 2 failure")

    monkeypatch.setattr("pynumbra.imaging.deid._verify_scrubbed_dataset", _boom)
    with pytest.raises(ContractViolationError, match="simulated pass 2"):
        deidentify_dicom_directory(
            ca009_in,
            tmp_path / "ca009_out",
            registry=PseudonymRegistry(seed=9),
            quarantine_dir=ca009_q,
        )
    assert not ca009_q.exists() or list(ca009_q.glob("*.dcm")) == []
    monkeypatch.undo()

    # CA-004: FORBIDDEN_PHI_KEYS_LOWER reuse + camelCase tokens + DOB in shift mode.
    for col in (
        "PatientBirthDate",
        "patient_birth_date",
        "MedicalRecordNumber",
        "StudyDate",
        "StudyInstanceUID",
        "ConsultingPhysician",
    ):
        bad_csv = tmp_path / f"ca004_{col}.csv"
        bad_csv.write_text(f"mrn,{col}\nM1,1970-01-01\n", encoding="utf-8")
        for mode in ("shift", "relative"):
            with pytest.raises(ContractViolationError, match="PHI"):
                deidentify_tabular_csv(
                    bad_csv,
                    tmp_path / f"ca004_out_{col}_{mode}.csv",
                    registry=PseudonymRegistry(seed=4),
                    config=TabularDeidConfig(patient_col="mrn", date_mode=mode),
                )
    dob_shift_csv = tmp_path / "ca004_dob_shift.csv"
    dob_shift_csv.write_text("mrn,dob\nM1,1940-05-01\n", encoding="utf-8")
    with pytest.raises(ContractViolationError, match="date-of-birth"):
        deidentify_tabular_csv(
            dob_shift_csv,
            tmp_path / "ca004_dob_out.csv",
            registry=PseudonymRegistry(seed=4),
            config=TabularDeidConfig(patient_col="mrn", date_cols=("dob",), date_mode="shift"),
        )

    # CA-006: shifted follow-up date equal to raw study_date in same row succeeds.
    ca006_csv = tmp_path / "ca006.csv"
    ca006_csv.write_text(
        "mrn,study_date,followup_date\nM1,2024-06-15,2024-07-15\n", encoding="utf-8"
    )
    ca006_out = tmp_path / "ca006_out.csv"
    probe_reg = PseudonymRegistry(date_shift_min_days=-30, date_shift_max_days=-30, seed=12)
    deidentify_tabular_csv(
        ca006_csv,
        ca006_out,
        registry=probe_reg,
        config=TabularDeidConfig(
            patient_col="mrn",
            date_cols=("study_date", "followup_date"),
            date_mode="shift",
        ),
    )
    with ca006_out.open("r", encoding="utf-8", newline="") as handle:
        ca006_row = next(csv.DictReader(handle))
    assert ca006_row["study_date"] == "2024-05-16"
    assert ca006_row["followup_date"] == "2024-06-15"

    # CA-011: encrypted vault envelope validation rejects bad version/kdf/cipher/params.
    fake_mods = _make_fake_cryptography_modules()
    real_import = __import__("importlib").import_module

    def _fake_crypto(name: str, package: str | None = None) -> Any:
        if name in fake_mods:
            return fake_mods[name]
        return real_import(name, package)

    monkeypatch.setattr("importlib.import_module", _fake_crypto)
    base_env = {
        "format": "pynumbra.deid_vault.encrypted",
        "version": 1,
        "kdf": "scrypt",
        "cipher": "AES-256-GCM",
        "kdf_params": {"n": 16384, "r": 8, "p": 1, "length": 32},
        "salt_b64": base64.b64encode(b"\x01" * 16).decode("ascii"),
        "nonce_b64": base64.b64encode(b"\x02" * 12).decode("ascii"),
        "ciphertext_b64": base64.b64encode(b"\x03" * 24).decode("ascii"),
    }
    for bad_patch, match_msg in (
        ({"version": 99}, "version"),
        ({"kdf": "pbkdf2"}, "KDF"),
        ({"cipher": "CHACHA20"}, "cipher"),
        ({"kdf_params": {"n": 1000, "r": 8, "p": 1, "length": 32}}, "power of 2"),
        ({"kdf_params": {"n": 16384, "r": 0, "p": 1, "length": 32}}, "kdf_params.r"),
        ({"kdf_params": {"n": 16384, "r": 8, "p": 99, "length": 32}}, "kdf_params.p"),
        ({"kdf_params": {"n": 16384, "r": 8, "p": 1, "length": 16}}, "kdf_params.length"),
    ):
        env = {**base_env, **bad_patch}
        p_env = tmp_path / f"bad_env_{match_msg.replace(' ', '_')}.json"
        p_env.write_text(json.dumps(env), encoding="utf-8")
        with pytest.raises(InputError, match=match_msg):
            PseudonymRegistry.load_vault(p_env, passphrase="pw")


def test_ca015_relative_mode_rejects_dob_in_date_cols(tmp_path: Path) -> None:
    """DOB-like date columns are rejected under 'relative' as under 'shift' (CA-015)."""
    csv_path = tmp_path / "ca015.csv"
    csv_path.write_text(
        "mrn,dob,study_date\nM1,1930-05-01,2024-06-15\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "ca015_out.csv"
    with pytest.raises(ContractViolationError, match="date-of-birth") as excinfo:
        deidentify_tabular_csv(
            csv_path,
            out_path,
            registry=PseudonymRegistry(seed=15),
            config=TabularDeidConfig(
                patient_col="mrn",
                date_cols=("dob", "study_date"),
                date_mode="relative",
                index_date_col="study_date",
            ),
        )
    message = str(excinfo.value)
    assert "relative" in message
    assert "age_col" in message
    assert "drop_cols" in message
    assert not out_path.exists()

    # Dropping the DOB column (or using age_col) remains accepted under 'relative'.
    ok_csv = tmp_path / "ca015_ok.csv"
    ok_csv.write_text("mrn,dob,study_date\nM1,1930-05-01,2024-06-15\n", encoding="utf-8")
    ok_out = tmp_path / "ca015_ok_out.csv"
    deidentify_tabular_csv(
        ok_csv,
        ok_out,
        registry=PseudonymRegistry(seed=15),
        config=TabularDeidConfig(
            patient_col="mrn",
            drop_cols=("dob",),
            date_cols=("study_date",),
            date_mode="relative",
            index_date_col="study_date",
        ),
    )
    assert "1930" not in ok_out.read_text(encoding="utf-8")


def test_encrypted_vault_real_cryptography_roundtrip_wrong_passphrase_and_tamper(
    tmp_path: Path,
) -> None:
    """Real AES-256-GCM + scrypt vault behavior without test doubles (ADR-0031 UR-001)."""
    pytest.importorskip("cryptography")

    raw_mrn = "MRN-REAL-CRYPTO-7788"
    raw_uid = "1.2.840.10008.9.77"
    raw_accession = "ACC-REAL-5566"
    registry = PseudonymRegistry(seed=31)
    pat_pseudo = registry.pseudonym_for_patient(raw_mrn)
    offset = registry.date_offset_days(raw_mrn)
    uid_pseudo = registry.remap_uid(raw_uid)
    acc_pseudo = registry.pseudonym_for_identifier(raw_accession, scope="accession")

    passphrase = "correct horse battery staple"
    vault_path = tmp_path / "broker" / "vault.enc.json"
    saved, digest, findings = registry.save_vault(
        vault_path, vault_format="encrypted", passphrase=passphrase
    )
    assert findings == ()
    assert saved == vault_path.resolve()
    if os.name == "posix":
        assert stat.S_IMODE(saved.stat().st_mode) == 0o600

    raw_bytes = saved.read_bytes()
    assert hashlib.sha256(raw_bytes).hexdigest() == digest
    for secret in (raw_mrn, raw_uid, raw_accession):
        assert secret.encode("ascii") not in raw_bytes
    envelope = json.loads(raw_bytes.decode("utf-8"))
    assert envelope["cipher"] == "AES-256-GCM"
    assert envelope["kdf"] == "scrypt"
    assert envelope["kdf_params"]["length"] == 32
    ciphertext = base64.b64decode(envelope["ciphertext_b64"], validate=True)
    for secret in (raw_mrn, raw_uid, raw_accession):
        assert secret.encode("ascii") not in ciphertext

    # Correct passphrase round-trips the full linkage mapping.
    loaded = PseudonymRegistry.load_vault(saved, passphrase=passphrase)
    assert loaded.pseudonym_for_patient(raw_mrn) == pat_pseudo
    assert loaded.date_offset_days(raw_mrn) == offset
    assert loaded.remap_uid(raw_uid) == uid_pseudo
    assert loaded.pseudonym_for_identifier(raw_accession, scope="accession") == acc_pseudo

    # Wrong passphrase is rejected with a clean decrypt error.
    with pytest.raises(InputError, match="decrypt"):
        PseudonymRegistry.load_vault(saved, passphrase="incorrect passphrase")

    # Flipping a single ciphertext bit fails GCM authentication.
    tampered = bytearray(ciphertext)
    tampered[len(tampered) // 2] ^= 0x01
    tampered_envelope = dict(envelope)
    tampered_envelope["ciphertext_b64"] = base64.b64encode(bytes(tampered)).decode("ascii")
    tampered_path = tmp_path / "broker" / "vault.tampered.json"
    tampered_path.write_text(json.dumps(tampered_envelope), encoding="utf-8")
    with pytest.raises(InputError, match="decrypt"):
        PseudonymRegistry.load_vault(tampered_path, passphrase=passphrase)

    # Flipping a single bit of the GCM tag (last byte) also fails authentication.
    tag_tampered = bytearray(ciphertext)
    tag_tampered[-1] ^= 0x80
    tag_envelope = dict(envelope)
    tag_envelope["ciphertext_b64"] = base64.b64encode(bytes(tag_tampered)).decode("ascii")
    tag_path = tmp_path / "broker" / "vault.tagbad.json"
    tag_path.write_text(json.dumps(tag_envelope), encoding="utf-8")
    with pytest.raises(InputError, match="decrypt"):
        PseudonymRegistry.load_vault(tag_path, passphrase=passphrase)
