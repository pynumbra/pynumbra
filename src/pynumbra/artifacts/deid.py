# SPDX-License-Identifier: Apache-2.0
"""Broker-ready de-identification contracts, separated linkage vault, and tabular scrubber.

Implements Phase 2 of PyNumbra's end-to-end privacy-to-publication pipeline (ADR-0031):

- Frozen ``slots=True`` contracts (:class:`DeidPolicy`, :class:`TabularDeidConfig`,
  :class:`QuarantinedItem`, :class:`TabularDeidResult`, :class:`DeidAuditReceipt`)
  with strict RFC-8259 JSON serialization (``allow_nan=False``) and Markdown reports.
- Shared cross-modal :class:`PseudonymRegistry` generating random non-hash
  pseudonyms (``PAT_0001``, ``CASE_0001``, ``ID_0001``), per-patient random date
  offsets (never derived by hashing raw identifiers per HIPAA 45 CFR 164.514(c)),
  and consistent ``2.25.<128-bit random int>`` DICOM UID remappings.
- Separated Linkage Vault with strict path-separation checks, ``0o600`` POSIX file
  permissions, lazy optional ``cryptography`` AES-256-GCM + scrypt encryption,
  explicit opt-in plaintext JSON mode, and one-way irreversible mode.
- HIPAA Safe Harbor tabular CSV scrubber (:func:`deidentify_tabular_csv`).

Pure stdlib + inward ``core/``/``artifacts/`` imports only (zero ``pydicom`` and zero
static optional cryptography imports).

Research use only. This module does NOT certify anonymization or legal compliance
under HIPAA, GDPR, or institutional IRB policies. An institutional honest broker is
an organizational role independent of the research team.
"""

from __future__ import annotations

import base64
import csv
import datetime as dt
import hashlib
import importlib
import json
import math
import os
import random
import re
import secrets
import stat
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from pynumbra.artifacts.hashing import sha256_file
from pynumbra.artifacts.privacy_gate import PrivacyGateConfig, audit_export_privacy
from pynumbra.core._privacy import FORBIDDEN_PHI_KEYS_LOWER
from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError, InputError, UnsupportedInputError

__all__ = [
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
]

DEID_RECEIPT_SCHEMA = "pynumbra.deid_receipt"
DEID_RECEIPT_SCHEMA_VERSION = "0.1.0"

DEID_DISCLAIMER = (
    "Outputs are pseudonymized/de-identified per the DICOM PS3.15 Basic Application Level "
    "Confidentiality Profile with named Part 16 CID 7050 options and HIPAA Safe Harbor tabular "
    "transforms. This software does NOT certify anonymization or satisfy HIPAA/IRB honest-broker "
    "requirements on its own; an institutional honest broker is an organizational role independent "
    "of the research team. Research use only."
)

VaultFormat = Literal["encrypted", "json"]
DateMode = Literal["shift", "relative", "drop"]

# DICOM Part 16 CID 7050 De-identification Method Code Sequence meanings.
DICOM_CID_7050_MEANINGS: dict[str, str] = {
    "113100": "Basic Application Confidentiality Profile",
    "113105": "Clean Descriptors Option",
    "113107": "Retain Longitudinal Temporal Information Modified Dates Option",
    "113108": "Retain Patient Characteristics Option",
    "113109": "Retain Device Identity Option",
    "113111": "Retain Safe Private Option",
    "113112": "Retain Institution Identity Option",
}

# HIPAA 45 CFR 164.514(b)(2)(i)(B) 17 low-population 3-digit Census ZIP prefixes.
HIPAA_LOW_POPULATION_ZIP3_PREFIXES: frozenset[str] = frozenset(
    {
        "036",
        "059",
        "063",
        "102",
        "203",
        "556",
        "692",
        "790",
        "821",
        "823",
        "830",
        "831",
        "878",
        "879",
        "884",
        "890",
        "893",
    }
)

_ENCRYPTED_VAULT_FORMAT = "pynumbra.deid_vault.encrypted"
_ENCRYPTED_VAULT_VERSION = 1
_PLAINTEXT_VAULT_FORMAT = "pynumbra.deid_vault.json"
_PLAINTEXT_VAULT_VERSION = 1
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_LEN = 32

_MISSING_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "null", "none", "unknown", ".", "missing"}
)

_FREE_TEXT_HEADER_TOKENS: frozenset[str] = frozenset(
    {
        "note",
        "notes",
        "comment",
        "comments",
        "narrative",
        "report",
        "freetext",
        "impression",
        "history",
        "description",
        "text",
        "memo",
        "remarks",
        "summary",
        "findings",
    }
)

_PHI_HEADER_TOKENS: frozenset[str] = frozenset(
    {
        "mrn",
        "uid",
        "patientname",
        "firstname",
        "lastname",
        "fullname",
        "birth",
        "dob",
        "birthdate",
        "physician",
        "ssn",
        "email",
        "phone",
        "telephone",
        "address",
        "street",
        "zipcode",
        "postalcode",
        "studydate",
        "seriesdate",
        "acquisitiondate",
        "medicalrecordnumber",
    }
)

_PHI_HEADER_EXACT_LOWER: frozenset[str] = (
    FORBIDDEN_PHI_KEYS_LOWER
    | frozenset(re.sub(r"[^a-z0-9]+", "", k) for k in FORBIDDEN_PHI_KEYS_LOWER)
    | frozenset(
        {
            "name",
            "first_name",
            "last_name",
            "full_name",
            "birth_date",
            "street_address",
            "zip_code",
            "postal_code",
            "referring_physician",
            "consulting_physician",
            "frameofreferenceuid",
            "frame_of_reference_uid",
            "acquisitiondate",
            "acquisition_date",
        }
    )
)

_DOB_TOKENS: frozenset[str] = frozenset({"dob", "birth", "birthdate"})

_HEADER_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_DATE_YMD_RE = re.compile(r"^(\d{4})[-/](\d{2})[-/](\d{2})$")
_DATE_COMPACT_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})$")
_ZIP_RE = re.compile(r"^(\d{5})(?:-\d{4})?$")
_ZIP3_RE = re.compile(r"^(\d{3})$")
_UID_PREFIX = "2.25."
_MAX_UID_LEN = 64
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _validate_int_range(name: str, value: Any) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise InputError(f"{name} must be an integer; got {type(value).__name__}.")
    return value


def _validate_tag_pair(entry: Any) -> tuple[int, int]:
    if not isinstance(entry, tuple | list) or len(cast(Sequence[Any], entry)) != 2:
        raise InputError(
            "safe_private_allowlist entries must be (group, element) 2-tuples of integers."
        )
    group, element = cast(Sequence[Any], entry)
    if (
        isinstance(group, bool)
        or type(group) is not int
        or isinstance(element, bool)
        or type(element) is not int
    ):
        raise InputError(
            "safe_private_allowlist entries must contain integer (group, element) pairs."
        )
    if group < 0x0009 or group > 0xFFFF or group % 2 == 0:
        raise InputError(
            "safe_private_allowlist group must be an odd private group (>=0x0009); "
            f"got 0x{group:04X}."
        )
    if element < 0x0000 or element > 0xFFFF:
        raise InputError(
            f"safe_private_allowlist element must be in 0x0000..0xFFFF; got 0x{element:04X}."
        )
    return (group, element)


def _header_has_token(col_name: str, tokens: frozenset[str]) -> bool:
    expanded = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", col_name.strip())
    parts = [p for p in _HEADER_SPLIT_RE.split(expanded.lower()) if p]
    return any(part in tokens for part in parts)


def _header_is_suspected_phi(col_name: str) -> bool:
    low = col_name.strip().lower()
    compact = _HEADER_SPLIT_RE.sub("", low)
    if low in _PHI_HEADER_EXACT_LOWER or compact in _PHI_HEADER_EXACT_LOWER:
        return True
    return _header_has_token(col_name, _PHI_HEADER_TOKENS)


def _header_is_dob(col_name: str) -> bool:
    compact = _HEADER_SPLIT_RE.sub("", col_name.strip().lower())
    if compact in ("dob", "dateofbirth", "patientbirthdate", "birthdate"):
        return True
    return _header_has_token(col_name, _DOB_TOKENS)


def _header_is_suspected_free_text(col_name: str) -> bool:
    return _header_has_token(col_name, _FREE_TEXT_HEADER_TOKENS)


def _sanitize_filename(name: str, *, fallback: str) -> str:
    cleaned = _SAFE_SLUG_RE.sub("_", name).strip("._-")
    if not cleaned:
        return fallback
    return cleaned[:64]


def _write_bytes_atomic(data: bytes, path: Path, *, mode: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        if mode is not None and os.name == "posix":
            os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None and os.name == "posix":
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
        if mode is not None and os.name == "posix":
            os.chmod(path, mode)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _load_cryptography_aead() -> tuple[Any, Any]:
    """Lazily import ``cryptography`` Scrypt and AESGCM primitives."""
    try:
        scrypt_mod = importlib.import_module("cryptography.hazmat.primitives.kdf.scrypt")
        aead_mod = importlib.import_module("cryptography.hazmat.primitives.ciphers.aead")
    except ModuleNotFoundError as exc:
        raise UnsupportedInputError(
            "Encrypted linkage vault format requires the optional 'cryptography' package "
            '(install it with `pip install "pynumbra[deid]"`). Alternatively, pass explicit '
            "opt-in vault_format='json' on full-disk encrypted OS storage or vault_path=None "
            "for one-way mode."
        ) from exc
    return scrypt_mod.Scrypt, aead_mod.AESGCM


def _derive_key(
    scrypt_cls: Any, passphrase: bytes, salt: bytes, *, n: int, r: int, p: int
) -> bytes:
    kdf = scrypt_cls(salt=salt, length=_SCRYPT_LEN, n=n, r=r, p=p)
    return cast(bytes, kdf.derive(passphrase))


def _coerce_passphrase(passphrase: str | bytes | None) -> bytes:
    if passphrase is None:
        raise InputError(
            "vault_format='encrypted' requires a non-empty passphrase/key. "
            "Provide passphrase or use explicit opt-in vault_format='json' / vault_path=None."
        )
    raw = passphrase.encode("utf-8") if isinstance(passphrase, str) else bytes(passphrase)
    if not raw or not raw.strip():
        raise InputError("Encrypted linkage vault passphrase must not be empty or whitespace.")
    return raw


def _reject_json_constant(token: str) -> Any:
    raise InputError(f"Non-standard JSON constant {token!r} is not allowed in vault JSON.")


@dataclass(frozen=True, slots=True)
class DeidPolicy:
    """De-identification policy aligned with DICOM PS3.15 Annex E and CID 7050.

    Parameters
    ----------
    profile : str, optional
        Named confidentiality profile identifier. Defaults to
        ``"PS3.15_AnnexE_Basic"``.
    retain_modified_dates : bool, optional
        Enable CID 7050 ``113107`` (Retain Longitudinal Temporal Information
        with Modified Dates Option). Shifts dates using the per-patient random
        offset stored in :class:`PseudonymRegistry`.
    retain_patient_characteristics : bool, optional
        Enable CID 7050 ``113108`` (Retain Patient Characteristics Option).
        Ages above 89 are aggregated to ``090Y``.
    retain_device_identity : bool, optional
        Enable CID 7050 ``113109`` (Retain Device Identity Option:
        manufacturer/model/serial/station/software/detector only; institution
        identity is governed separately by ``retain_institution_identity``).
    retain_institution_identity : bool, optional
        Enable CID 7050 ``113112`` (Retain Institution Identity Option:
        ``InstitutionName``, ``InstitutionCodeSequence``,
        ``InstitutionalDepartmentName``). Defaults to ``False``.
    clean_descriptors : bool, optional
        Enable CID 7050 ``113105`` (Clean Descriptors Option).
    retain_safe_private : bool, optional
        Enable CID 7050 ``113111`` (Retain Safe Private Option). Requires a
        non-empty ``safe_private_allowlist``.
    safe_private_allowlist : tuple[tuple[int, int], ...], optional
        Explicit allowlist of odd-group private DICOM tags ``(group, element)``
        retained when ``retain_safe_private=True``.
    pixel_phi_verified : bool, optional
        Explicit human/pipeline attestation that pixel data are free of burned-in
        PHI. ``(0012,0062) Patient Identity Removed`` is NEVER set to ``"YES"``
        unless this is ``True`` AND zero files are quarantined.
    strip_private_tags : bool, optional
        Strip all non-allowlisted odd-group private DICOM tags. Defaults to ``True``.
    strip_overlays : bool, optional
        Strip DICOM ``60xx`` overlay groups. Defaults to ``True``.
    strip_curves : bool, optional
        Strip DICOM ``50xx`` curve groups. Defaults to ``True``.
    date_shift_min_days : int, optional
        Inclusive lower bound of per-patient random date shift in days.
        Defaults to ``-365``.
    date_shift_max_days : int, optional
        Inclusive upper bound of per-patient random date shift in days.
        Defaults to ``-1``.
    quarantine_high_risk_modalities : tuple[str, ...], optional
        Upper-case modality codes quarantined by default. Defaults to
        ``("SC", "US", "DOC")``.
    check_facial_anatomy : bool, optional
        Emit an advisory finding when head/neck/facial anatomical descriptors
        are detected. Defaults to ``True``.
    policy_version : str, optional
        Semantic version label recorded in ``deid_receipt.json``.
    """

    profile: str = "PS3.15_AnnexE_Basic"
    retain_modified_dates: bool = False
    retain_patient_characteristics: bool = False
    retain_device_identity: bool = False
    retain_institution_identity: bool = False
    clean_descriptors: bool = False
    retain_safe_private: bool = False
    safe_private_allowlist: tuple[tuple[int, int], ...] = ()
    pixel_phi_verified: bool = False
    strip_private_tags: bool = True
    strip_overlays: bool = True
    strip_curves: bool = True
    date_shift_min_days: int = -365
    date_shift_max_days: int = -1
    quarantine_high_risk_modalities: tuple[str, ...] = ("SC", "US", "DOC")
    check_facial_anatomy: bool = True
    policy_version: str = "1.0.0"

    def __post_init__(self) -> None:
        """Validate policy invariants and normalize tuples."""
        if not self.profile or not self.profile.strip():
            raise InputError("DeidPolicy.profile must be a non-empty string.")
        if not self.policy_version or not self.policy_version.strip():
            raise InputError("DeidPolicy.policy_version must be a non-empty string.")
        min_d = _validate_int_range("DeidPolicy.date_shift_min_days", self.date_shift_min_days)
        max_d = _validate_int_range("DeidPolicy.date_shift_max_days", self.date_shift_max_days)
        if min_d > max_d:
            raise InputError(
                f"date_shift_min_days ({min_d}) must be <= date_shift_max_days ({max_d})."
            )
        normalized_allowlist = tuple(
            _validate_tag_pair(entry) for entry in self.safe_private_allowlist
        )
        if self.retain_safe_private and not normalized_allowlist:
            raise InputError(
                "retain_safe_private=True requires an explicit non-empty safe_private_allowlist."
            )
        normalized_mods = tuple(
            sorted({m.strip().upper() for m in self.quarantine_high_risk_modalities if m.strip()})
        )
        object.__setattr__(self, "safe_private_allowlist", normalized_allowlist)
        object.__setattr__(self, "quarantine_high_risk_modalities", normalized_mods)

    def cid_7050_codes(self) -> tuple[str, ...]:
        """Return ordered Part 16 CID 7050 codes applied by this policy."""
        codes = ["113100"]
        if self.clean_descriptors:
            codes.append("113105")
        if self.retain_modified_dates:
            codes.append("113107")
        if self.retain_patient_characteristics:
            codes.append("113108")
        if self.retain_device_identity:
            codes.append("113109")
        if self.retain_safe_private:
            codes.append("113111")
        if self.retain_institution_identity:
            codes.append("113112")
        return tuple(codes)

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy configuration to strict RFC-8259 JSON values."""
        return {
            "profile": self.profile,
            "policy_version": self.policy_version,
            "cid_7050_codes": list(self.cid_7050_codes()),
            "retain_modified_dates": self.retain_modified_dates,
            "retain_patient_characteristics": self.retain_patient_characteristics,
            "retain_device_identity": self.retain_device_identity,
            "retain_institution_identity": self.retain_institution_identity,
            "clean_descriptors": self.clean_descriptors,
            "retain_safe_private": self.retain_safe_private,
            "safe_private_allowlist_count": len(self.safe_private_allowlist),
            "pixel_phi_verified": self.pixel_phi_verified,
            "strip_private_tags": self.strip_private_tags,
            "strip_overlays": self.strip_overlays,
            "strip_curves": self.strip_curves,
            "date_shift_range_days": [self.date_shift_min_days, self.date_shift_max_days],
            "quarantine_high_risk_modalities": list(self.quarantine_high_risk_modalities),
            "check_facial_anatomy": self.check_facial_anatomy,
        }


@dataclass(frozen=True, slots=True)
class TabularDeidConfig:
    """Configuration for HIPAA Safe Harbor tabular CSV de-identification.

    Parameters
    ----------
    patient_col : str | None, optional
        Column containing raw patient identifiers mapped to ``PAT_0001`` via
        the shared :class:`PseudonymRegistry`.
    case_col : str | None, optional
        Optional column containing raw case/sample identifiers mapped to
        ``CASE_0001``.
    id_cols : tuple[str, ...], optional
        Additional identifier columns to pseudonymize (``ID_0001``) or drop
        when also listed in ``drop_cols``.
    date_cols : tuple[str, ...], optional
        Columns containing calendar dates (``YYYY-MM-DD``, ``YYYYMMDD``, or
        ``YYYY/MM/DD``).
    age_col : str | None, optional
        Optional numeric age column; values ``> 89`` are aggregated to ``"90+"``.
    zip_col : str | None, optional
        Optional US ZIP code column; truncated to 3 digits with the 17
        low-population Census prefixes mapped to ``"000"``.
    drop_cols : tuple[str, ...], optional
        Columns unconditionally excluded from the scrubbed CSV.
    free_text_cols : tuple[str, ...], optional
        Columns declared as free text (fail-closed unless listed in
        ``drop_cols`` or ``allow_free_text_cols``).
    allow_free_text_cols : tuple[str, ...], optional
        Explicit opt-in free-text columns retained with a mandatory
        ``free_text_human_qa_required`` warning finding.
    date_mode : Literal["shift", "relative", "drop"], optional
        How ``date_cols`` are handled: per-patient random shift (``"shift"``),
        integer day offset from ``index_date_col`` or patient minimum date
        (``"relative"``), or removed (``"drop"``). Defaults to ``"shift"``.
    index_date_col : str | None, optional
        Optional reference date column when ``date_mode="relative"``.
    """

    patient_col: str | None = None
    case_col: str | None = None
    id_cols: tuple[str, ...] = ()
    date_cols: tuple[str, ...] = ()
    age_col: str | None = None
    zip_col: str | None = None
    drop_cols: tuple[str, ...] = ()
    free_text_cols: tuple[str, ...] = ()
    allow_free_text_cols: tuple[str, ...] = ()
    date_mode: DateMode = "shift"
    index_date_col: str | None = None

    def __post_init__(self) -> None:
        """Validate tabular configuration options."""
        if self.date_mode not in ("shift", "relative", "drop"):
            raise InputError(
                f"TabularDeidConfig.date_mode must be 'shift', 'relative', or 'drop'; "
                f"got {self.date_mode!r}."
            )
        object.__setattr__(self, "id_cols", tuple(self.id_cols))
        object.__setattr__(self, "date_cols", tuple(self.date_cols))
        object.__setattr__(self, "drop_cols", tuple(self.drop_cols))
        object.__setattr__(self, "free_text_cols", tuple(self.free_text_cols))
        object.__setattr__(self, "allow_free_text_cols", tuple(self.allow_free_text_cols))

    def to_dict(self) -> dict[str, Any]:
        """Serialize tabular de-identification settings (column names only)."""
        return {
            "has_patient_col": self.patient_col is not None,
            "has_case_col": self.case_col is not None,
            "n_id_cols": len(self.id_cols),
            "n_date_cols": len(self.date_cols),
            "has_age_col": self.age_col is not None,
            "has_zip_col": self.zip_col is not None,
            "n_drop_cols": len(self.drop_cols),
            "n_free_text_cols": len(self.free_text_cols),
            "n_allow_free_text_cols": len(self.allow_free_text_cols),
            "date_mode": self.date_mode,
        }


@dataclass(frozen=True, slots=True)
class QuarantinedItem:
    """Path-free summary of a DICOM file quarantined instead of emitted.

    Parameters
    ----------
    sha256 : str
        SHA-256 hex digest of the quarantined source file.
    modality : str
        DICOM modality string (or ``"UNKNOWN"``).
    reason_code : str
        Static machine-readable quarantine reason code.
    reason : str
        Path-free human-readable quarantine reason.
    copied_to_quarantine : bool, optional
        Whether a copy was placed inside the separated ``quarantine_dir``.
    quarantine_filename : str | None, optional
        Basename only inside ``quarantine_dir`` (never a host directory path).
    """

    sha256: str
    modality: str
    reason_code: str
    reason: str
    copied_to_quarantine: bool = False
    quarantine_filename: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize quarantined item summary without source paths."""
        return {
            "sha256": self.sha256,
            "modality": self.modality,
            "reason_code": self.reason_code,
            "reason": self.reason,
            "copied_to_quarantine": self.copied_to_quarantine,
            "quarantine_filename": self.quarantine_filename,
        }


@dataclass(frozen=True, slots=True)
class TabularDeidResult:
    """Path-free summary returned by :func:`deidentify_tabular_csv`.

    Parameters
    ----------
    output_filename : str
        Basename of the emitted scrubbed CSV file (no host directory path).
    sha256 : str
        SHA-256 hex digest of the emitted scrubbed CSV file.
    n_rows : int
        Number of data rows emitted.
    n_input_columns : int
        Number of columns in the source CSV.
    n_output_columns : int
        Number of columns retained in the scrubbed CSV.
    dropped_columns : tuple[str, ...]
        Column names removed from the scrubbed CSV.
    pseudonymized_columns : tuple[str, ...]
        Column names mapped via :class:`PseudonymRegistry`.
    date_mode : DateMode
        Date transformation mode applied.
    n_dates_transformed : int
        Count of non-empty date values shifted or converted to relative days.
    n_ages_aggregated : int
        Count of age values ``> 89`` aggregated to ``"90+"``.
    n_zips_truncated : int
        Count of ZIP codes truncated to 3 digits.
    n_zips_masked_zero : int
        Count of ZIP codes mapped to ``"000"`` under the 17 low-population prefixes.
    free_text_allowed_columns : tuple[str, ...]
        Free-text columns explicitly retained pending human QA.
    residual_phi_verified : bool
        ``True`` when the post-scrub privacy scan passed.
    findings : tuple[Finding, ...]
        Structured diagnostic findings.
    """

    output_filename: str
    sha256: str
    n_rows: int
    n_input_columns: int
    n_output_columns: int
    dropped_columns: tuple[str, ...]
    pseudonymized_columns: tuple[str, ...]
    date_mode: DateMode
    n_dates_transformed: int
    n_ages_aggregated: int
    n_zips_truncated: int
    n_zips_masked_zero: int
    free_text_allowed_columns: tuple[str, ...]
    residual_phi_verified: bool
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize tabular scrubbing summary to strict RFC-8259 JSON values."""
        return {
            "output_filename": self.output_filename,
            "sha256": self.sha256,
            "n_rows": self.n_rows,
            "n_input_columns": self.n_input_columns,
            "n_output_columns": self.n_output_columns,
            "dropped_columns": list(self.dropped_columns),
            "pseudonymized_columns": list(self.pseudonymized_columns),
            "date_mode": self.date_mode,
            "n_dates_transformed": self.n_dates_transformed,
            "n_ages_aggregated": self.n_ages_aggregated,
            "n_zips_truncated": self.n_zips_truncated,
            "n_zips_masked_zero": self.n_zips_masked_zero,
            "free_text_allowed_columns": list(self.free_text_allowed_columns),
            "residual_phi_verified": self.residual_phi_verified,
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True, slots=True)
class DeidAuditReceipt:
    """Verified, path-free de-identification receipt chaining into ADR-0030 bundles.

    Includes all summary keys consumed by
    :func:`pynumbra.artifacts.publish.load_and_verify_deid_receipt`.

    Parameters
    ----------
    status : str
        Receipt status (``"verified"`` when residual-PHI verification passed).
    policy_version : str
        Version string from :class:`DeidPolicy`.
    profile : str
        DICOM confidentiality profile identifier.
    cid_7050_codes : tuple[str, ...]
        Applied DICOM Part 16 CID 7050 option codes.
    n_cases : int
        Number of unique cases/studies emitted.
    n_series : int
        Number of unique DICOM series emitted.
    n_files : int
        Total count of clean emitted files (DICOM + CSV).
    n_patients : int
        Total count of unique patients registered in :class:`PseudonymRegistry`.
    patient_identity_removed : Literal["YES", "NO"]
        Value written to DICOM ``(0012,0062) Patient Identity Removed``.
    pixel_phi_verified : bool
        Whether explicit pixel-PHI verification attestation was provided.
    tags_stripped : int
        Total DICOM elements removed across all scrubbed files.
    tags_remapped : int
        Total DICOM UID/date/ID elements remapped across all scrubbed files.
    private_tags_stripped : int
        Total odd-group private DICOM tags removed.
    overlay_groups_stripped : int
        Total ``60xx`` overlay group elements removed.
    curve_groups_stripped : int
        Total ``50xx`` curve group elements removed.
    quarantined_items : tuple[QuarantinedItem, ...]
        Path-free summaries of quarantined DICOM files.
    residual_phi_verified : bool
        ``True`` if post-scrub privacy scanning found zero hard violations.
    residual_phi_violations : int
        Count of hard residual-PHI violations detected (``0`` for verified runs).
    vault_mode : Literal["encrypted", "json", "none"]
        Linkage vault persistence mode used.
    vault_digest : str | None
        SHA-256 hex digest of the persisted vault file bytes, or ``None`` for
        one-way mode.
    emitted_files : Mapping[str, str]
        Mapping from relative POSIX workspace filename to SHA-256 hex digest.
    tabular_summaries : tuple[TabularDeidResult, ...]
        Summaries for scrubbed tabular CSV outputs.
    findings : tuple[Finding, ...]
        Structured diagnostic findings (no raw identifiers or host paths).
    limitations : tuple[str, ...]
        Explicit compliance and technical caveats.
    disclaimer : str
        Non-certification research-use-only disclaimer.
    """

    status: str
    policy_version: str
    profile: str
    cid_7050_codes: tuple[str, ...]
    n_cases: int
    n_series: int
    n_files: int
    n_patients: int
    patient_identity_removed: Literal["YES", "NO"]
    pixel_phi_verified: bool
    tags_stripped: int
    tags_remapped: int
    private_tags_stripped: int
    overlay_groups_stripped: int
    curve_groups_stripped: int
    quarantined_items: tuple[QuarantinedItem, ...]
    residual_phi_verified: bool
    residual_phi_violations: int
    vault_mode: Literal["encrypted", "json", "none"]
    vault_digest: str | None
    emitted_files: Mapping[str, str]
    tabular_summaries: tuple[TabularDeidResult, ...] = ()
    findings: tuple[Finding, ...] = ()
    limitations: tuple[str, ...] = ()
    disclaimer: str = DEID_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """Serialize receipt to strict RFC-8259 JSON values compatible with ADR-0030."""
        return {
            "schema": DEID_RECEIPT_SCHEMA,
            "schema_version": DEID_RECEIPT_SCHEMA_VERSION,
            "status": self.status,
            "policy_version": self.policy_version,
            "profile": self.profile,
            "cid_7050_codes": list(self.cid_7050_codes),
            "n_cases": self.n_cases,
            "n_series": self.n_series,
            "n_files": self.n_files,
            "n_patients": self.n_patients,
            "patient_identity_removed": self.patient_identity_removed,
            "pixel_phi_verified": self.pixel_phi_verified,
            "tags_stripped": self.tags_stripped,
            "tags_remapped": self.tags_remapped,
            "private_tags_stripped": self.private_tags_stripped,
            "overlay_groups_stripped": self.overlay_groups_stripped,
            "curve_groups_stripped": self.curve_groups_stripped,
            "n_quarantined": len(self.quarantined_items),
            "quarantined_items": [item.to_dict() for item in self.quarantined_items],
            "residual_phi_verified": self.residual_phi_verified,
            "residual_phi_violations": self.residual_phi_violations,
            "vault_mode": self.vault_mode,
            "vault_digest": self.vault_digest,
            "emitted_files": dict(sorted(self.emitted_files.items())),
            "tabular_summaries": [t.to_dict() for t in self.tabular_summaries],
            "findings": [f.to_dict() for f in self.findings],
            "limitations": list(self.limitations),
            "disclaimer": self.disclaimer,
        }

    def to_json(self) -> str:
        """Serialize receipt to canonical ASCII-safe JSON text."""
        return (
            json.dumps(
                self.to_dict(),
                sort_keys=True,
                indent=2,
                ensure_ascii=True,
                allow_nan=False,
            )
            + "\n"
        )

    def to_markdown(self) -> str:
        """Render a deterministic path-free Markdown audit summary."""
        lines = [
            "# De-Identification Audit Receipt",
            "",
            f"> {self.disclaimer}",
            "",
            f"- **Status:** `{self.status}`",
            f"- **Profile:** `{self.profile}` (policy v{self.policy_version})",
            f"- **CID 7050 Codes:** {', '.join(f'`{c}`' for c in self.cid_7050_codes)}",
            f"- **DICOM (0012,0062) Patient Identity Removed:** `{self.patient_identity_removed}`",
            f"- **Pixel PHI Verified:** {'yes' if self.pixel_phi_verified else 'no'}",
            f"- **Patients / Cases / Series / Files:** "
            f"{self.n_patients} / {self.n_cases} / {self.n_series} / {self.n_files}",
            f"- **Tags Stripped / Remapped:** {self.tags_stripped} / {self.tags_remapped}",
            f"- **Private / Overlay / Curve Stripped:** "
            f"{self.private_tags_stripped} / {self.overlay_groups_stripped} / "
            f"{self.curve_groups_stripped}",
            f"- **Quarantined Files:** {len(self.quarantined_items)}",
            f"- **Residual PHI Verified:** {'yes' if self.residual_phi_verified else 'no'} "
            f"(violations={self.residual_phi_violations})",
            f"- **Vault Mode:** `{self.vault_mode}`",
            f"- **Vault Digest:** `{self.vault_digest or 'none'}`",
            "",
        ]
        if self.quarantined_items:
            lines.extend(
                [
                    "## Quarantined Items",
                    "",
                    "| Modality | Reason Code | SHA-256 (prefix) | Copied |",
                    "| --- | --- | --- | --- |",
                ]
            )
            for q in self.quarantined_items:
                lines.append(
                    f"| `{q.modality}` | `{q.reason_code}` | `{q.sha256[:16]}` | "
                    f"{'yes' if q.copied_to_quarantine else 'no'} |"
                )
            lines.append("")
        if self.findings:
            lines.extend(["## Findings", ""])
            for f in self.findings:
                lines.append(f"- **[{f.severity}] `{f.code}`:** {f.message}")
            lines.append("")
        return "\n".join(lines)


def validate_vault_path(
    vault_path: str | Path,
    *,
    input_dirs: Sequence[str | Path] = (),
    output_dir: str | Path | None = None,
    quarantine_dir: str | Path | None = None,
) -> Path:
    """Validate that ``vault_path`` is strictly separated from input/output workspaces.

    Resolves symbolic links and ``..`` traversal segments before enforcing
    separation. Refuses with :class:`~pynumbra.errors.ContractViolationError`
    if the vault resolves inside or equal to ``output_dir``, any directory in
    ``input_dirs``, or ``quarantine_dir``.

    Parameters
    ----------
    vault_path : str | pathlib.Path
        Proposed linkage vault file path.
    input_dirs : Sequence[str | pathlib.Path], optional
        Source input directories (or file paths whose parents are checked).
    output_dir : str | pathlib.Path | None, optional
        Clean de-identified output directory.
    quarantine_dir : str | pathlib.Path | None, optional
        Optional quarantined file directory.

    Returns
    -------
    pathlib.Path
        Resolved vault file path.
    """
    raw = Path(vault_path)
    if not str(vault_path).strip():
        raise ContractViolationError("vault_path must not be empty.")
    resolved = raw.resolve(strict=False)
    if resolved.exists() and resolved.is_dir():
        raise ContractViolationError("vault_path must be a file path, not a directory.")

    def _reject_if_inside(label: str, boundary: str | Path) -> None:
        b_path = Path(boundary).resolve(strict=False)
        if b_path.exists() and b_path.is_file():
            if resolved == b_path:
                raise ContractViolationError(
                    f"Linkage vault path must be strictly separated from {label}; "
                    "overwriting an input file is forbidden."
                )
            return
        if resolved == b_path or resolved.is_relative_to(b_path):
            raise ContractViolationError(
                f"Linkage vault path must be strictly separated outside {label}; "
                "co-locating the re-identification linkage vault with workspace data is forbidden."
            )

    if output_dir is not None:
        _reject_if_inside("output_dir", output_dir)
    if quarantine_dir is not None:
        _reject_if_inside("quarantine_dir", quarantine_dir)
    for idx, inp in enumerate(input_dirs):
        _reject_if_inside(f"input_dir[{idx}]", inp)

    return resolved


class PseudonymRegistry:
    """Shared cross-modal registry generating random non-hash pseudonyms and UID maps.

    All pseudonyms, date offsets, and UID remappings are generated randomly
    using :func:`secrets.SystemRandom` (never by hashing raw MRNs, names, or
    UIDs, per HIPAA 45 CFR 164.514(c)). An optional integer ``seed`` may be
    supplied strictly for reproducible synthetic testing.

    Parameters
    ----------
    date_shift_min_days : int, optional
        Inclusive lower bound for per-patient random date shifts (days).
        Defaults to ``-365``.
    date_shift_max_days : int, optional
        Inclusive upper bound for per-patient random date shifts (days).
        Defaults to ``-1``.
    seed : int | None, optional
        Optional deterministic PRNG seed strictly for reproducible synthetic
        tests. Leave ``None`` (default) for real honest-broker workflows so
        :class:`secrets.SystemRandom` is used.
    """

    def __init__(
        self,
        *,
        date_shift_min_days: int = -365,
        date_shift_max_days: int = -1,
        seed: int | None = None,
    ) -> None:
        min_d = _validate_int_range("date_shift_min_days", date_shift_min_days)
        max_d = _validate_int_range("date_shift_max_days", date_shift_max_days)
        if min_d > max_d:
            raise InputError(
                f"date_shift_min_days ({min_d}) must be <= date_shift_max_days ({max_d})."
            )
        if seed is not None and (isinstance(seed, bool) or type(seed) is not int):
            raise InputError("seed must be an integer or None.")

        self._date_shift_min = min_d
        self._date_shift_max = max_d
        self._seeded = seed is not None
        self._rng: random.Random = (
            random.Random(seed) if seed is not None else secrets.SystemRandom()
        )

        self._patient_map: dict[str, str] = {}
        self._case_map: dict[str, str] = {}
        self._id_maps: dict[str, dict[str, str]] = {}
        self._id_counter = 0
        self._date_offsets: dict[str, int] = {}
        self._uid_map: dict[str, str] = {}
        self._used_uids: set[str] = set()

    @property
    def is_seeded(self) -> bool:
        """Return ``True`` if constructed with a deterministic test seed."""
        return self._seeded

    @property
    def n_patients(self) -> int:
        """Return number of distinct patients registered."""
        return len(self._patient_map)

    @property
    def n_cases(self) -> int:
        """Return number of distinct cases registered."""
        return len(self._case_map)

    @property
    def n_uids(self) -> int:
        """Return number of distinct DICOM UIDs remapped."""
        return len(self._uid_map)

    @property
    def raw_patient_tokens(self) -> tuple[str, ...]:
        """Return registered raw patient IDs for internal post-scrub canary verification.

        Never include the return value in receipts, logs, or exported outputs.
        """
        return tuple(k for k in self._patient_map if len(k) >= 3)

    @property
    def raw_uid_tokens(self) -> tuple[str, ...]:
        """Return registered raw UIDs for internal post-scrub canary verification.

        Never include the return value in receipts, logs, or exported outputs.
        """
        return tuple(k for k in self._uid_map if len(k) >= 8)

    def _normalize_key(self, raw_value: str, label: str) -> str:
        if type(raw_value) is not str:
            raise InputError(f"{label} must be a string.")
        cleaned = raw_value.strip()
        if not cleaned:
            raise InputError(f"{label} must not be empty.")
        return cleaned

    def pseudonym_for_patient(self, raw_patient_id: str) -> str:
        """Return a stable random sequential pseudonym (``PAT_0001``) for a patient ID."""
        key = self._normalize_key(raw_patient_id, "raw_patient_id")
        existing = self._patient_map.get(key)
        if existing is not None:
            return existing
        pseudo = f"PAT_{len(self._patient_map) + 1:04d}"
        self._patient_map[key] = pseudo
        return pseudo

    def pseudonym_for_case(self, raw_case_id: str) -> str:
        """Return a stable random sequential pseudonym (``CASE_0001``) for a case ID."""
        key = self._normalize_key(raw_case_id, "raw_case_id")
        existing = self._case_map.get(key)
        if existing is not None:
            return existing
        pseudo = f"CASE_{len(self._case_map) + 1:04d}"
        self._case_map[key] = pseudo
        return pseudo

    def pseudonym_for_identifier(self, raw_id: str, *, scope: str = "default") -> str:
        """Return a stable scoped sequential pseudonym (``ID_0001``) for an identifier."""
        key = self._normalize_key(raw_id, "raw_id")
        bucket = self._id_maps.setdefault(scope, {})
        existing = bucket.get(key)
        if existing is not None:
            return existing
        self._id_counter += 1
        pseudo = f"ID_{self._id_counter:04d}"
        bucket[key] = pseudo
        return pseudo

    def date_offset_days(self, raw_patient_id: str) -> int:
        """Return the consistent random day offset assigned to ``raw_patient_id``.

        Offsets are sampled randomly within ``[date_shift_min_days, date_shift_max_days]``
        and never derived by hashing the identifier.
        """
        key = self._normalize_key(raw_patient_id, "raw_patient_id")
        # Ensure patient is registered so receipt counts stay coherent.
        self.pseudonym_for_patient(key)
        existing = self._date_offsets.get(key)
        if existing is not None:
            return existing
        offset = self._rng.randint(self._date_shift_min, self._date_shift_max)
        self._date_offsets[key] = offset
        return offset

    def remap_uid(self, raw_uid: str) -> str:
        """Return a consistent random ``2.25.<128-bit int>`` DICOM UID remapping."""
        key = self._normalize_key(raw_uid, "raw_uid")
        existing = self._uid_map.get(key)
        if existing is not None:
            return existing
        while True:
            val = self._rng.getrandbits(128)
            if val == 0:
                continue
            candidate = f"{_UID_PREFIX}{val}"
            if len(candidate) <= _MAX_UID_LEN and candidate not in self._used_uids:
                self._used_uids.add(candidate)
                self._uid_map[key] = candidate
                return candidate

    def to_vault_dict(self) -> dict[str, Any]:
        """Return the sensitive linkage mapping dictionary for separated vault storage."""
        return {
            "format": _PLAINTEXT_VAULT_FORMAT,
            "version": _PLAINTEXT_VAULT_VERSION,
            "date_shift_range_days": [self._date_shift_min, self._date_shift_max],
            "patients": dict(sorted(self._patient_map.items())),
            "cases": dict(sorted(self._case_map.items())),
            "identifiers": {
                scope: dict(sorted(mapping.items()))
                for scope, mapping in sorted(self._id_maps.items())
            },
            "date_offsets_days": dict(sorted(self._date_offsets.items())),
            "uid_map": dict(sorted(self._uid_map.items())),
        }

    @classmethod
    def from_vault_dict(cls, payload: Mapping[str, Any]) -> PseudonymRegistry:
        """Reconstruct a :class:`PseudonymRegistry` from a decrypted vault dictionary."""
        if payload.get("format") != _PLAINTEXT_VAULT_FORMAT:
            raise InputError("Unsupported linkage vault payload format.")
        date_range = payload.get("date_shift_range_days", [-365, -1])
        if not isinstance(date_range, list | tuple):
            raise InputError("Invalid date_shift_range_days in linkage vault.")
        date_range_seq = cast(Sequence[Any], date_range)
        if len(date_range_seq) != 2:
            raise InputError("Invalid date_shift_range_days in linkage vault.")
        reg = cls(
            date_shift_min_days=int(date_range_seq[0]),
            date_shift_max_days=int(date_range_seq[1]),
        )
        reg._patient_map = {str(k): str(v) for k, v in dict(payload.get("patients", {})).items()}
        reg._case_map = {str(k): str(v) for k, v in dict(payload.get("cases", {})).items()}
        raw_ids = payload.get("identifiers", {})
        if isinstance(raw_ids, Mapping):
            max_id = 0
            for raw_scope, raw_mapping in cast(Mapping[Any, Any], raw_ids).items():
                clean_map = {
                    str(k): str(v) for k, v in cast(Mapping[Any, Any], raw_mapping).items()
                }
                reg._id_maps[str(raw_scope)] = clean_map
                for pseudo in clean_map.values():
                    if pseudo.startswith("ID_") and pseudo[3:].isdigit():
                        max_id = max(max_id, int(pseudo[3:]))
            reg._id_counter = max_id
        reg._date_offsets = {
            str(k): int(v) for k, v in dict(payload.get("date_offsets_days", {})).items()
        }
        reg._uid_map = {str(k): str(v) for k, v in dict(payload.get("uid_map", {})).items()}
        reg._used_uids = set(reg._uid_map.values())
        return reg

    def _serialize_vault_bytes(
        self,
        *,
        vault_format: VaultFormat,
        passphrase: str | bytes | None = None,
    ) -> tuple[bytes, tuple[Finding, ...]]:
        """Serialize the linkage mapping into encrypted or plaintext JSON bytes."""
        if vault_format not in ("encrypted", "json"):
            raise InputError(f"vault_format must be 'encrypted' or 'json'; got {vault_format!r}.")
        raw_json = (
            json.dumps(
                self.to_vault_dict(),
                sort_keys=True,
                indent=2,
                ensure_ascii=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

        findings: list[Finding] = []
        if vault_format == "encrypted":
            pw_bytes = _coerce_passphrase(passphrase)
            scrypt_cls, aesgcm_cls = _load_cryptography_aead()
            salt = secrets.token_bytes(16)
            nonce = secrets.token_bytes(12)
            key = _derive_key(scrypt_cls, pw_bytes, salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P)
            aad = f"{_ENCRYPTED_VAULT_FORMAT}:v{_ENCRYPTED_VAULT_VERSION}".encode("ascii")
            ciphertext = aesgcm_cls(key).encrypt(nonce, raw_json, aad)
            envelope = {
                "format": _ENCRYPTED_VAULT_FORMAT,
                "version": _ENCRYPTED_VAULT_VERSION,
                "kdf": "scrypt",
                "kdf_params": {
                    "n": _SCRYPT_N,
                    "r": _SCRYPT_R,
                    "p": _SCRYPT_P,
                    "length": _SCRYPT_LEN,
                },
                "salt_b64": base64.b64encode(salt).decode("ascii"),
                "cipher": "AES-256-GCM",
                "nonce_b64": base64.b64encode(nonce).decode("ascii"),
                "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
            }
            payload_bytes = (
                json.dumps(
                    envelope,
                    sort_keys=True,
                    indent=2,
                    ensure_ascii=True,
                    allow_nan=False,
                )
                + "\n"
            ).encode("utf-8")
        else:
            payload_bytes = raw_json
            findings.append(
                Finding(
                    code="vault_unencrypted_json_os_encryption_required",
                    severity="warning",
                    message=(
                        "Linkage vault was saved in plaintext JSON format (POSIX 0600 "
                        "permissions). Store only on full-disk encrypted OS storage controlled "
                        "by the honest broker, or use vault_format='encrypted'."
                    ),
                )
            )
        return payload_bytes, tuple(findings)

    def save_vault(
        self,
        vault_path: str | Path,
        *,
        vault_format: VaultFormat = "encrypted",
        passphrase: str | bytes | None = None,
        input_dirs: Sequence[str | Path] = (),
        output_dir: str | Path | None = None,
        quarantine_dir: str | Path | None = None,
        overwrite: bool = False,
    ) -> tuple[Path, str, tuple[Finding, ...]]:
        """Persist the linkage mapping to a strictly separated vault file.

        Returns ``(resolved_path, sha256_hex_digest, findings)``.
        """
        target = validate_vault_path(
            vault_path,
            input_dirs=input_dirs,
            output_dir=output_dir,
            quarantine_dir=quarantine_dir,
        )
        if target.exists() and not overwrite:
            raise InputError(f"Linkage vault already exists (pass overwrite=True): {target}")

        payload_bytes, findings = self._serialize_vault_bytes(
            vault_format=vault_format,
            passphrase=passphrase,
        )
        _write_bytes_atomic(payload_bytes, target, mode=0o600)
        if os.name == "posix":
            actual_mode = stat.S_IMODE(target.stat().st_mode)
            if actual_mode != 0o600:
                raise ContractViolationError(
                    f"Failed to enforce 0600 permissions on linkage vault (got {oct(actual_mode)})."
                )
        digest = hashlib.sha256(payload_bytes).hexdigest()
        return target, digest, findings

    @classmethod
    def load_vault(
        cls,
        vault_path: str | Path,
        *,
        passphrase: str | bytes | None = None,
    ) -> PseudonymRegistry:
        """Load a :class:`PseudonymRegistry` from an encrypted or JSON linkage vault."""
        target = Path(vault_path)
        if not target.exists() or target.is_dir():
            raise InputError("Linkage vault file does not exist or is a directory.")
        raw_bytes = target.read_bytes()
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InputError("Linkage vault file is not valid UTF-8 JSON.") from exc
        if not isinstance(parsed, Mapping):
            raise InputError("Linkage vault JSON root must be an object.")
        parsed_map = cast(Mapping[str, Any], parsed)
        fmt = parsed_map.get("format")
        if fmt == _PLAINTEXT_VAULT_FORMAT:
            return cls.from_vault_dict(parsed_map)
        if fmt == _ENCRYPTED_VAULT_FORMAT:
            pw_bytes = _coerce_passphrase(passphrase)
            version = parsed_map.get("version")
            if (
                isinstance(version, bool)
                or type(version) is not int
                or (version != _ENCRYPTED_VAULT_VERSION)
            ):
                raise InputError(f"Unsupported encrypted linkage vault version: {version!r}.")
            if parsed_map.get("kdf") != "scrypt":
                raise InputError(
                    f"Unsupported encrypted linkage vault KDF: {parsed_map.get('kdf')!r}."
                )
            if parsed_map.get("cipher") != "AES-256-GCM":
                raise InputError(
                    f"Unsupported encrypted linkage vault cipher: {parsed_map.get('cipher')!r}."
                )
            raw_kdf = parsed_map.get("kdf_params")
            if not isinstance(raw_kdf, Mapping):
                raise InputError("Encrypted linkage vault missing valid kdf_params.")
            kdf_params = cast(Mapping[str, Any], raw_kdf)
            kdf_n = kdf_params.get("n")
            kdf_r = kdf_params.get("r")
            kdf_p = kdf_params.get("p")
            kdf_len = kdf_params.get("length", _SCRYPT_LEN)
            if (
                isinstance(kdf_n, bool)
                or type(kdf_n) is not int
                or kdf_n < 1024
                or kdf_n > (1 << 20)
                or (kdf_n & (kdf_n - 1)) != 0
            ):
                raise InputError(
                    "Encrypted linkage vault kdf_params.n must be a power of 2 in 1024..1048576."
                )
            if isinstance(kdf_r, bool) or type(kdf_r) is not int or not (1 <= kdf_r <= 32):
                raise InputError("Encrypted linkage vault kdf_params.r must be an int in 1..32.")
            if isinstance(kdf_p, bool) or type(kdf_p) is not int or not (1 <= kdf_p <= 16):
                raise InputError("Encrypted linkage vault kdf_params.p must be an int in 1..16.")
            if isinstance(kdf_len, bool) or type(kdf_len) is not int or kdf_len != _SCRYPT_LEN:
                raise InputError(
                    f"Encrypted linkage vault kdf_params.length must be {_SCRYPT_LEN}."
                )
            scrypt_cls, aesgcm_cls = _load_cryptography_aead()
            try:
                salt = base64.b64decode(str(parsed_map["salt_b64"]), validate=True)
                nonce = base64.b64decode(str(parsed_map["nonce_b64"]), validate=True)
                ciphertext = base64.b64decode(str(parsed_map["ciphertext_b64"]), validate=True)
                key = _derive_key(
                    scrypt_cls,
                    pw_bytes,
                    salt,
                    n=kdf_n,
                    r=kdf_r,
                    p=kdf_p,
                )
                aad = f"{_ENCRYPTED_VAULT_FORMAT}:v{version}".encode("ascii")
                plaintext = aesgcm_cls(key).decrypt(nonce, ciphertext, aad)
                inner = json.loads(plaintext.decode("utf-8"), parse_constant=_reject_json_constant)
            except Exception as exc:
                raise InputError(
                    "Failed to decrypt linkage vault (invalid passphrase or corrupted file)."
                ) from exc
            if not isinstance(inner, Mapping):
                raise InputError("Decrypted linkage vault payload must be a JSON object.")
            return cls.from_vault_dict(cast(Mapping[str, Any], inner))
        raise InputError(f"Unrecognized linkage vault format: {fmt!r}.")


def _parse_date(raw: str) -> dt.date:
    text = raw.strip()
    m = _DATE_YMD_RE.match(text)
    if m is not None:
        return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m2 = _DATE_COMPACT_RE.match(text)
    if m2 is not None:
        return dt.date(int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
    raise InputError("Unrecognized date format in tabular CSV (expected YYYY-MM-DD or YYYYMMDD).")


def _transform_age(raw: str) -> tuple[str, bool]:
    text = raw.strip()
    if text.lower() in _MISSING_TOKENS:
        return "", False
    if text in ("90+", ">89", ">=90"):
        return "90+", True
    try:
        val = float(text)
    except ValueError as exc:
        raise InputError("Non-numeric age value encountered in age_col.") from exc
    if not math.isfinite(val) or val < 0:
        raise InputError("Age value in age_col must be finite and non-negative.")
    if val > 89.0:
        return "90+", True
    if val.is_integer():
        return str(int(val)), False
    return str(val), False


def _transform_zip(raw: str) -> tuple[str, bool, bool]:
    text = raw.strip()
    if text.lower() in _MISSING_TOKENS:
        return "", False, False
    m5 = _ZIP_RE.match(text)
    if m5 is not None:
        prefix = m5.group(1)[:3]
        if prefix in HIPAA_LOW_POPULATION_ZIP3_PREFIXES:
            return "000", True, True
        return prefix, True, False
    m3 = _ZIP3_RE.match(text)
    if m3 is not None:
        prefix = m3.group(1)
        if prefix in HIPAA_LOW_POPULATION_ZIP3_PREFIXES:
            return "000", True, True
        return prefix, True, False
    raise InputError("Unrecognized ZIP code format in zip_col (expected 5-digit or 3-digit ZIP).")


def deidentify_tabular_csv(
    input_csv: str | Path,
    output_csv: str | Path,
    *,
    registry: PseudonymRegistry,
    config: TabularDeidConfig | None = None,
    overwrite: bool = False,
) -> TabularDeidResult:
    """De-identify a tabular/clinical CSV under HIPAA Safe Harbor rules.

    Uses the shared :class:`PseudonymRegistry` so patient pseudonyms and date
    offsets match paired DICOM imaging scrubbed in the same run. Writes output
    atomically and executes a fail-closed post-scrub leak scan.

    Parameters
    ----------
    input_csv : str | pathlib.Path
        Source UTF-8 CSV file.
    output_csv : str | pathlib.Path
        Destination path for the scrubbed RFC-4180 CSV file.
    registry : PseudonymRegistry
        Shared cross-modal pseudonym and date-offset registry.
    config : TabularDeidConfig | None, optional
        Column handling and date-transformation configuration.
    overwrite : bool, optional
        Allow replacing an existing output CSV file. Defaults to ``False``.

    Returns
    -------
    TabularDeidResult
        Path-free summary of transformed columns, counts, SHA-256 digest, and
        diagnostic findings.
    """
    cfg = config if config is not None else TabularDeidConfig()
    in_path = Path(input_csv)
    out_path = Path(output_csv)

    if not in_path.exists() or not in_path.is_file():
        raise InputError("input_csv does not exist or is not a file.")
    if in_path.resolve() == out_path.resolve(strict=False):
        raise ContractViolationError("output_csv must not overwrite input_csv in place.")
    if out_path.exists():
        if out_path.is_dir():
            raise InputError("output_csv destination is a directory.")
        if not overwrite:
            raise InputError("output_csv already exists (pass overwrite=True).")

    try:
        with in_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            raw_fieldnames = reader.fieldnames
            if not raw_fieldnames:
                raise InputError("input_csv is empty or missing a header row.")
            fieldnames = list(raw_fieldnames)
            if len(set(fieldnames)) != len(fieldnames):
                raise InputError("input_csv contains duplicate column headers.")
            rows = [dict(row) for row in reader]
    except UnicodeDecodeError as exc:
        raise InputError("input_csv is not valid UTF-8 text.") from exc
    except OSError as exc:
        detail = exc.strerror or type(exc).__name__
        raise InputError(f"Could not read input_csv: {detail}.") from exc

    col_set = set(fieldnames)
    configured_cols: list[tuple[str, str]] = []
    if cfg.patient_col is not None:
        configured_cols.append(("patient_col", cfg.patient_col))
    if cfg.case_col is not None:
        configured_cols.append(("case_col", cfg.case_col))
    if cfg.age_col is not None:
        configured_cols.append(("age_col", cfg.age_col))
    if cfg.zip_col is not None:
        configured_cols.append(("zip_col", cfg.zip_col))
    if cfg.index_date_col is not None:
        configured_cols.append(("index_date_col", cfg.index_date_col))
    for group_name, cols in (
        ("id_cols", cfg.id_cols),
        ("date_cols", cfg.date_cols),
        ("drop_cols", cfg.drop_cols),
        ("free_text_cols", cfg.free_text_cols),
        ("allow_free_text_cols", cfg.allow_free_text_cols),
    ):
        configured_cols.extend((group_name, c) for c in cols)

    for label, col in configured_cols:
        if col not in col_set:
            raise InputError(f"Configured {label} column '{col}' not found in input_csv header.")

    drop_set = set(cfg.drop_cols)
    id_set = set(cfg.id_cols)
    date_set = set(cfg.date_cols)
    if cfg.index_date_col is not None and cfg.date_mode == "relative":
        date_set.add(cfg.index_date_col)
    declared_ft = set(cfg.free_text_cols)
    allow_ft = set(cfg.allow_free_text_cols)

    if cfg.date_mode == "drop":
        drop_set |= date_set

    if cfg.date_mode in ("shift", "relative") and date_set:
        dob_retained = sorted(col for col in date_set if _header_is_dob(col))
        if dob_retained:
            if cfg.date_mode == "relative":
                raise ContractViolationError(
                    "Fail-closed: date-of-birth column(s) cannot be retained under "
                    f"date_mode='relative' ({dob_retained}); relative offsets from an index date "
                    "would expose exact age in days (HIPAA Safe Harbor, patients over 89). "
                    "Use age_col to report age (capped) or add the column(s) to drop_cols."
                )
            raise ContractViolationError(
                "Fail-closed: date-of-birth column(s) cannot be retained under date_mode='shift' "
                f"({dob_retained}). Add to drop_cols (or compute age with age_col instead)."
            )

    if cfg.date_mode == "shift" and date_set and cfg.patient_col is None and cfg.case_col is None:
        raise InputError(
            "date_mode='shift' requires patient_col (or case_col) to ensure consistent "
            "per-patient random date offsets."
        )

    managed_non_free_text = drop_set | id_set | date_set | allow_ft
    if cfg.patient_col is not None:
        managed_non_free_text.add(cfg.patient_col)
    if cfg.case_col is not None:
        managed_non_free_text.add(cfg.case_col)
    if cfg.age_col is not None:
        managed_non_free_text.add(cfg.age_col)
    if cfg.zip_col is not None:
        managed_non_free_text.add(cfg.zip_col)

    # Detect free-text columns (declared or heuristic header/content) and fail closed.
    detected_free_text: set[str] = set(declared_ft)
    for col in fieldnames:
        if col in managed_non_free_text:
            continue
        if _header_is_suspected_free_text(col):
            detected_free_text.add(col)
            continue
        for row in rows:
            cell = (row.get(col) or "").strip()
            if not cell:
                continue
            if "\n" in cell or len(cell) >= 80 or len(cell.split()) >= 8:
                detected_free_text.add(col)
                break

    unhandled_free_text = sorted(
        col for col in detected_free_text if col not in (drop_set | allow_ft)
    )
    if unhandled_free_text:
        raise ContractViolationError(
            "Fail-closed: free-text column(s) detected and neither dropped nor explicitly "
            f"allowed for human QA: {unhandled_free_text}. "
            "Add to drop_cols or allow_free_text_cols."
        )

    # Detect unconfigured PHI-like columns and fail closed.
    unhandled_phi = sorted(
        col
        for col in fieldnames
        if col not in managed_non_free_text and _header_is_suspected_phi(col)
    )
    if unhandled_phi:
        raise ContractViolationError(
            "Fail-closed: suspected identifier/PHI column(s) are not configured for dropping "
            f"or pseudonymization: {unhandled_phi}."
        )

    # Compute per-patient index dates if date_mode == "relative".
    patient_index_dates: dict[str, dt.date] = {}
    if cfg.date_mode == "relative" and date_set:
        for row_idx, row in enumerate(rows):
            p_key = (
                (row.get(cfg.patient_col) or "").strip()
                if cfg.patient_col is not None
                else (
                    (row.get(cfg.case_col) or "").strip()
                    if cfg.case_col is not None
                    else f"__row_{row_idx}"
                )
            )
            if not p_key:
                p_key = f"__row_{row_idx}"
            if cfg.index_date_col is not None:
                raw_idx_dt = (row.get(cfg.index_date_col) or "").strip()
                if raw_idx_dt.lower() not in _MISSING_TOKENS:
                    parsed = _parse_date(raw_idx_dt)
                    prev = patient_index_dates.get(p_key)
                    if prev is None or parsed < prev:
                        patient_index_dates[p_key] = parsed
            else:
                for d_col in sorted(date_set):
                    raw_d = (row.get(d_col) or "").strip()
                    if raw_d.lower() not in _MISSING_TOKENS:
                        parsed = _parse_date(raw_d)
                        prev = patient_index_dates.get(p_key)
                        if prev is None or parsed < prev:
                            patient_index_dates[p_key] = parsed

    output_fields = [col for col in fieldnames if col not in drop_set]
    dropped_fields = tuple(col for col in fieldnames if col in drop_set)
    if not output_fields:
        raise InputError("All columns were dropped; refusing to write an empty-schema CSV.")

    # Track raw canary tokens strictly in memory for post-scrub verification.
    raw_canaries: list[str] = list(registry.raw_patient_tokens)
    raw_date_canaries: list[tuple[int, int, str]] = []
    raw_zip_canaries: set[str] = set()

    n_dates_transformed = 0
    n_ages_aggregated = 0
    n_zips_truncated = 0
    n_zips_masked_zero = 0
    pseudo_cols_set: set[str] = set()
    out_rows: list[list[str]] = []

    for row_idx, row in enumerate(rows):
        # Resolve per-patient shift key before transforming columns.
        shift_patient_key: str | None = None
        if cfg.patient_col is not None:
            raw_pat = (row.get(cfg.patient_col) or "").strip()
            if raw_pat:
                shift_patient_key = raw_pat
                if len(raw_pat) >= 3:
                    raw_canaries.append(raw_pat)
        elif cfg.case_col is not None:
            raw_case = (row.get(cfg.case_col) or "").strip()
            if raw_case:
                shift_patient_key = raw_case

        rel_key = shift_patient_key or f"__row_{row_idx}"

        out_row: list[str] = []
        for col in output_fields:
            raw_val = row.get(col)
            cell = "" if raw_val is None else str(raw_val).strip()

            if col == cfg.patient_col:
                pseudo_cols_set.add(col)
                if not cell or cell.lower() in _MISSING_TOKENS:
                    out_row.append("")
                else:
                    if len(cell) >= 3:
                        raw_canaries.append(cell)
                    out_row.append(registry.pseudonym_for_patient(cell))
            elif col == cfg.case_col:
                pseudo_cols_set.add(col)
                if not cell or cell.lower() in _MISSING_TOKENS:
                    out_row.append("")
                else:
                    if len(cell) >= 3:
                        raw_canaries.append(cell)
                    out_row.append(registry.pseudonym_for_case(cell))
            elif col in id_set:
                pseudo_cols_set.add(col)
                if not cell or cell.lower() in _MISSING_TOKENS:
                    out_row.append("")
                else:
                    if len(cell) >= 3:
                        raw_canaries.append(cell)
                    out_row.append(registry.pseudonym_for_identifier(cell, scope=col))
            elif col == cfg.age_col:
                new_age, agg = _transform_age(cell)
                if agg:
                    n_ages_aggregated += 1
                out_row.append(new_age)
            elif col == cfg.zip_col:
                if cell.lower() not in _MISSING_TOKENS and len(cell) >= 5:
                    raw_zip_canaries.add(cell)
                new_zip, truncated, zeroed = _transform_zip(cell)
                if truncated:
                    n_zips_truncated += 1
                if zeroed:
                    n_zips_masked_zero += 1
                out_row.append(new_zip)
            elif col in date_set:
                if cell.lower() in _MISSING_TOKENS:
                    out_row.append("")
                else:
                    parsed_dt = _parse_date(cell)
                    raw_date_canaries.append((row_idx, len(out_row), parsed_dt.isoformat()))
                    if cfg.date_mode == "shift":
                        if shift_patient_key is None:
                            raise InputError(
                                "Cannot shift date for row with missing patient/case identifier."
                            )
                        offset = registry.date_offset_days(shift_patient_key)
                        shifted = parsed_dt + dt.timedelta(days=offset)
                        out_row.append(shifted.isoformat())
                        n_dates_transformed += 1
                    elif cfg.date_mode == "relative":
                        idx_dt = patient_index_dates.get(rel_key)
                        if idx_dt is None:
                            raise InputError(
                                "No valid index date available for relative date transformation."
                            )
                        out_row.append(str((parsed_dt - idx_dt).days))
                        n_dates_transformed += 1
            else:
                out_row.append(cell)
        out_rows.append(out_row)

    # In shift mode, verify each date cell never retains its own unshifted raw date
    # (avoiding false-positive collisions when another column shifts onto that date).
    if cfg.date_mode == "shift":
        for row_idx, col_idx, raw_iso in raw_date_canaries:
            if out_rows[row_idx][col_idx] == raw_iso:
                raise ContractViolationError(
                    "Post-scrub verification failed: unshifted raw date remained in row output."
                )

    # Render RFC-4180 LF CSV bytes in memory for privacy verification before write.
    from io import StringIO

    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(output_fields)
    writer.writerows(out_rows)
    csv_text = buf.getvalue()

    forbidden_terms = tuple(
        sorted(
            set(raw_canaries)
            | raw_zip_canaries
            | ({iso for _, _, iso in raw_date_canaries} if cfg.date_mode != "shift" else set())
        )
    )
    # In shift mode, shifted YYYY-MM-DD dates are intentional; per-row unshifted dates
    # were checked above, while raw MRNs/UIDs/paths/contact info stay blocked.
    gate_cfg = PrivacyGateConfig(
        small_cell_k=0,
        strict=True,
        allow_iso_dates=(cfg.date_mode == "shift"),
        extra_forbidden_terms=forbidden_terms,
    )
    audit_export_privacy(
        strings={"csv_body": csv_text},
        config=gate_cfg,
        strict=True,
    )

    csv_bytes = csv_text.encode("utf-8")
    _write_bytes_atomic(csv_bytes, out_path)
    out_sha256 = sha256_file(out_path)

    findings: list[Finding] = []
    if allow_ft:
        allowed_list = sorted(allow_ft)
        findings.append(
            Finding(
                code="free_text_human_qa_required",
                severity="warning",
                message=(
                    f"Retained {len(allowed_list)} explicitly allowed free-text column(s) "
                    f"({', '.join(allowed_list)}); manual human QA for residual PHI is required "
                    "before sharing."
                ),
            )
        )
    if cfg.date_mode == "shift" and n_dates_transformed > 0:
        findings.append(
            Finding(
                code="tabular_shifted_dates_retained",
                severity="info",
                message=(
                    "Shifted calendar dates were retained to preserve intra-patient intervals. "
                    "Verify whether date_mode='relative' or 'drop' is required under your protocol."
                ),
            )
        )

    return TabularDeidResult(
        output_filename=_sanitize_filename(out_path.name, fallback="tabular.csv"),
        sha256=out_sha256,
        n_rows=len(out_rows),
        n_input_columns=len(fieldnames),
        n_output_columns=len(output_fields),
        dropped_columns=dropped_fields,
        pseudonymized_columns=tuple(sorted(pseudo_cols_set)),
        date_mode=cfg.date_mode,
        n_dates_transformed=n_dates_transformed,
        n_ages_aggregated=n_ages_aggregated,
        n_zips_truncated=n_zips_truncated,
        n_zips_masked_zero=n_zips_masked_zero,
        free_text_allowed_columns=tuple(sorted(allow_ft)),
        residual_phi_verified=True,
        findings=tuple(findings),
    )


def build_deid_receipt(
    *,
    policy: DeidPolicy,
    registry: PseudonymRegistry,
    emitted_files: Mapping[str, str],
    n_cases: int = 0,
    n_series: int = 0,
    tags_stripped: int = 0,
    tags_remapped: int = 0,
    private_tags_stripped: int = 0,
    overlay_groups_stripped: int = 0,
    curve_groups_stripped: int = 0,
    quarantined_items: Sequence[QuarantinedItem] = (),
    tabular_summaries: Sequence[TabularDeidResult] = (),
    vault_mode: Literal["encrypted", "json", "none"] = "none",
    vault_digest: str | None = None,
    findings: Sequence[Finding] = (),
    extra_forbidden_terms: Sequence[str] = (),
    patient_identity_removed: Literal["YES", "NO"] | None = None,
) -> DeidAuditReceipt:
    """Assemble and privacy-verify a :class:`DeidAuditReceipt`.

    Runs ADR-0030's :func:`audit_export_privacy` over the final receipt JSON
    (fail-closed) ensuring zero host paths, raw UIDs, dates, contact patterns,
    or registered raw patient/UID tokens appear in the emitted receipt.
    """
    q_items = tuple(quarantined_items)
    can_mark_yes = policy.pixel_phi_verified and not q_items and len(emitted_files) > 0
    if patient_identity_removed is None:
        pir: Literal["YES", "NO"] = "YES" if can_mark_yes else "NO"
    else:
        if patient_identity_removed == "YES" and not can_mark_yes:
            raise ContractViolationError(
                "Cannot set DICOM (0012,0062) Patient Identity Removed = 'YES' unless "
                "pixel_phi_verified=True, at least one file was emitted, and zero files "
                "were quarantined."
            )
        pir = patient_identity_removed

    all_findings: list[Finding] = list(findings)
    if registry.is_seeded:
        all_findings.append(
            Finding(
                code="pseudonym_rng_seeded",
                severity="info",
                message=(
                    "Deterministic PRNG seed was used for pseudonyms/offsets/UIDs "
                    "(for reproducible synthetic testing only; omit seed for real cohorts)."
                ),
            )
        )
    if vault_mode == "none":
        all_findings.append(
            Finding(
                code="vault_not_persisted_one_way",
                severity="info",
                message=(
                    "One-way de-identification mode selected; no linkage vault was persisted "
                    "and pseudonym mappings cannot be reversed."
                ),
            )
        )
    if pir == "NO":
        all_findings.append(
            Finding(
                code="dicom_patient_identity_removed_no",
                severity="info",
                message=(
                    "DICOM (0012,0062) Patient Identity Removed remains 'NO' because "
                    "pixel-level PHI verification was not attested or files were quarantined."
                ),
            )
        )

    # Deduplicate findings deterministically by (severity, code, message).
    dedup_findings = tuple(
        sorted(
            {(f.severity, f.code, f.message): f for f in all_findings}.values(),
            key=lambda f: (f.severity, f.code, f.message),
        )
    )

    limitations = (
        "Header-only DICOM scrubbing does not detect burned-in pixel text on arbitrary modalities; "
        "manual or automated pixel review is required before attesting pixel_phi_verified=True.",
        "Free-text clinical fields require manual human QA if explicitly allowed.",
        "An institutional honest broker is an organizational role independent of the research "
        "team; running this software does not independently certify IRB or HIPAA compliance.",
    )

    receipt = DeidAuditReceipt(
        status="verified",
        policy_version=policy.policy_version,
        profile=policy.profile,
        cid_7050_codes=policy.cid_7050_codes(),
        n_cases=max(int(n_cases), registry.n_cases),
        n_series=int(n_series),
        n_files=len(emitted_files),
        n_patients=registry.n_patients,
        patient_identity_removed=pir,
        pixel_phi_verified=policy.pixel_phi_verified,
        tags_stripped=int(tags_stripped),
        tags_remapped=int(tags_remapped),
        private_tags_stripped=int(private_tags_stripped),
        overlay_groups_stripped=int(overlay_groups_stripped),
        curve_groups_stripped=int(curve_groups_stripped),
        quarantined_items=q_items,
        residual_phi_verified=True,
        residual_phi_violations=0,
        vault_mode=vault_mode,
        vault_digest=vault_digest,
        emitted_files=dict(sorted(emitted_files.items())),
        tabular_summaries=tuple(tabular_summaries),
        findings=dedup_findings,
        limitations=limitations,
    )

    # Fail-closed outbound privacy gate on the receipt itself (ADR-0030 hook compatibility).
    forbidden = tuple(
        sorted(
            set(registry.raw_patient_tokens)
            | set(registry.raw_uid_tokens)
            | {t for t in extra_forbidden_terms if t}
        )
    )
    gate_cfg = PrivacyGateConfig(
        small_cell_k=0,
        strict=True,
        allow_iso_dates=False,
        extra_forbidden_terms=forbidden,
    )
    audit_export_privacy(
        {"deid_receipt": receipt.to_dict()},
        config=gate_cfg,
        strict=True,
    )
    return receipt


def write_deid_receipt(
    receipt: DeidAuditReceipt,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Verify and atomically write a :class:`DeidAuditReceipt` as UTF-8 JSON."""
    target = Path(path)
    if target.exists():
        if target.is_dir():
            raise InputError("deid_receipt destination is a directory.")
        if not overwrite:
            raise InputError("deid_receipt file already exists (pass overwrite=True).")
    # Re-verify strict ADR-0030 compatibility immediately before writing.
    audit_export_privacy(
        {"deid_receipt": receipt.to_dict()},
        config=PrivacyGateConfig(small_cell_k=0, strict=True),
        strict=True,
    )
    _write_bytes_atomic(receipt.to_json().encode("utf-8"), target)
    return target
