# SPDX-License-Identifier: Apache-2.0
"""DICOM PS3.15 Annex E de-identification scrubber with coherent UID-graph remapping.

Isolates all ``pydicom`` usage inside ``pynumbra.imaging.deid`` while reusing
contracts and :class:`~pynumbra.artifacts.deid.PseudonymRegistry` from
``pynumbra.artifacts.deid``:

- Applies the DICOM PS3.15 Annex E Basic Application Level Confidentiality Profile
  (``DCM 113100``) recursively across top-level attributes and nested sequences.
- Writes exact applied Part 16 CID 7050 codes into ``(0012,0064)
  De-identification Method Code Sequence``.
- Strips non-allowlisted odd-group private tags, ``60xx`` overlay groups, and
  ``50xx`` curve groups by default.
- Remaps ``StudyInstanceUID``, ``SeriesInstanceUID``, ``SOPInstanceUID``,
  ``FrameOfReferenceUID``, and all internal RT/SEG back-references consistently
  via the shared :class:`PseudonymRegistry` so scrubbed CT + RTSTRUCT + RTDOSE +
  SEG reload with exact geometry and DVH parity.
- Never sets ``(0012,0062) Patient Identity Removed = 'YES'`` on a header-only pass.
- Quarantines high-risk modalities (``SC``, ``US``, ``DOC``) and any instance with
  ``(0028,0301) BurnedInAnnotation = 'YES'`` (fail-closed).
- Emits an advisory finding when head/neck or facial anatomical descriptors suggest
  3D facial surface anatomy requiring defacing review before external sharing.

Research use only. This module does NOT certify anonymization or satisfy HIPAA/IRB
honest-broker requirements on its own.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.sequence import Sequence as DicomSequence
from pydicom.tag import BaseTag, Tag
from pydicom.uid import UID

from pynumbra.artifacts.deid import (
    DICOM_CID_7050_MEANINGS,
    DeidPolicy,
    PseudonymRegistry,
    QuarantinedItem,
)
from pynumbra.artifacts.hashing import sha256_file
from pynumbra.core._privacy import scan_string_for_leaks
from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.imaging._tags import optional_str, read_dicom_file

__all__ = [
    "DicomDeidResult",
    "deidentify_dicom_directory",
]

# High-risk SOP Class UIDs quarantined fail-closed regardless of header flags.
_HIGH_RISK_SOP_CLASS_UIDS: dict[str, str] = {
    "1.2.840.10008.5.1.4.1.1.7": "SC",  # Secondary Capture Image Storage
    "1.2.840.10008.5.1.4.1.1.7.1": "SC",  # Multi-frame Single Bit SC
    "1.2.840.10008.5.1.4.1.1.7.2": "SC",  # Multi-frame Grayscale Byte SC
    "1.2.840.10008.5.1.4.1.1.7.3": "SC",  # Multi-frame Grayscale Word SC
    "1.2.840.10008.5.1.4.1.1.7.4": "SC",  # Multi-frame True Color SC
    "1.2.840.10008.5.1.4.1.1.6.1": "US",  # Ultrasound Image Storage
    "1.2.840.10008.5.1.4.1.1.6.2": "US",  # Enhanced US Volume Storage
    "1.2.840.10008.5.1.4.1.1.3.1": "US",  # Ultrasound Multi-frame Image Storage
    "1.2.840.10008.5.1.4.1.1.104.1": "DOC",  # Encapsulated PDF Storage
    "1.2.840.10008.5.1.4.1.1.104.2": "DOC",  # Encapsulated CDA Storage
    "1.2.840.10008.5.1.4.1.1.104.3": "DOC",  # Encapsulated STL Storage
}

# UID attributes remapped consistently across top-level and all nested sequences.
# NOTE: SOPClassUID, MediaStorageSOPClassUID, ReferencedSOPClassUID, and
# TransferSyntaxUID are deliberately excluded so DICOM semantics stay intact.
_UID_REMAP_TAGS: frozenset[BaseTag] = frozenset(
    {
        Tag(0x0008, 0x0018),  # SOPInstanceUID
        Tag(0x0008, 0x1155),  # ReferencedSOPInstanceUID
        Tag(0x0008, 0x3010),  # IrradiationEventUID
        Tag(0x0020, 0x000D),  # StudyInstanceUID
        Tag(0x0020, 0x000E),  # SeriesInstanceUID
        Tag(0x0020, 0x0052),  # FrameOfReferenceUID
        Tag(0x0020, 0x0200),  # SynchronizationFrameOfReferenceUID
        Tag(0x0020, 0x9161),  # ConcatenationUID
        Tag(0x0020, 0x9164),  # DimensionOrganizationUID
        Tag(0x0088, 0x0140),  # StorageMediaFileSetUID
        Tag(0x3006, 0x0024),  # ReferencedFrameOfReferenceUID
        Tag(0x3006, 0x00C2),  # RelatedFrameOfReferenceUID
        Tag(0x300A, 0x0013),  # DoseReferenceUID
    }
)

# Type 2 tags blanked to empty string under PS3.15 Basic Profile (unless overridden).
_ZERO_TAGS: frozenset[BaseTag] = frozenset(
    {
        Tag(0x0008, 0x0030),  # StudyTime
        Tag(0x0008, 0x0033),  # ContentTime
        Tag(0x0008, 0x0050),  # AccessionNumber
        Tag(0x0008, 0x0090),  # ReferringPhysicianName
        Tag(0x0020, 0x0010),  # StudyID
        Tag(0x3006, 0x0009),  # StructureSetTime
        Tag(0x300A, 0x0007),  # RTPlanTime
    }
)

# Date tags shifted when retain_modified_dates=True (113107), otherwise zeroed/removed.
_DATE_TAGS_ZERO_ON_DROP: frozenset[BaseTag] = frozenset(
    {
        Tag(0x0008, 0x0020),  # StudyDate
        Tag(0x0008, 0x0023),  # ContentDate
        Tag(0x3006, 0x0008),  # StructureSetDate
        Tag(0x300A, 0x0006),  # RTPlanDate
    }
)

_DATE_TAGS_REMOVE_ON_DROP: frozenset[BaseTag] = frozenset(
    {
        Tag(0x0008, 0x0012),  # InstanceCreationDate
        Tag(0x0008, 0x0021),  # SeriesDate
        Tag(0x0008, 0x0022),  # AcquisitionDate
        Tag(0x0008, 0x0024),  # OverlayDate
        Tag(0x0008, 0x0025),  # CurveDate
        Tag(0x0008, 0x002A),  # AcquisitionDateTime
        Tag(0x0040, 0x0244),  # PerformedProcedureStepStartDate
        Tag(0x0040, 0x0250),  # PerformedProcedureStepEndDate
    }
)

_ALL_SHIFTED_DATE_TAGS: frozenset[BaseTag] = _DATE_TAGS_ZERO_ON_DROP | _DATE_TAGS_REMOVE_ON_DROP

# Device identity tags controlled by retain_device_identity (113109).
_DEVICE_IDENTITY_TAGS: frozenset[BaseTag] = frozenset(
    {
        Tag(0x0008, 0x0070),  # Manufacturer
        Tag(0x0008, 0x1010),  # StationName
        Tag(0x0008, 0x1090),  # ManufacturerModelName
        Tag(0x0018, 0x1000),  # DeviceSerialNumber
        Tag(0x0018, 0x1020),  # SoftwareVersions
        Tag(0x0018, 0x700A),  # DetectorID
    }
)

# Institution identity tags controlled separately by retain_institution_identity (113112).
_INSTITUTION_IDENTITY_TAGS: frozenset[BaseTag] = frozenset(
    {
        Tag(0x0008, 0x0080),  # InstitutionName
        Tag(0x0008, 0x0082),  # InstitutionCodeSequence
        Tag(0x0008, 0x1040),  # InstitutionalDepartmentName
    }
)

# File meta tags scrubbed under PS3.15 Annex E (preserving transfer syntax & SOP class).
_FILE_META_REMOVE_TAGS: frozenset[BaseTag] = frozenset(
    {
        Tag(0x0002, 0x0016),  # SourceApplicationEntityTitle
        Tag(0x0002, 0x0100),  # PrivateInformationCreatorUID
        Tag(0x0002, 0x0102),  # PrivateInformation
    }
)

# Patient characteristic tags controlled by retain_patient_characteristics (113108).
_PATIENT_CHAR_REMOVE_TAGS: frozenset[BaseTag] = frozenset(
    {
        Tag(0x0010, 0x1020),  # PatientSize
        Tag(0x0010, 0x1030),  # PatientWeight
        Tag(0x0010, 0x2160),  # EthnicGroup
        Tag(0x0010, 0x21C0),  # PregnancyStatus
    }
)

# Descriptor tags controlled by clean_descriptors (113105).
_DESCRIPTOR_TAGS: frozenset[BaseTag] = frozenset(
    {
        Tag(0x0008, 0x1030),  # StudyDescription
        Tag(0x0008, 0x103E),  # SeriesDescription
        Tag(0x0018, 0x1030),  # ProtocolName
        Tag(0x3006, 0x0006),  # StructureSetDescription
    }
)

# Additional PS3.15 Annex E Basic Profile remove (X) tags.
_REMOVE_TAGS: frozenset[BaseTag] = frozenset(
    {
        Tag(0x0008, 0x0013),  # InstanceCreationTime
        Tag(0x0008, 0x0014),  # InstanceCreatorUID
        Tag(0x0008, 0x0031),  # SeriesTime
        Tag(0x0008, 0x0032),  # AcquisitionTime
        Tag(0x0008, 0x0034),  # OverlayTime
        Tag(0x0008, 0x0035),  # CurveTime
        Tag(0x0008, 0x0081),  # InstitutionAddress
        Tag(0x0008, 0x0092),  # ReferringPhysicianAddress
        Tag(0x0008, 0x0094),  # ReferringPhysicianTelephoneNumbers
        Tag(0x0008, 0x0096),  # ReferringPhysicianIdentificationSequence
        Tag(0x0008, 0x009C),  # ConsultingPhysicianName
        Tag(0x0008, 0x009D),  # ConsultingPhysicianIdentificationSequence
        Tag(0x0008, 0x0201),  # TimezoneOffsetFromUTC
        Tag(0x0008, 0x1048),  # PhysiciansOfRecord
        Tag(0x0008, 0x1049),  # PhysiciansOfRecordIdentificationSequence
        Tag(0x0008, 0x1050),  # PerformingPhysicianName
        Tag(0x0008, 0x1052),  # PerformingPhysicianIdentificationSequence
        Tag(0x0008, 0x1060),  # NameOfPhysiciansReadingStudy
        Tag(0x0008, 0x1062),  # PhysiciansReadingStudyIdentificationSequence
        Tag(0x0008, 0x1070),  # OperatorsName
        Tag(0x0008, 0x1072),  # OperatorIdentificationSequence
        Tag(0x0008, 0x1080),  # AdmittingDiagnosesDescription
        Tag(0x0008, 0x1084),  # AdmittingDiagnosesCodeSequence
        Tag(0x0008, 0x4000),  # IdentifyingComments
        Tag(0x0010, 0x0021),  # IssuerOfPatientID
        Tag(0x0010, 0x0024),  # IssuerOfPatientIDQualifiersSequence
        Tag(0x0010, 0x0032),  # PatientBirthTime
        Tag(0x0010, 0x0050),  # PatientInsurancePlanCodeSequence
        Tag(0x0010, 0x1000),  # OtherPatientIDs
        Tag(0x0010, 0x1001),  # OtherPatientNames
        Tag(0x0010, 0x1002),  # OtherPatientIDsSequence
        Tag(0x0010, 0x1005),  # PatientBirthName
        Tag(0x0010, 0x1040),  # PatientAddress
        Tag(0x0010, 0x1060),  # PatientMotherBirthName
        Tag(0x0010, 0x1080),  # MilitaryRank
        Tag(0x0010, 0x1090),  # MedicalRecordLocator
        Tag(0x0010, 0x2000),  # MedicalAlerts
        Tag(0x0010, 0x2110),  # Allergies
        Tag(0x0010, 0x2154),  # PatientTelephoneNumbers
        Tag(0x0010, 0x2180),  # Occupation
        Tag(0x0010, 0x21A0),  # SmokingStatus
        Tag(0x0010, 0x21B0),  # AdditionalPatientHistory
        Tag(0x0010, 0x21D0),  # LastMenstrualDate
        Tag(0x0010, 0x21F0),  # PatientReligiousPreference
        Tag(0x0010, 0x2297),  # ResponsiblePerson
        Tag(0x0010, 0x2299),  # ResponsibleOrganization
        Tag(0x0010, 0x4000),  # PatientComments
        Tag(0x0012, 0x0010),  # ClinicalTrialSponsorName
        Tag(0x0012, 0x0031),  # ClinicalTrialSiteName
        Tag(0x0012, 0x0040),  # ClinicalTrialSubjectID
        Tag(0x0018, 0x1004),  # PlateID
        Tag(0x0018, 0x1007),  # CassetteID
        Tag(0x0018, 0x1008),  # GantryID
        Tag(0x0018, 0x1200),  # DateOfLastCalibration
        Tag(0x0018, 0x1201),  # TimeOfLastCalibration
        Tag(0x0018, 0x4000),  # AcquisitionComments
        Tag(0x0020, 0x4000),  # ImageComments
        Tag(0x0032, 0x1020),  # ScheduledStudyLocation
        Tag(0x0032, 0x1032),  # RequestingPhysician
        Tag(0x0032, 0x1033),  # RequestingService
        Tag(0x0032, 0x1060),  # RequestedProcedureDescription
        Tag(0x0032, 0x4000),  # StudyComments
        Tag(0x0038, 0x0010),  # AdmissionID
        Tag(0x0038, 0x0014),  # IssuerOfAdmissionIDSequence
        Tag(0x0038, 0x0050),  # SpecialNeeds
        Tag(0x0038, 0x0300),  # CurrentPatientLocation
        Tag(0x0038, 0x0400),  # PatientInstitutionResidence
        Tag(0x0038, 0x4000),  # VisitComments
        Tag(0x0040, 0x0245),  # PerformedProcedureStepStartTime
        Tag(0x0040, 0x0251),  # PerformedProcedureStepEndTime
        Tag(0x0040, 0x0253),  # PerformedProcedureStepID
        Tag(0x0040, 0x0254),  # PerformedProcedureStepDescription
        Tag(0x0040, 0x0275),  # RequestAttributesSequence
        Tag(0x0040, 0x1001),  # RequestedProcedureID
        Tag(0x0040, 0x1010),  # NamesOfIntendedRecipientsOfResults
        Tag(0x0040, 0xA121),  # Date
        Tag(0x0040, 0xA123),  # PersonName
        Tag(0x0070, 0x0084),  # ContentCreatorName
        Tag(0x0070, 0x0086),  # ContentCreatorIdentificationCodeSequence
        Tag(0x0088, 0x0200),  # IconImageSequence (can contain burned-in thumbnails)
        Tag(0x0400, 0x0561),  # OriginalAttributesSequence
        Tag(0x300E, 0x0004),  # ReviewDate
        Tag(0x300E, 0x0005),  # ReviewTime
        Tag(0x300E, 0x0008),  # ReviewerName
    }
)

_TAG_PATIENT_NAME = Tag(0x0010, 0x0010)
_TAG_PATIENT_ID = Tag(0x0010, 0x0020)
_TAG_PATIENT_BIRTH_DATE = Tag(0x0010, 0x0030)
_TAG_PATIENT_SEX = Tag(0x0010, 0x0040)
_TAG_PATIENT_AGE = Tag(0x0010, 0x1010)
_TAG_PIXEL_DATA = Tag(0x7FE0, 0x0010)
_TAG_PATIENT_IDENTITY_REMOVED = Tag(0x0012, 0x0062)
_TAG_DEID_METHOD = Tag(0x0012, 0x0063)
_TAG_DEID_METHOD_CODE_SEQ = Tag(0x0012, 0x0064)

_FACIAL_ANATOMY_TOKENS: frozenset[str] = frozenset(
    {
        "head",
        "brain",
        "skull",
        "face",
        "facial",
        "neck",
        "orbit",
        "orbits",
        "sinus",
        "sinuses",
        "cranium",
        "cranial",
        "cspine",
        "hn",
        "maxillo",
        "mandible",
        "nasopharynx",
        "oropharynx",
        "larynx",
        "parotid",
    }
)
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_DICOM_AGE_RE = re.compile(r"^(\d{3})([DWMY])$")
_DICOM_DA_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})$")
_DICOM_DT_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})")


@dataclass(frozen=True, slots=True)
class DicomDeidResult:
    """Path-free summary returned by :func:`deidentify_dicom_directory`.

    Parameters
    ----------
    output_dir : pathlib.Path
        Final destination directory containing scrubbed DICOM files.
    n_files_scanned : int
        Total readable DICOM files discovered in ``input_dir``.
    n_files_written : int
        Total clean scrubbed DICOM files emitted to ``output_dir``.
    n_cases : int
        Number of distinct studies/cases emitted.
    n_series : int
        Number of distinct series emitted.
    tags_stripped : int
        Total DICOM elements removed across all scrubbed files.
    tags_remapped : int
        Total DICOM UID, ID, name, and date elements remapped/zeroed.
    private_tags_stripped : int
        Total odd-group private DICOM elements removed.
    overlay_groups_stripped : int
        Total ``60xx`` overlay group elements removed.
    curve_groups_stripped : int
        Total ``50xx`` curve group elements removed.
    patient_identity_removed : Literal["YES", "NO"]
        Truthful value written to ``(0012,0062) Patient Identity Removed``.
    quarantined_items : tuple[QuarantinedItem, ...]
        Path-free summaries of quarantined files.
    emitted_files : Mapping[str, str]
        Mapping from relative POSIX filename to SHA-256 hex digest.
    findings : tuple[Finding, ...]
        Structured diagnostic and advisory findings.
    raw_canary_tokens : tuple[str, ...]
        In-memory raw identifiers collected strictly for downstream receipt
        canary checks (excluded from :meth:`to_dict`).
    """

    output_dir: Path
    n_files_scanned: int
    n_files_written: int
    n_cases: int
    n_series: int
    tags_stripped: int
    tags_remapped: int
    private_tags_stripped: int
    overlay_groups_stripped: int
    curve_groups_stripped: int
    patient_identity_removed: Literal["YES", "NO"]
    quarantined_items: tuple[QuarantinedItem, ...]
    emitted_files: Mapping[str, str]
    findings: tuple[Finding, ...] = ()
    raw_canary_tokens: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize DICOM scrubbing summary without host paths or raw identifiers."""
        return {
            "n_files_scanned": self.n_files_scanned,
            "n_files_written": self.n_files_written,
            "n_cases": self.n_cases,
            "n_series": self.n_series,
            "tags_stripped": self.tags_stripped,
            "tags_remapped": self.tags_remapped,
            "private_tags_stripped": self.private_tags_stripped,
            "overlay_groups_stripped": self.overlay_groups_stripped,
            "curve_groups_stripped": self.curve_groups_stripped,
            "patient_identity_removed": self.patient_identity_removed,
            "n_quarantined": len(self.quarantined_items),
            "quarantined_items": [item.to_dict() for item in self.quarantined_items],
            "emitted_files": dict(sorted(self.emitted_files.items())),
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(slots=True)
class _ScrubCounters:
    tags_stripped: int = 0
    tags_remapped: int = 0
    private_tags_stripped: int = 0
    overlay_groups_stripped: int = 0
    curve_groups_stripped: int = 0


@dataclass(frozen=True, slots=True)
class _CandidateFile:
    path: Path
    sha256: str
    modality: str
    raw_patient_id: str
    raw_study_uid: str
    raw_series_uid: str
    raw_sop_uid: str
    facial_anatomy_hit: bool


def _is_facial_anatomy(ds: Dataset) -> bool:
    for kw in ("BodyPartExamined", "StudyDescription", "SeriesDescription", "ProtocolName"):
        val = optional_str(ds, kw)
        if not val:
            continue
        low = val.lower()
        if "h&n" in low or "head/neck" in low or "head-neck" in low or "c-spine" in low:
            return True
        tokens = [t for t in _TOKEN_SPLIT_RE.split(low) if t]
        if any(t in _FACIAL_ANATOMY_TOKENS for t in tokens):
            return True
    return False


def _shift_dicom_date(raw: str, offset_days: int) -> str | None:
    text = raw.strip()
    m = _DICOM_DA_RE.match(text)
    if m is None:
        return None
    try:
        parsed = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None
    return (parsed + dt.timedelta(days=offset_days)).strftime("%Y%m%d")


def _shift_dicom_datetime(raw: str, offset_days: int) -> str | None:
    text = raw.strip()
    m = _DICOM_DT_RE.match(text)
    if m is None:
        return None
    try:
        parsed = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None
    shifted = parsed + dt.timedelta(days=offset_days)
    return f"{shifted.strftime('%Y%m%d')}000000"


def _aggregate_dicom_age(raw: str) -> str | None:
    text = raw.strip().upper()
    m = _DICOM_AGE_RE.match(text)
    if m is None:
        return None
    num = int(m.group(1))
    unit = m.group(2)
    if unit == "Y" and num > 89:
        return "090Y"
    return f"{num:03d}{unit}"


def _build_allowlist_with_creators(
    allowlist: tuple[tuple[int, int], ...],
) -> set[tuple[int, int]]:
    allowed: set[tuple[int, int]] = set()
    for group, elem in allowlist:
        allowed.add((group, elem))
        if elem >= 0x0100:
            # Preserve the private creator slot governing this allowlisted element.
            allowed.add((group, elem >> 8))
    return allowed


def _looks_like_dicom(path: Path) -> bool:
    if path.suffix.lower() in (".dcm", ".dicom"):
        return True
    try:
        with path.open("rb") as handle:
            preamble = handle.read(132)
        return len(preamble) == 132 and preamble[128:132] == b"DICM"
    except OSError:
        return False


def _collect_raw_canaries(ds: Dataset, out: set[str], *, policy: DeidPolicy) -> None:
    """Collect raw identifier tokens from a dataset strictly for canary checking."""
    keywords: list[str] = [
        "PatientID",
        "PatientBirthDate",
        "ReferringPhysicianName",
        "ConsultingPhysicianName",
        "AccessionNumber",
        "OtherPatientIDs",
        "ResponsiblePerson",
        "ResponsibleOrganization",
        "ClinicalTrialSiteName",
        "ClinicalTrialSponsorName",
        "ClinicalTrialSubjectID",
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "SOPInstanceUID",
        "FrameOfReferenceUID",
        "IrradiationEventUID",
        "DoseReferenceUID",
        "RelatedFrameOfReferenceUID",
    ]
    if not policy.retain_institution_identity:
        keywords.append("InstitutionName")
    file_meta = getattr(ds, "file_meta", None)
    if file_meta is not None:
        ae = optional_str(file_meta, "SourceApplicationEntityTitle")
        if ae and len(ae) >= 3:
            out.add(ae)
    for kw in keywords:
        val = optional_str(ds, kw)
        if val and len(val) >= 3:
            out.add(val)
    raw_name = optional_str(ds, "PatientName")
    if raw_name:
        if len(raw_name) >= 3:
            out.add(raw_name)
        for part in _TOKEN_SPLIT_RE.split(raw_name):
            if len(part) >= 3:
                out.add(part)


def _descriptor_is_clean(text: str, canaries: frozenset[str]) -> bool:
    if scan_string_for_leaks(text, allow_host_paths=False, check_dicom_uids=True):
        return False
    lowered = text.lower()
    return all(not (c and len(c) >= 4 and c.lower() in lowered) for c in canaries)


def _scrub_dataset_recursive(
    ds: Dataset,
    *,
    registry: PseudonymRegistry,
    policy: DeidPolicy,
    allowlist_with_creators: set[tuple[int, int]],
    pseudo_patient_id: str,
    date_offset: int | None,
    canaries: frozenset[str],
    counters: _ScrubCounters,
    is_top_level: bool,
) -> None:
    for tag in list(ds.keys()):
        if tag == _TAG_PIXEL_DATA:
            continue
        group = tag.group
        elem_num = tag.element
        elem = ds.get(tag)

        # 1. Odd-group private tags (>= 0x0009).
        if group % 2 == 1 and group >= 0x0009:
            if policy.strip_private_tags and not (
                policy.retain_safe_private and (group, elem_num) in allowlist_with_creators
            ):
                del ds[tag]
                counters.private_tags_stripped += 1
                counters.tags_stripped += 1
            continue

        # 2. Overlay groups (60xx even).
        if policy.strip_overlays and 0x6000 <= group <= 0x60FF and group % 2 == 0:
            del ds[tag]
            counters.overlay_groups_stripped += 1
            counters.tags_stripped += 1
            continue

        # 3. Curve groups (50xx even).
        if policy.strip_curves and 0x5000 <= group <= 0x50FF and group % 2 == 0:
            del ds[tag]
            counters.curve_groups_stripped += 1
            counters.tags_stripped += 1
            continue

        # 4. Device identity tags (113109).
        if tag in _DEVICE_IDENTITY_TAGS:
            if not policy.retain_device_identity:
                del ds[tag]
                counters.tags_stripped += 1
            continue

        # 4b. Institution identity tags (113112).
        if tag in _INSTITUTION_IDENTITY_TAGS:
            if not policy.retain_institution_identity:
                del ds[tag]
                counters.tags_stripped += 1
            continue

        # 5. Descriptor tags (113105).
        if tag in _DESCRIPTOR_TAGS:
            if policy.clean_descriptors:
                val_str = str(elem.value).strip() if elem.value is not None else ""
                if not val_str or not _descriptor_is_clean(val_str, canaries):
                    del ds[tag]
                    counters.tags_stripped += 1
            else:
                del ds[tag]
                counters.tags_stripped += 1
            continue

        # 6. Nested sequences: scrub recursively after checking removal rules above.
        if elem.VR == "SQ":
            if tag in _REMOVE_TAGS:
                del ds[tag]
                counters.tags_stripped += 1
                continue
            for item in cast(Sequence[Dataset], elem.value):
                _scrub_dataset_recursive(
                    item,
                    registry=registry,
                    policy=policy,
                    allowlist_with_creators=allowlist_with_creators,
                    pseudo_patient_id=pseudo_patient_id,
                    date_offset=date_offset,
                    canaries=canaries,
                    counters=counters,
                    is_top_level=False,
                )
            continue

        # 7. Remap UIDs consistently across top-level and all nested RT/SEG references.
        if tag in _UID_REMAP_TAGS:
            raw_uid = str(elem.value).strip() if elem.value is not None else ""
            if raw_uid:
                elem.value = UID(registry.remap_uid(raw_uid))
                counters.tags_remapped += 1
            continue

        # 8. Core patient tags.
        if tag == _TAG_PATIENT_NAME:
            elem.value = ""
            counters.tags_remapped += 1
            continue
        if tag == _TAG_PATIENT_ID:
            elem.value = pseudo_patient_id
            counters.tags_remapped += 1
            continue
        if tag == _TAG_PATIENT_BIRTH_DATE:
            elem.value = ""
            counters.tags_remapped += 1
            continue
        if tag == _TAG_PATIENT_SEX:
            if not policy.retain_patient_characteristics:
                elem.value = ""
                counters.tags_remapped += 1
            continue
        if tag == _TAG_PATIENT_AGE:
            if policy.retain_patient_characteristics:
                agg = _aggregate_dicom_age(str(elem.value or ""))
                if agg is None:
                    del ds[tag]
                    counters.tags_stripped += 1
                elif agg != str(elem.value or "").strip().upper():
                    elem.value = agg
                    counters.tags_remapped += 1
            else:
                del ds[tag]
                counters.tags_stripped += 1
            continue
        if tag in _PATIENT_CHAR_REMOVE_TAGS:
            if not policy.retain_patient_characteristics:
                del ds[tag]
                counters.tags_stripped += 1
            continue

        # 9. Date tags (shift if 113107 enabled, else zero Type-2 / remove Type-3).
        if tag in _ALL_SHIFTED_DATE_TAGS:
            raw_val = str(elem.value).strip() if elem.value is not None else ""
            if policy.retain_modified_dates and date_offset is not None and raw_val:
                shifted = (
                    _shift_dicom_datetime(raw_val, date_offset)
                    if elem.VR == "DT"
                    else _shift_dicom_date(raw_val, date_offset)
                )
                if shifted is not None:
                    elem.value = shifted
                    counters.tags_remapped += 1
                    continue
            if tag in _DATE_TAGS_ZERO_ON_DROP:
                elem.value = ""
                counters.tags_remapped += 1
            else:
                del ds[tag]
                counters.tags_stripped += 1
            continue

        # 10. Zero-length Type 2 tags.
        if tag in _ZERO_TAGS:
            elem.value = ""
            counters.tags_remapped += 1
            continue

        # 11. Remove (X) tags.
        if tag in _REMOVE_TAGS:
            del ds[tag]
            counters.tags_stripped += 1
            continue

    # Ensure top-level PatientID exists and matches pseudonym even if originally absent.
    if is_top_level:
        if _TAG_PATIENT_ID not in ds:
            ds.PatientID = pseudo_patient_id
            counters.tags_remapped += 1
        if _TAG_PATIENT_NAME not in ds:
            ds.PatientName = ""
            counters.tags_remapped += 1


def _stamp_deid_metadata(
    ds: Dataset,
    *,
    policy: DeidPolicy,
    patient_identity_removed: Literal["YES", "NO"],
) -> None:
    codes = policy.cid_7050_codes()
    ds[_TAG_PATIENT_IDENTITY_REMOVED] = pydicom.DataElement(
        _TAG_PATIENT_IDENTITY_REMOVED, "CS", patient_identity_removed
    )
    # VR LO enforces max 64 chars per item; keep each entry concise without mid-code slicing.
    method_items: list[str] = ["PS3.15 Annex E Basic Profile"]
    chunk = "CID7050:"
    for code in codes:
        sep = "" if chunk.endswith(":") else ","
        candidate = f"{chunk}{sep}{code}"
        if len(candidate) > 64:
            method_items.append(chunk)
            chunk = f"CID7050:{code}"
        else:
            chunk = candidate
    method_items.append(chunk)
    method_items.append(
        "Pixel PHI attested verified; zero files quarantined"
        if patient_identity_removed == "YES"
        else "Header-only pass; pixel PHI not verified"
    )
    ds[_TAG_DEID_METHOD] = pydicom.DataElement(_TAG_DEID_METHOD, "LO", method_items)
    seq_items: list[Dataset] = []
    for code in codes:
        item = Dataset()
        item.CodeValue = code
        item.CodingSchemeDesignator = "DCM"
        item.CodeMeaning = DICOM_CID_7050_MEANINGS[code][:64]
        seq_items.append(item)
    ds[_TAG_DEID_METHOD_CODE_SEQ] = pydicom.DataElement(
        _TAG_DEID_METHOD_CODE_SEQ, "SQ", DicomSequence(seq_items)
    )


def _verify_scrubbed_dataset(
    ds: Dataset,
    *,
    policy: DeidPolicy,
    allowlist_with_creators: set[tuple[int, int]],
    expected_pir: Literal["YES", "NO"],
    raw_canaries: frozenset[str],
) -> None:
    """Fail-closed header verification confirming zero residual canaries or stripped groups."""
    actual_pir = optional_str(ds, "PatientIdentityRemoved")
    if actual_pir != expected_pir:
        raise ContractViolationError(
            f"Scrubbed DICOM (0012,0062) mismatch: expected '{expected_pir}', got {actual_pir!r}."
        )

    def _walk(node: Dataset) -> None:
        for elem in node:
            tag = elem.tag
            if tag == _TAG_PIXEL_DATA:
                continue
            group = tag.group
            elem_num = tag.element
            if (
                policy.strip_private_tags
                and group % 2 == 1
                and group >= 0x0009
                and not (
                    policy.retain_safe_private and (group, elem_num) in allowlist_with_creators
                )
            ):
                raise ContractViolationError(
                    "Post-scrub verification failed: non-allowlisted private tag remained."
                )
            if policy.strip_overlays and 0x6000 <= group <= 0x60FF and group % 2 == 0:
                raise ContractViolationError(
                    "Post-scrub verification failed: 60xx overlay tag remained."
                )
            if policy.strip_curves and 0x5000 <= group <= 0x50FF and group % 2 == 0:
                raise ContractViolationError(
                    "Post-scrub verification failed: 50xx curve tag remained."
                )
            if elem.VR == "SQ":
                for item in cast(Sequence[Dataset], elem.value):
                    _walk(item)
                continue
            if elem.value is None or isinstance(elem.value, bytes | bytearray):
                continue
            text = str(elem.value)
            if not text:
                continue
            lowered = text.lower()
            for token in raw_canaries:
                if len(token) >= 4 and token.lower() in lowered:
                    raise ContractViolationError(
                        "Post-scrub verification failed: raw identifier canary remained in header."
                    )

    file_meta = getattr(ds, "file_meta", None)
    if file_meta is not None:
        for fm_tag in _FILE_META_REMOVE_TAGS:
            if fm_tag in file_meta:
                raise ContractViolationError(
                    "Post-scrub verification failed: identifying file_meta tag remained."
                )
        for fm_elem in file_meta:
            if fm_elem.value is None or isinstance(fm_elem.value, bytes | bytearray):
                continue
            fm_text = str(fm_elem.value).lower()
            for token in raw_canaries:
                if len(token) >= 4 and token.lower() in fm_text:
                    raise ContractViolationError(
                        "Post-scrub verification failed: raw identifier canary remained in "
                        "file_meta."
                    )

    _walk(ds)


def _classify_quarantine(
    ds: Dataset,
    *,
    policy: DeidPolicy,
) -> tuple[str, str] | None:
    """Return ``(reason_code, reason_message)`` if the instance must be quarantined."""
    modality = (optional_str(ds, "Modality") or "UNKNOWN").upper()
    sop_class_uid = optional_str(ds, "SOPClassUID") or ""
    burned_in = (optional_str(ds, "BurnedInAnnotation") or "").upper()

    if burned_in == "YES":
        return (
            "burned_in_annotation_yes",
            f"Quarantined {modality} instance: (0028,0301) BurnedInAnnotation is 'YES'.",
        )

    high_risk_mod = modality in policy.quarantine_high_risk_modalities
    sop_risk_mod = _HIGH_RISK_SOP_CLASS_UIDS.get(sop_class_uid)
    if high_risk_mod or sop_risk_mod is not None:
        eff_mod = sop_risk_mod or modality
        if not burned_in:
            return (
                "burned_in_annotation_missing_high_risk",
                f"Quarantined high-risk {eff_mod} instance: BurnedInAnnotation is absent.",
            )
        return (
            f"high_risk_modality_{eff_mod.lower()}",
            f"Quarantined high-risk {eff_mod} instance by default fail-closed policy.",
        )

    return None


def _write_file_atomic(ds: FileDataset, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pydicom.dcmwrite(  # pyright: ignore[reportUnknownMemberType]  # pydicom PathLike typing
            tmp_path,
            ds,
            enforce_file_format=True,
        )
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _commit_staged_dir(staging: Path, target: Path, *, overwrite: bool) -> None:
    if target.exists():
        if not target.is_dir():
            raise InputError("DICOM output_dir exists and is not a directory.")
        if not overwrite:
            raise InputError("DICOM output_dir already exists (pass overwrite=True).")
        backup = Path(tempfile.mkdtemp(prefix=f".{target.name}.bak.", dir=target.parent))
        backup.rmdir()
        target.rename(backup)
        try:
            staging.rename(target)
        except Exception:
            if backup.exists() and not target.exists():
                backup.rename(target)
            raise
        shutil.rmtree(backup, ignore_errors=True)
    else:
        staging.rename(target)


def deidentify_dicom_directory(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    registry: PseudonymRegistry,
    policy: DeidPolicy | None = None,
    quarantine_dir: str | Path | None = None,
    recursive: bool = True,
    overwrite: bool = False,
) -> DicomDeidResult:
    """De-identify a directory of DICOM files using PS3.15 Annex E and fail-closed quarantine.

    Preserves pixel data, ``RescaleSlope``/``RescaleIntercept``, ``DoseGridScaling``,
    ``GridFrameOffsetVector``, and spatial geometry tags while remapping the full
    Study/Series/SOP/FrameOfReference UID graph coherently via ``registry``.

    Parameters
    ----------
    input_dir : str | pathlib.Path
        Source directory containing DICOM Part-10 files.
    output_dir : str | pathlib.Path
        Clean output workspace directory for scrubbed DICOM files.
    registry : PseudonymRegistry
        Shared cross-modal pseudonym, date-offset, and UID-remapping registry.
    policy : DeidPolicy | None, optional
        De-identification profile options (defaults to :class:`DeidPolicy`).
    quarantine_dir : str | pathlib.Path | None, optional
        Optional directory (validated strictly outside ``output_dir`` and
        ``input_dir``) receiving copies of quarantined files named by SHA-256 prefix.
    recursive : bool, optional
        Recursively scan subdirectories of ``input_dir``. Defaults to ``True``.
    overwrite : bool, optional
        Allow atomically replacing an existing ``output_dir``. Defaults to ``False``.

    Returns
    -------
    DicomDeidResult
        Path-free counts, quarantined summaries, emitted file SHA-256 digests,
        and diagnostic/advisory findings.
    """
    cfg = policy if policy is not None else DeidPolicy()
    in_root = Path(input_dir).resolve()
    out_root = Path(output_dir).resolve(strict=False)

    if not in_root.exists() or not in_root.is_dir():
        raise InputError("DICOM input_dir does not exist or is not a directory.")
    if out_root == in_root or out_root.is_relative_to(in_root) or in_root.is_relative_to(out_root):
        raise ContractViolationError(
            "DICOM output_dir must be strictly separated from input_dir "
            "(cannot be equal to, inside, or an ancestor of input_dir)."
        )
    if out_root.exists() and not out_root.is_dir():
        raise InputError("DICOM output_dir exists and is not a directory.")
    if out_root.exists() and not overwrite:
        raise InputError("DICOM output_dir already exists (pass overwrite=True).")

    q_root: Path | None = None
    if quarantine_dir is not None:
        q_root = Path(quarantine_dir).resolve(strict=False)
        if q_root == out_root or q_root.is_relative_to(out_root) or out_root.is_relative_to(q_root):
            raise ContractViolationError(
                "quarantine_dir must be strictly separated outside output_dir."
            )
        if q_root == in_root or q_root.is_relative_to(in_root) or in_root.is_relative_to(q_root):
            raise ContractViolationError(
                "quarantine_dir must be strictly separated from input_dir."
            )

    iterator = sorted(in_root.rglob("*") if recursive else in_root.iterdir())
    allowlist_with_creators = _build_allowlist_with_creators(cfg.safe_private_allowlist)

    # Pass 1: discover, classify quarantine, and collect raw canaries.
    candidates: list[_CandidateFile] = []
    quarantined_items: list[QuarantinedItem] = []
    newly_copied_quarantine: list[Path] = []
    raw_canary_set: set[str] = set()
    n_files_scanned = 0
    facial_anatomy_detected = False
    missing_patient_id_count = 0

    for path in iterator:
        if not path.is_file():
            continue
        try:
            ds_hdr = read_dicom_file(path, stop_before_pixels=True)
            # Treat truncated/malformed Part-10 files lacking core SOPClassUID as corrupt.
            if not optional_str(ds_hdr, "SOPClassUID"):
                raise InputError("DICOM dataset is missing required SOPClassUID.")
        except Exception:
            if _looks_like_dicom(path):
                n_files_scanned += 1
                digest = sha256_file(path)
                copied = False
                q_filename: str | None = None
                if q_root is not None:
                    q_filename = f"{digest[:16]}.dcm"
                    dst_q = q_root / q_filename
                    if not dst_q.exists():
                        _copy_file_atomic(path, dst_q)
                        newly_copied_quarantine.append(dst_q)
                    copied = True
                quarantined_items.append(
                    QuarantinedItem(
                        sha256=digest,
                        modality="UNKNOWN",
                        reason_code="unreadable_or_corrupt_dicom",
                        reason="Quarantined unreadable or corrupt DICOM file.",
                        copied_to_quarantine=copied,
                        quarantine_filename=q_filename,
                    )
                )
            continue
        n_files_scanned += 1
        digest = sha256_file(path)
        modality = (optional_str(ds_hdr, "Modality") or "UNKNOWN").upper()
        _collect_raw_canaries(ds_hdr, raw_canary_set, policy=cfg)

        q_reason = _classify_quarantine(ds_hdr, policy=cfg)
        if q_reason is not None:
            reason_code, reason_msg = q_reason
            copied = False
            q_filename = None
            if q_root is not None:
                q_filename = f"{digest[:16]}.dcm"
                dst_q = q_root / q_filename
                if not dst_q.exists():
                    _copy_file_atomic(path, dst_q)
                    newly_copied_quarantine.append(dst_q)
                copied = True
            quarantined_items.append(
                QuarantinedItem(
                    sha256=digest,
                    modality=modality,
                    reason_code=reason_code,
                    reason=reason_msg,
                    copied_to_quarantine=copied,
                    quarantine_filename=q_filename,
                )
            )
            continue

        raw_study = optional_str(ds_hdr, "StudyInstanceUID") or f"study:{digest[:16]}"
        raw_series = optional_str(ds_hdr, "SeriesInstanceUID") or f"series:{digest[:16]}"
        raw_sop = optional_str(ds_hdr, "SOPInstanceUID") or f"sop:{digest[:16]}"
        raw_pat = optional_str(ds_hdr, "PatientID")
        if not raw_pat:
            missing_patient_id_count += 1
            raw_pat = f"__missing_patient_study__:{raw_study}"
        hit_facial = cfg.check_facial_anatomy and _is_facial_anatomy(ds_hdr)
        if hit_facial:
            facial_anatomy_detected = True

        candidates.append(
            _CandidateFile(
                path=path,
                sha256=digest,
                modality=modality,
                raw_patient_id=raw_pat,
                raw_study_uid=raw_study,
                raw_series_uid=raw_series,
                raw_sop_uid=raw_sop,
                facial_anatomy_hit=hit_facial,
            )
        )

    # Sort deterministically for stable processing order.
    candidates.sort(
        key=lambda c: (c.raw_patient_id, c.raw_study_uid, c.raw_series_uid, c.raw_sop_uid, c.sha256)
    )

    # Determine truthful (0012,0062) BEFORE writing any file.
    patient_identity_removed: Literal["YES", "NO"] = (
        "YES" if (cfg.pixel_phi_verified and not quarantined_items and candidates) else "NO"
    )

    # Shuffle patient pseudonym assignment order via registry PRNG so sequential
    # PAT_0001..PAT_000N labels do not leak lexicographic order of raw IDs.
    unique_raw_patients = sorted({c.raw_patient_id for c in candidates})
    registry._rng.shuffle(unique_raw_patients)  # pyright: ignore[reportPrivateUsage]  # shared CSPRNG/seeded RNG
    for raw_pat in unique_raw_patients:
        registry.pseudonym_for_patient(raw_pat)

    # Pre-register UID graph across all clean candidates.
    series_index_map: dict[str, int] = {}
    series_inst_counter: dict[str, int] = {}
    study_uids_seen: set[str] = set()
    series_uids_seen: set[str] = set()

    for cand in candidates:
        new_study = registry.remap_uid(cand.raw_study_uid)
        new_series = registry.remap_uid(cand.raw_series_uid)
        registry.remap_uid(cand.raw_sop_uid)
        study_uids_seen.add(new_study)
        series_uids_seen.add(new_series)
        if new_series not in series_index_map:
            series_index_map[new_series] = len(series_index_map) + 1

    # Also fold any previously registered tokens from registry (e.g. shared CSV run).
    raw_canary_set.update(registry.raw_patient_tokens)
    raw_canary_set.update(registry.raw_uid_tokens)
    frozen_canaries = frozenset(raw_canary_set)

    # Pass 2: scrub and stage atomically.
    out_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=".pynumbra_deid_dcm_", dir=out_root.parent))
    counters = _ScrubCounters()
    emitted_files: dict[str, str] = {}

    try:
        for cand in candidates:
            ds = read_dicom_file(cand.path, stop_before_pixels=False)
            pseudo_pat = registry.pseudonym_for_patient(cand.raw_patient_id)
            date_offset = (
                registry.date_offset_days(cand.raw_patient_id)
                if cfg.retain_modified_dates
                else None
            )

            _scrub_dataset_recursive(
                ds,
                registry=registry,
                policy=cfg,
                allowlist_with_creators=allowlist_with_creators,
                pseudo_patient_id=pseudo_pat,
                date_offset=date_offset,
                canaries=frozen_canaries,
                counters=counters,
                is_top_level=True,
            )

            # Scrub file_meta identifying fields and sync MediaStorageSOPInstanceUID.
            file_meta = getattr(ds, "file_meta", None)
            if file_meta is not None:
                remapped_sop = optional_str(ds, "SOPInstanceUID")
                if remapped_sop:
                    file_meta.MediaStorageSOPInstanceUID = UID(remapped_sop)
                for fm_tag in _FILE_META_REMOVE_TAGS:
                    if fm_tag in file_meta:
                        del file_meta[fm_tag]
                        counters.tags_stripped += 1

            _stamp_deid_metadata(
                ds,
                policy=cfg,
                patient_identity_removed=patient_identity_removed,
            )
            _verify_scrubbed_dataset(
                ds,
                policy=cfg,
                allowlist_with_creators=allowlist_with_creators,
                expected_pir=patient_identity_removed,
                raw_canaries=frozen_canaries,
            )

            new_series_uid = registry.remap_uid(cand.raw_series_uid)
            s_idx = series_index_map[new_series_uid]
            inst_idx = series_inst_counter.get(new_series_uid, 0) + 1
            series_inst_counter[new_series_uid] = inst_idx
            safe_mod = re.sub(r"[^A-Z0-9]+", "", cand.modality) or "DCM"
            filename = f"{safe_mod}_S{s_idx:03d}_{inst_idx:04d}.dcm"
            out_file = staging_root / filename
            _write_file_atomic(ds, out_file)
            emitted_files[filename] = sha256_file(out_file)

        _commit_staged_dir(staging_root, out_root, overwrite=overwrite)
    except Exception:
        if staging_root.exists():
            shutil.rmtree(staging_root, ignore_errors=True)
        for q_copy in newly_copied_quarantine:
            q_copy.unlink(missing_ok=True)
        raise

    findings: list[Finding] = []
    if missing_patient_id_count:
        findings.append(
            Finding(
                code="dicom_missing_patient_id_scoped_to_study",
                severity="warning",
                message=(
                    f"{missing_patient_id_count} DICOM instance(s) omitted PatientID; "
                    "pseudonyms were scoped per StudyInstanceUID to avoid merging unrelated "
                    "patients."
                ),
            )
        )
    if quarantined_items:
        findings.append(
            Finding(
                code="dicom_high_risk_files_quarantined",
                severity="warning",
                message=(
                    f"Quarantined {len(quarantined_items)} high-risk or burned-in-annotation "
                    "DICOM file(s); they were excluded from the clean output workspace."
                ),
            )
        )
    if facial_anatomy_detected:
        findings.append(
            Finding(
                code="facial_anatomy_defacing_review_required",
                severity="warning",
                message=(
                    "Head/neck or facial anatomical descriptors detected; evaluate 3D surface "
                    "defacing and institutional approval before external image sharing."
                ),
            )
        )
    if cfg.retain_safe_private:
        findings.append(
            Finding(
                code="dicom_safe_private_retained",
                severity="info",
                message=(
                    f"Retained {len(cfg.safe_private_allowlist)} explicitly allowlisted "
                    "private DICOM tag(s) under CID 7050 code 113111."
                ),
            )
        )
    if cfg.retain_modified_dates:
        findings.append(
            Finding(
                code="dicom_modified_dates_retained",
                severity="info",
                message=(
                    "Retained shifted longitudinal dates under CID 7050 code 113107 using "
                    "per-patient random offsets."
                ),
            )
        )

    return DicomDeidResult(
        output_dir=out_root,
        n_files_scanned=n_files_scanned,
        n_files_written=len(emitted_files),
        n_cases=len(study_uids_seen),
        n_series=len(series_uids_seen),
        tags_stripped=counters.tags_stripped,
        tags_remapped=counters.tags_remapped,
        private_tags_stripped=counters.private_tags_stripped,
        overlay_groups_stripped=counters.overlay_groups_stripped,
        curve_groups_stripped=counters.curve_groups_stripped,
        patient_identity_removed=patient_identity_removed,
        quarantined_items=tuple(quarantined_items),
        emitted_files=dict(sorted(emitted_files.items())),
        findings=tuple(findings),
        raw_canary_tokens=tuple(sorted(raw_canary_set)),
    )
