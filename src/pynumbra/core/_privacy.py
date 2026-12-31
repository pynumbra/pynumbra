# SPDX-License-Identifier: Apache-2.0
"""Shared pure-stdlib outbound privacy scanning primitives.

Used by both ``pynumbra.artifacts.privacy_gate`` and ``pynumbra.viz.publication``
to maintain a single source of truth for leak-detection patterns without
violating package layering rules.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_ALLOWED_PSEUDONYM_PREFIXES",
    "DEFAULT_PSEUDONYM_ID_KEYS",
    "FORBIDDEN_PHI_KEYS_EXACT",
    "FORBIDDEN_PHI_KEYS_LOWER",
    "RawLeakMatch",
    "scan_string_for_leaks",
]

DEFAULT_ALLOWED_PSEUDONYM_PREFIXES: tuple[str, ...] = (
    "PAT_",
    "CASE_",
    "SITE_",
    "SUBJ_",
    "SAMPLE_",
    "ID_",
    "LES_",
)

DEFAULT_PSEUDONYM_ID_KEYS: tuple[str, ...] = (
    "patient_id",
    "subject_id",
    "participant_id",
    "case_id",
    "duplicate_case_ids",
    "cross_site_patient_ids",
)

FORBIDDEN_PHI_KEYS_EXACT: frozenset[str] = frozenset(
    {
        "PatientName",
        "PatientID",
        "PatientBirthDate",
        "PatientSex",
        "PatientAge",
        "OtherPatientIDs",
        "StudyDate",
        "SeriesDate",
        "AcquisitionDate",
        "InstitutionName",
        "ReferringPhysicianName",
        "AccessionNumber",
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "SOPInstanceUID",
        "FrameOfReferenceUID",
        "MedicalRecordNumber",
        "MRN",
        "SSN",
        "Email",
        "PhoneNumber",
    }
)

FORBIDDEN_PHI_KEYS_LOWER: frozenset[str] = frozenset(
    {
        "patientname",
        "patient_name",
        "patientid",
        "patientbirthdate",
        "patient_birth_date",
        "date_of_birth",
        "dob",
        "studydate",
        "study_date",
        "seriesdate",
        "series_date",
        "institutionname",
        "institution_name",
        "referringphysicianname",
        "referring_physician_name",
        "accessionnumber",
        "accession_number",
        "studyinstanceuid",
        "seriesinstanceuid",
        "sopinstanceuid",
        "mrn",
        "medical_record_number",
        "ssn",
        "social_security_number",
        "email",
        "email_address",
        "phone",
        "phone_number",
    }
)

# Host filesystem paths (Unix home/user/temp dirs and Windows drive paths).
_HOST_PATH_RE = re.compile(
    r"(?:^|[\s\"'(\[:=,;<>/\\])"
    r"(?:"
    r"/(?:Users|home)/[^\s\"'<>|),;\]]+"
    r"|/private/var/[^\s\"'<>|),;\]]+"
    r"|/var/folders/[^\s\"'<>|),;\]]+"
    r"|[A-Za-z]:\\[^\s\"'<>|),;\]]+"
    r")"
)

# Raw DICOM UID prefixes (ISO/IEEE 1.2.840.* and UUID-derived 2.25.*).
_DICOM_UID_RE = re.compile(
    r"(?<![A-Za-z0-9.])(?:1\.2\.840\.\d+(?:\.\d+)+|2\.25\.\d{10,})(?![A-Za-z0-9.])"
)

# ISO calendar dates YYYY-MM-DD (avoid matching inside longer digit/hex tokens).
_ISO_DATE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])(?![A-Za-z0-9])"
)

# Email addresses.
_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Phone numbers (North American / international punctuated formats).
_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9.])"
    r"(?:\+?1[-.\s])?(?:\(\d{3}\)[-.\s]?\d{3}[-.\s]\d{4}|\d{3}[-.\s]\d{3}[-.\s]\d{4})"
    r"(?![A-Za-z0-9.])"
)

# US SSN patterns (excluding impossible area/group/serial zeros and 666/9xx).
_SSN_RE = re.compile(
    r"(?<![A-Za-z0-9.])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![A-Za-z0-9.])"
)

# Explicitly labeled MRN / raw Patient ID text leaks.
_LABELED_MRN_RE = re.compile(
    r"\b(?:MRN|Medical\s+Record\s+Number|Patient\s*ID)\s*[:=#]\s*[A-Za-z0-9-]{4,}\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RawLeakMatch:
    """Count of redacted leak pattern matches found in a single string.

    Never stores the matched raw sensitive text.
    """

    code: str
    count: int
    message: str


def scan_string_for_leaks(
    text: str,
    *,
    allow_host_paths: bool = False,
    check_dicom_uids: bool = True,
    allow_iso_dates: bool = False,
    check_contact_info: bool = True,
    extra_forbidden_terms: Sequence[str] = (),
) -> tuple[RawLeakMatch, ...]:
    """Scan ``text`` for outbound privacy leaks without retaining matched values.

    Parameters
    ----------
    text : str
        UTF-8 text string to inspect.
    allow_host_paths : bool, optional
        When ``False`` (default), flag Unix ``/Users/...``, ``/home/...``,
        ``/var/folders/...``, ``/private/var/...``, and Windows drive paths.
    check_dicom_uids : bool, optional
        When ``True`` (default), flag ``1.2.840.*`` and ``2.25.*`` DICOM UIDs.
    allow_iso_dates : bool, optional
        When ``False`` (default), flag ISO calendar dates (``YYYY-MM-DD``).
    check_contact_info : bool, optional
        When ``True`` (default), flag email addresses, phone numbers, SSNs, and
        explicitly labeled MRN / Patient ID strings.
    extra_forbidden_terms : Sequence[str], optional
        Optional additional literal substrings to block (case-insensitive).

    Returns
    -------
    tuple[RawLeakMatch, ...]
        Redacted violation summaries ordered deterministically by static code.
    """
    if not text:
        return ()

    matches: list[RawLeakMatch] = []

    if not allow_host_paths:
        n_paths = len(_HOST_PATH_RE.findall(text))
        if n_paths > 0:
            matches.append(
                RawLeakMatch(
                    code="privacy_host_path_detected",
                    count=n_paths,
                    message="Host filesystem path detected in outbound artifact (value redacted).",
                )
            )

    if check_dicom_uids:
        n_uids = len(_DICOM_UID_RE.findall(text))
        if n_uids > 0:
            matches.append(
                RawLeakMatch(
                    code="privacy_dicom_uid_detected",
                    count=n_uids,
                    message="Raw DICOM UID prefix detected in outbound artifact (value redacted).",
                )
            )

    if not allow_iso_dates:
        n_dates = len(_ISO_DATE_RE.findall(text))
        if n_dates > 0:
            matches.append(
                RawLeakMatch(
                    code="privacy_iso_date_detected",
                    count=n_dates,
                    message="ISO calendar date detected in outbound artifact (value redacted).",
                )
            )

    if check_contact_info:
        n_emails = len(_EMAIL_RE.findall(text))
        if n_emails > 0:
            matches.append(
                RawLeakMatch(
                    code="privacy_email_detected",
                    count=n_emails,
                    message="Email address pattern detected in outbound artifact (value redacted).",
                )
            )
        n_phones = len(_PHONE_RE.findall(text))
        if n_phones > 0:
            matches.append(
                RawLeakMatch(
                    code="privacy_phone_detected",
                    count=n_phones,
                    message="Phone number pattern detected in outbound artifact (value redacted).",
                )
            )
        n_ssns = len(_SSN_RE.findall(text))
        if n_ssns > 0:
            matches.append(
                RawLeakMatch(
                    code="privacy_ssn_detected",
                    count=n_ssns,
                    message="SSN pattern detected in outbound artifact (value redacted).",
                )
            )
        n_mrn = len(_LABELED_MRN_RE.findall(text))
        if n_mrn > 0:
            matches.append(
                RawLeakMatch(
                    code="privacy_non_pseudonymous_id",
                    count=n_mrn,
                    message=(
                        "Labeled raw patient identifier or MRN detected in outbound artifact "
                        "(value redacted)."
                    ),
                )
            )

    if extra_forbidden_terms:
        lowered = text.lower()
        n_terms = sum(1 for term in extra_forbidden_terms if term and term.lower() in lowered)
        if n_terms > 0:
            matches.append(
                RawLeakMatch(
                    code="privacy_forbidden_term_detected",
                    count=n_terms,
                    message=(
                        "Configured forbidden term detected in outbound artifact (value redacted)."
                    ),
                )
            )

    return tuple(matches)
