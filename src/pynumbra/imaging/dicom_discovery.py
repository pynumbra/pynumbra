# SPDX-License-Identifier: Apache-2.0
"""DICOM directory scanning and series discovery."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from pydicom.errors import InvalidDicomError
from pydicom.uid import UID

from pynumbra.errors import InputError, SeriesSelectionError, UnsupportedInputError
from pynumbra.imaging._tags import optional_int, optional_str, read_dicom_file
from pynumbra.imaging.tcia import is_tcia_manifest

__all__ = [
    "CT_IMAGE_STORAGE_UID",
    "MR_IMAGE_STORAGE_UID",
    "PT_IMAGE_STORAGE_UID",
    "SEG_STORAGE_UID",
    "DicomSeriesSummary",
    "SeriesDiscovery",
    "discover_dicom_series",
]

CT_IMAGE_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.2"
MR_IMAGE_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.4"
PT_IMAGE_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.128"
SEG_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.66.4"
_DICOMDIR_SOP_CLASS_UID = "1.2.840.10008.1.3.10"


def _series_key(series_instance_uid: str) -> str:
    return hashlib.sha256(series_instance_uid.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class DicomSeriesSummary:
    """Summary of a single discovered DICOM series.

    Parameters
    ----------
    series_key : str
        12-character pseudonymous SHA-256 prefix derived from ``series_instance_uid``.
    series_instance_uid : str
        DICOM ``SeriesInstanceUID`` (kept in memory; excluded from sanitized reports).
    study_instance_uid : str | None
        DICOM ``StudyInstanceUID`` if present.
    modality : str
        DICOM ``Modality`` string, or ``"UNKNOWN"`` if absent.
    sop_class_uid : str
        Representative ``SOPClassUID`` string, or ``""`` if absent.
    sop_class_name : str
        Human-readable DICOM SOP Class name.
    n_instances : int
        Number of files belonging to this series.
    files : tuple[pathlib.Path, ...]
        Sorted tuple of file paths belonging to this series.
    rows : int | None
        Consistent image row count, or ``None`` if absent or inconsistent across files.
    columns : int | None
        Consistent image column count, or ``None`` if absent or inconsistent across files.
    n_frames : int | None, optional
        Consistent ``NumberOfFrames`` count (e.g., multi-frame ``RTDOSE`` or ``SEG``),
        or ``None`` if absent or inconsistent across files.
    """

    series_key: str
    series_instance_uid: str
    study_instance_uid: str | None
    modality: str
    sop_class_uid: str
    sop_class_name: str
    n_instances: int
    files: tuple[Path, ...]
    rows: int | None
    columns: int | None
    n_frames: int | None = None


@dataclass(frozen=True)
class SeriesDiscovery:
    """Result of scanning a directory for DICOM series.

    Parameters
    ----------
    series : tuple[DicomSeriesSummary, ...]
        Discovered series sorted by ``(modality, series_key)``.
    skipped : tuple[tuple[pathlib.Path, str], ...]
        Files skipped during discovery along with a machine-readable reason.
    """

    series: tuple[DicomSeriesSummary, ...]
    skipped: tuple[tuple[Path, str], ...]

    def ct_image_series(self) -> tuple[DicomSeriesSummary, ...]:
        """Return discovered series with modality ``"CT"`` and CT Image Storage SOP class."""
        return tuple(
            item
            for item in self.series
            if item.modality == "CT" and item.sop_class_uid == CT_IMAGE_STORAGE_UID
        )

    def mr_image_series(self) -> tuple[DicomSeriesSummary, ...]:
        """Return discovered series with modality ``"MR"`` and MR Image Storage SOP class."""
        return tuple(
            item
            for item in self.series
            if item.modality == "MR" and item.sop_class_uid == MR_IMAGE_STORAGE_UID
        )

    def pt_image_series(self) -> tuple[DicomSeriesSummary, ...]:
        """Return discovered series with modality ``"PT"`` and PET Image Storage SOP class."""
        return tuple(
            item
            for item in self.series
            if item.modality == "PT" and item.sop_class_uid == PT_IMAGE_STORAGE_UID
        )

    def seg_series(self) -> tuple[DicomSeriesSummary, ...]:
        """Return discovered series with modality ``"SEG"`` and Segmentation Storage SOP class."""
        return tuple(
            item
            for item in self.series
            if item.modality == "SEG" and item.sop_class_uid == SEG_STORAGE_UID
        )

    def find(self, selector: str) -> DicomSeriesSummary:
        """Find a single series by exact ``SeriesInstanceUID`` or ``series_key`` prefix.

        Parameters
        ----------
        selector : str
            Full ``SeriesInstanceUID`` or a ``series_key`` prefix of at least 6 hex chars.

        Returns
        -------
        DicomSeriesSummary
            The uniquely matching series.

        Raises
        ------
        SeriesSelectionError
            If no series matches or multiple series match the selector.
        """
        exact_uid = [item for item in self.series if item.series_instance_uid == selector]
        if len(exact_uid) == 1:
            return exact_uid[0]

        if len(selector) < 6:
            raise SeriesSelectionError(
                "Series selector prefix must be at least 6 characters "
                "(or a full SeriesInstanceUID).",
                candidates=tuple(item.series_key for item in self.series),
            )

        matches = [item for item in self.series if item.series_key.startswith(selector)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise SeriesSelectionError(
                f"Ambiguous series selector '{selector}' matched {len(matches)} series.",
                candidates=tuple(item.series_key for item in matches),
            )
        raise SeriesSelectionError(
            f"No discovered series matched selector '{selector}'.",
            candidates=tuple(item.series_key for item in self.series),
        )


def _consistent_dim(values: list[int | None]) -> int | None:
    if not values or any(v is None for v in values):
        return None
    unique = set(values)
    if len(unique) != 1:
        return None
    return values[0]


def discover_dicom_series(
    directory: str | Path,
    *,
    recursive: bool = False,
) -> SeriesDiscovery:
    """Scan a directory for DICOM Part-10 series without loading pixel data.

    Files without a DICOM Part-10 preamble are skipped with reason
    ``"not_dicom_part10"`` rather than forced open.

    Parameters
    ----------
    directory : str | pathlib.Path
        Directory to scan.
    recursive : bool, optional
        Whether to descend into subdirectories. Defaults to ``False``.

    Returns
    -------
    SeriesDiscovery
        Discovered series summaries and skipped file reasons.

    Raises
    ------
    InputError
        If ``directory`` does not exist or is not a directory.
    """
    root = Path(directory)
    if not root.exists():
        raise InputError(f"Directory does not exist: {root}")
    if not root.is_dir():
        if root.is_file() and is_tcia_manifest(root):
            raise UnsupportedInputError(
                f"'{root.name}' looks like a TCIA manifest file, not a DICOM directory. "
                "Download it first with `download_tcia_manifest(...)` or run "
                "`pynumbra discover <manifest>` / `pynumbra tcia download <manifest>`."
            )
        raise InputError(f"Path is not a directory: {root}")

    candidates = sorted(
        (p for p in (root.rglob("*") if recursive else root.iterdir()) if p.is_file()),
        key=str,
    )

    skipped: list[tuple[Path, str]] = []
    grouped: dict[
        str, list[tuple[Path, str | None, str, str, int | None, int | None, int | None]]
    ] = {}

    for path in candidates:
        rel_parts = path.relative_to(root).parts
        if any(part.startswith(".") for part in rel_parts):
            skipped.append((path, "hidden"))
            continue

        try:
            ds = read_dicom_file(path, stop_before_pixels=True)
        except InvalidDicomError:
            skipped.append((path, "not_dicom_part10"))
            continue
        except Exception as exc:
            skipped.append((path, f"unreadable:{type(exc).__name__}"))
            continue

        sop_class_uid = optional_str(ds, "SOPClassUID") or ""
        if sop_class_uid == _DICOMDIR_SOP_CLASS_UID:
            skipped.append((path, "dicomdir"))
            continue

        series_uid = optional_str(ds, "SeriesInstanceUID")
        if series_uid is None:
            skipped.append((path, "no_series_uid"))
            continue

        study_uid = optional_str(ds, "StudyInstanceUID")
        modality = optional_str(ds, "Modality") or "UNKNOWN"
        try:
            rows = optional_int(ds, "Rows")
            cols = optional_int(ds, "Columns")
            n_frames = optional_int(ds, "NumberOfFrames")
        except InputError:
            rows = None
            cols = None
            n_frames = None

        grouped.setdefault(series_uid, []).append(
            (path, study_uid, modality, sop_class_uid, rows, cols, n_frames)
        )

    summaries: list[DicomSeriesSummary] = []
    for series_uid, records in grouped.items():
        records_sorted = sorted(records, key=lambda rec: str(rec[0]))
        files = tuple(rec[0] for rec in records_sorted)
        study_uids = {rec[1] for rec in records_sorted if rec[1] is not None}
        study_uid = next(iter(study_uids)) if len(study_uids) == 1 else None
        modalities = {rec[2] for rec in records_sorted}
        modality = next(iter(modalities)) if len(modalities) == 1 else "MIXED"
        sop_uids = {rec[3] for rec in records_sorted if rec[3]}
        sop_uid = next(iter(sop_uids)) if len(sop_uids) == 1 else ""
        sop_name = UID(sop_uid).name if sop_uid else "Mixed/Unknown"
        rows = _consistent_dim([rec[4] for rec in records_sorted])
        cols = _consistent_dim([rec[5] for rec in records_sorted])
        n_frames = _consistent_dim([rec[6] for rec in records_sorted])

        summaries.append(
            DicomSeriesSummary(
                series_key=_series_key(series_uid),
                series_instance_uid=series_uid,
                study_instance_uid=study_uid,
                modality=modality,
                sop_class_uid=sop_uid,
                sop_class_name=sop_name,
                n_instances=len(files),
                files=files,
                rows=rows,
                columns=cols,
                n_frames=n_frames,
            )
        )

    summaries.sort(key=lambda item: (item.modality, item.series_key))
    skipped.sort(key=lambda item: str(item[0]))
    return SeriesDiscovery(series=tuple(summaries), skipped=tuple(skipped))
