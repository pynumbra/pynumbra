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
    "DicomCaseGroup",
    "DicomSeriesSummary",
    "SeriesDiscovery",
    "discover_dicom_series",
    "group_dicom_cases",
]

CT_IMAGE_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.2"
MR_IMAGE_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.4"
PT_IMAGE_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.128"
SEG_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.66.4"
_DICOMDIR_SOP_CLASS_UID = "1.2.840.10008.1.3.10"
_PRIMARY_MODALITIES: tuple[str, ...] = ("CT", "MR", "PT")


def _short_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def _series_key(series_instance_uid: str) -> str:
    return _short_hash(series_instance_uid)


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
    patient_key : str | None, optional
        12-character SHA-256 prefix derived from normalized ``PatientID`` (raw PHI is
        never retained). Defaults to ``None``.
    study_key : str | None, optional
        12-character SHA-256 prefix derived from ``StudyInstanceUID``. Defaults to ``None``.
    frame_of_reference_key : str | None, optional
        12-character SHA-256 prefix derived from ``FrameOfReferenceUID``. Defaults to ``None``.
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
    patient_key: str | None = None
    study_key: str | None = None
    frame_of_reference_key: str | None = None


@dataclass(frozen=True)
class DicomCaseGroup:
    """Anonymized, deterministic case/study grouping of discovered DICOM series.

    Contains zero raw ``PatientID``, ``PatientName``, DICOM UIDs, or local file paths.

    Parameters
    ----------
    case_id : str
        Deterministic anonymized case identifier (e.g., ``"CASE_001"``).
    patient_id : str
        Deterministic anonymized patient cluster identifier (e.g., ``"PAT_001"``).
        Multiple studies sharing the same hashed ``patient_key`` share the same
        ``patient_id``.
    patient_key : str | None
        Hashed 12-character ``PatientID`` digest, or ``None`` if absent/inconsistent.
    study_key : str | None
        Hashed 12-character ``StudyInstanceUID`` digest, or ``None`` if absent/inconsistent.
    series : tuple[DicomSeriesSummary, ...]
        Series assigned to this case/study group, sorted by ``(modality, series_key)``.
    modalities : tuple[str, ...]
        Sorted distinct uppercase modalities present in this group.
    modality_counts : dict[str, int]
        Count of series per modality.
    primary_series_count : int
        Number of conventional primary imaging series (``CT``, ``MR``, or ``PT``).
    total_instances : int
        Total DICOM file instances across all series in the group.
    primary_slices : int | None
        Instance count of the recommended primary series, or ``None`` if not loadable.
    recommended_ct_series : str | None
        Recommended primary ``CT``/``MR``/``PT`` ``series_key``, or ``None``.
    recommended_rtstruct_series : str | None
        Recommended ``RTSTRUCT`` ``series_key`` paired to the primary series, or ``None``.
    recommended_rtdose_series : str | None
        Recommended ``RTDOSE`` ``series_key`` paired to the primary series, or ``None``.
    recommended_seg_series : str | None
        Recommended ``SEG`` ``series_key`` paired to the primary series, or ``None``.
    pairing_hints : tuple[str, ...]
        Short non-PHI pairing diagnostics describing frame-of-reference alignment or
        multi-series ambiguity.
    loadable : bool
        ``True`` when at least one ``CT``, ``MR``, or ``PT`` primary series is present.
    unloaded_reason : str | None
        Human-readable reason when ``loadable`` is ``False``.
    """

    case_id: str
    patient_id: str
    patient_key: str | None
    study_key: str | None
    series: tuple[DicomSeriesSummary, ...]
    modalities: tuple[str, ...]
    modality_counts: dict[str, int]
    primary_series_count: int
    total_instances: int
    primary_slices: int | None
    recommended_ct_series: str | None
    recommended_rtstruct_series: str | None
    recommended_rtdose_series: str | None
    recommended_seg_series: str | None
    pairing_hints: tuple[str, ...]
    loadable: bool
    unloaded_reason: str | None = None

    def to_sanitized_dict(self) -> dict[str, object]:
        """Return a JSON-safe, identifier-free dictionary with zero PHI or paths."""
        return {
            "case_id": self.case_id,
            "patient_id": self.patient_id,
            "patient_key": self.patient_key,
            "study_key": self.study_key,
            "modalities": list(self.modalities),
            "modality_counts": dict(self.modality_counts),
            "primary_series_count": self.primary_series_count,
            "total_instances": self.total_instances,
            "primary_slices": self.primary_slices,
            "recommended_series": {
                "ct_series": self.recommended_ct_series,
                "rtstruct_series": self.recommended_rtstruct_series,
                "rtdose_series": self.recommended_rtdose_series,
                "seg_series": self.recommended_seg_series,
            },
            "pairing_hints": list(self.pairing_hints),
            "loadable": self.loadable,
            "unloaded_reason": self.unloaded_reason,
            "series": [
                {
                    "series_key": s.series_key,
                    "modality": s.modality,
                    "n_instances": s.n_instances,
                    "rows": s.rows,
                    "columns": s.columns,
                    "sop_class_name": s.sop_class_name,
                    "frame_of_reference_key": s.frame_of_reference_key,
                }
                for s in self.series
            ],
        }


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
        str,
        list[
            tuple[
                Path,
                str | None,
                str,
                str,
                int | None,
                int | None,
                str | None,
                str | None,
            ]
        ],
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
        raw_patient_id = optional_str(ds, "PatientID")
        # Immediately hash PatientID so raw PHI is never retained in memory on summaries.
        patient_key = (
            _short_hash(raw_patient_id.strip().upper())
            if raw_patient_id is not None and raw_patient_id.strip()
            else None
        )
        raw_for_uid = optional_str(ds, "FrameOfReferenceUID")
        for_key = _short_hash(raw_for_uid) if raw_for_uid is not None else None
        try:
            rows = optional_int(ds, "Rows")
            cols = optional_int(ds, "Columns")
        except InputError:
            rows = None
            cols = None

        grouped.setdefault(series_uid, []).append(
            (path, study_uid, modality, sop_class_uid, rows, cols, patient_key, for_key)
        )

    summaries: list[DicomSeriesSummary] = []
    for series_uid, records in grouped.items():
        records_sorted = sorted(records, key=lambda rec: str(rec[0]))
        files = tuple(rec[0] for rec in records_sorted)
        study_uids = {rec[1] for rec in records_sorted if rec[1] is not None}
        study_uid = next(iter(study_uids)) if len(study_uids) == 1 else None
        study_key = _short_hash(study_uid) if study_uid is not None else None
        modalities = {rec[2] for rec in records_sorted}
        modality = next(iter(modalities)) if len(modalities) == 1 else "MIXED"
        sop_uids = {rec[3] for rec in records_sorted if rec[3]}
        sop_uid = next(iter(sop_uids)) if len(sop_uids) == 1 else ""
        sop_name = UID(sop_uid).name if sop_uid else "Mixed/Unknown"
        rows = _consistent_dim([rec[4] for rec in records_sorted])
        cols = _consistent_dim([rec[5] for rec in records_sorted])
        patient_keys = {rec[6] for rec in records_sorted if rec[6] is not None}
        patient_key = next(iter(patient_keys)) if len(patient_keys) == 1 else None
        for_keys = {rec[7] for rec in records_sorted if rec[7] is not None}
        for_key = next(iter(for_keys)) if len(for_keys) == 1 else None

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
                patient_key=patient_key,
                study_key=study_key,
                frame_of_reference_key=for_key,
            )
        )

    summaries.sort(key=lambda item: (item.modality, item.series_key))
    skipped.sort(key=lambda item: str(item[0]))
    return SeriesDiscovery(series=tuple(summaries), skipped=tuple(skipped))


def _pick_preferred_aux(
    candidates: list[DicomSeriesSummary],
    primary: DicomSeriesSummary | None,
    *,
    label: str,
    hints: list[str],
) -> str | None:
    """Pick the best auxiliary series matching ``primary`` FrameOfReference when available."""
    if not candidates:
        return None
    if primary is not None and primary.frame_of_reference_key is not None:
        matched = [
            s for s in candidates if s.frame_of_reference_key == primary.frame_of_reference_key
        ]
        if matched:
            chosen = sorted(matched, key=lambda s: (-s.n_instances, s.series_key))[0]
            if len(candidates) > 1:
                hints.append(f"Multiple {label} series ({len(candidates)}); paired by matching FoR")
            return chosen.series_key
        chosen = sorted(candidates, key=lambda s: (-s.n_instances, s.series_key))[0]
        if any(
            s.frame_of_reference_key is not None
            and s.frame_of_reference_key != primary.frame_of_reference_key
            for s in candidates
        ):
            hints.append(f"{label} FoR differs from primary volume")
        if len(candidates) > 1:
            hints.append(f"Multiple {label} series ({len(candidates)}); explicit selection advised")
        return chosen.series_key
    chosen = sorted(candidates, key=lambda s: (-s.n_instances, s.series_key))[0]
    if len(candidates) > 1:
        hints.append(f"Multiple {label} series ({len(candidates)}); explicit selection advised")
    return chosen.series_key


def group_dicom_cases(discovery: SeriesDiscovery) -> tuple[DicomCaseGroup, ...]:
    """Group discovered DICOM series into deterministic, anonymized case/study bundles.

    Grouping uses only hashed SHA-256 keys (``patient_key``, ``study_key``,
    ``frame_of_reference_key``, or ``series_key``) so raw ``PatientID``,
    ``PatientName``, DICOM UIDs, and filesystem paths are never exposed or used
    to determine ordering.

    Parameters
    ----------
    discovery : SeriesDiscovery
        Output of :func:`discover_dicom_series`.

    Returns
    -------
    tuple[DicomCaseGroup, ...]
        Anonymized case/study groups sorted deterministically with IDs
        ``CASE_001``, ``CASE_002``, ... and patient cluster IDs ``PAT_001``, ...
    """
    if not discovery.series:
        return ()

    buckets: dict[str, list[DicomSeriesSummary]] = {}
    for item in discovery.series:
        if item.study_key is not None:
            sig = f"study:{item.patient_key or 'anon'}:{item.study_key}"
        elif item.patient_key is not None:
            sig = f"patient:{item.patient_key}"
        elif item.frame_of_reference_key is not None:
            sig = f"for:{item.frame_of_reference_key}"
        else:
            sig = f"series:{item.series_key}"
        buckets.setdefault(sig, []).append(item)

    sorted_sigs = sorted(buckets)
    width = max(3, len(str(len(sorted_sigs))))

    # Assign deterministic anonymized PAT_XXX IDs shared across studies of the same patient_key.
    unique_patient_keys = sorted(
        {s.patient_key for sig in sorted_sigs for s in buckets[sig] if s.patient_key is not None}
    )
    pat_width = max(3, len(str(max(1, len(unique_patient_keys) + len(sorted_sigs)))))
    patient_id_map: dict[str, str] = {
        pk: f"PAT_{idx:0{pat_width}d}" for idx, pk in enumerate(unique_patient_keys, start=1)
    }
    next_anon_pat = len(unique_patient_keys) + 1

    groups: list[DicomCaseGroup] = []
    for idx, sig in enumerate(sorted_sigs, start=1):
        series_list = sorted(buckets[sig], key=lambda s: (s.modality, s.series_key))
        case_id = f"CASE_{idx:0{width}d}"

        pkeys = {s.patient_key for s in series_list if s.patient_key is not None}
        group_pkey = next(iter(pkeys)) if len(pkeys) == 1 else None
        if group_pkey is not None:
            patient_id = patient_id_map[group_pkey]
        else:
            patient_id = f"PAT_{next_anon_pat:0{pat_width}d}"
            next_anon_pat += 1

        skeys = {s.study_key for s in series_list if s.study_key is not None}
        group_skey = next(iter(skeys)) if len(skeys) == 1 else None

        mod_counts: dict[str, int] = {}
        for s in series_list:
            mod = s.modality.upper()
            mod_counts[mod] = mod_counts.get(mod, 0) + 1
        modalities = tuple(sorted(mod_counts))
        mod_counts_sorted = {m: mod_counts[m] for m in modalities}

        primaries_by_mod = {
            mod: [s for s in series_list if s.modality.upper() == mod]
            for mod in _PRIMARY_MODALITIES
        }
        primary_all = [s for mod in _PRIMARY_MODALITIES for s in primaries_by_mod[mod]]

        hints: list[str] = []
        primary: DicomSeriesSummary | None = None
        for mod in _PRIMARY_MODALITIES:
            cands = primaries_by_mod[mod]
            if cands:
                primary = sorted(cands, key=lambda s: (-s.n_instances, s.series_key))[0]
                if len(cands) > 1:
                    hints.append(
                        f"Multiple {mod} series ({len(cands)}); defaults to largest series"
                    )
                break

        rt_cands = [s for s in series_list if s.modality.upper() == "RTSTRUCT"]
        dose_cands = [s for s in series_list if s.modality.upper() == "RTDOSE"]
        seg_cands = [
            s
            for s in series_list
            if s.modality.upper() == "SEG" and s.sop_class_uid == SEG_STORAGE_UID
        ]
        plan_cands = [s for s in series_list if s.modality.upper() == "RTPLAN"]

        rec_rt = _pick_preferred_aux(rt_cands, primary, label="RTSTRUCT", hints=hints)
        rec_dose = _pick_preferred_aux(dose_cands, primary, label="RTDOSE", hints=hints)
        rec_seg = _pick_preferred_aux(seg_cands, primary, label="SEG", hints=hints)

        if primary is None:
            loadable = False
            found_str = ", ".join(modalities) or "NONE"
            unloaded_reason: str | None = (
                f"No CT/MR/PT primary volume in study (found: {found_str})."
            )
            hints.append(unloaded_reason)
        else:
            loadable = True
            unloaded_reason = None
            pair_parts = [primary.modality.upper()]
            if rec_rt is not None:
                pair_parts.append("RTSTRUCT")
            if rec_dose is not None:
                pair_parts.append("RTDOSE")
            if rec_seg is not None:
                pair_parts.append("SEG")
            if plan_cands:
                pair_parts.append("RTPLAN")
            if len(pair_parts) > 1:
                for_matched = True
                for chosen_key in (rec_rt, rec_dose, rec_seg):
                    if chosen_key is None:
                        continue
                    chosen_s = next((s for s in series_list if s.series_key == chosen_key), None)
                    if (
                        chosen_s is not None
                        and primary.frame_of_reference_key is not None
                        and chosen_s.frame_of_reference_key is not None
                        and chosen_s.frame_of_reference_key != primary.frame_of_reference_key
                    ):
                        for_matched = False
                        break
                suffix = " (FoR matched)" if for_matched else " (check FoR alignment)"
                hints.insert(0, " + ".join(pair_parts) + suffix)
            else:
                hints.insert(0, f"{primary.modality.upper()} only (no RTSTRUCT/RTDOSE/SEG)")

        groups.append(
            DicomCaseGroup(
                case_id=case_id,
                patient_id=patient_id,
                patient_key=group_pkey,
                study_key=group_skey,
                series=tuple(series_list),
                modalities=modalities,
                modality_counts=mod_counts_sorted,
                primary_series_count=len(primary_all),
                total_instances=sum(s.n_instances for s in series_list),
                primary_slices=primary.n_instances if primary is not None else None,
                recommended_ct_series=primary.series_key if primary is not None else None,
                recommended_rtstruct_series=rec_rt,
                recommended_rtdose_series=rec_dose,
                recommended_seg_series=rec_seg,
                pairing_hints=tuple(hints),
                loadable=loadable,
                unloaded_reason=unloaded_reason,
            )
        )

    return tuple(groups)
