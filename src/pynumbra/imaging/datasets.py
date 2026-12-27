# SPDX-License-Identifier: Apache-2.0
"""Reusable public benchmark dataset loaders (cBioPortal JSON and OpenKBP CSV).

All loaders emit strictly pseudonymous IDs (``PAT_0000``, ``CASE_0000``) rather
than raw source cohort identifiers.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.findings import Finding
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.core.splits import CaseRecord
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "CBioportalCohort",
    "OpenKBPCase",
    "TabularCohort",
    "load_cbioportal_study_json",
    "load_cohort_csv",
    "load_openkbp_case_csv",
]

_MISSING_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "na",
        "n/a",
        "nan",
        "null",
        "none",
        "[not available]",
        "[discrepancy]",
        "unknown",
        ".",
    }
)


@dataclass(frozen=True, eq=False)
class CBioportalCohort:
    """Pseudonymized multi-omic and survival cohort parsed from a cBioPortal JSON bundle."""

    study_id: str
    sample_ids: tuple[str, ...]
    patient_ids: tuple[str, ...]
    clinical: FeatureTable
    mutations: FeatureTable
    transcriptomics: FeatureTable
    event_times_months: NDArray[np.float64]
    event_observed: NDArray[np.int64]
    case_records: tuple[CaseRecord, ...]
    findings: tuple[Finding, ...] = ()

    def __post_init__(self) -> None:
        """Freeze survival arrays and normalize findings tuple."""
        for name in ("event_times_months", "event_observed"):
            arr = np.array(getattr(self, name), copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, name, arr)
        object.__setattr__(self, "findings", tuple(self.findings))


@dataclass(frozen=True, eq=False)
class OpenKBPCase:
    """Loaded OpenKBP head-and-neck CT, dose, possible-dose mask, and ROI masks."""

    case_id: str
    ct: SpatialImage
    dose: SpatialImage | None
    possible_dose_mask: SpatialImage | None
    masks: dict[str, SpatialImage]


@dataclass(frozen=True, eq=False)
class TabularCohort:
    """Pseudonymized tabular or multi-omic cohort parsed from a CSV file.

    Raw source identifiers, patient names, and MRNs are never stored. Every row
    receives a sequential pseudonym (``CASE_0000``, ``PAT_0000``), and missing
    feature measurements remain explicit ``np.nan`` inside :attr:`features`.
    """

    cohort_name: str
    sample_ids: tuple[str, ...]
    patient_ids: tuple[str, ...]
    features: FeatureTable
    event_times: NDArray[np.float64] | None = None
    event_observed: NDArray[np.int64] | None = None
    time_unit: str | None = None
    labels: NDArray[np.int64] | None = None
    scores: NDArray[np.float64] | None = None
    subgroups: tuple[str | None, ...] | None = None
    case_records: tuple[CaseRecord, ...] = ()
    lineage: tuple[ProcessingStep, ...] = ()
    site_ids: tuple[str | None, ...] | None = None

    def __post_init__(self) -> None:
        """Validate cohort alignment, target domains, and freeze optional arrays."""
        if type(self.cohort_name) is not str or not self.cohort_name.strip():
            raise ContractViolationError("TabularCohort.cohort_name must be a non-empty string.")
        object.__setattr__(self, "cohort_name", self.cohort_name.strip())

        sample_ids = tuple(self.sample_ids)
        patient_ids = tuple(self.patient_ids)
        if sample_ids != self.features.sample_ids:
            raise ContractViolationError("TabularCohort.sample_ids must match features.sample_ids.")
        if patient_ids != self.features.patient_ids:
            raise ContractViolationError(
                "TabularCohort.patient_ids must match features.patient_ids."
            )
        object.__setattr__(self, "sample_ids", sample_ids)
        object.__setattr__(self, "patient_ids", patient_ids)

        n_samples = self.features.n_samples
        if (self.event_times is None) != (self.event_observed is None):
            raise ContractViolationError(
                "TabularCohort event_times and event_observed must be provided together."
            )
        if self.event_times is not None:
            if type(self.time_unit) is not str or not self.time_unit.strip():
                raise ContractViolationError(
                    "TabularCohort.time_unit must be a non-empty string when survival arrays "
                    "are provided."
                )
            object.__setattr__(self, "time_unit", self.time_unit.strip())

        for name in ("event_times", "scores"):
            raw_arr = getattr(self, name)
            if raw_arr is None:
                continue
            arr = np.asarray(raw_arr)
            if arr.ndim != 1 or arr.shape[0] != n_samples:
                raise ContractViolationError(
                    f"TabularCohort.{name} must be 1D with length {n_samples}, got {arr.shape}."
                )
            if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
                raise ContractViolationError(
                    f"TabularCohort.{name} must have a real numeric dtype, got {arr.dtype}."
                )
            frozen_f = np.array(arr, dtype=np.float64, copy=True)
            if not np.all(np.isfinite(frozen_f)):
                raise ContractViolationError(f"TabularCohort.{name} must contain finite values.")
            if name == "event_times" and np.any(frozen_f < 0.0):
                raise ContractViolationError(
                    "TabularCohort.event_times must contain non-negative values."
                )
            frozen_f.flags.writeable = False
            object.__setattr__(self, name, frozen_f)

        for name in ("event_observed", "labels"):
            raw_arr = getattr(self, name)
            if raw_arr is None:
                continue
            arr = np.asarray(raw_arr)
            if arr.ndim != 1 or arr.shape[0] != n_samples:
                raise ContractViolationError(
                    f"TabularCohort.{name} must be 1D with length {n_samples}, got {arr.shape}."
                )
            if np.issubdtype(arr.dtype, np.floating):
                raise ContractViolationError(
                    f"TabularCohort.{name} must contain exact binary {{0, 1}} integer or "
                    f"boolean values, got float dtype {arr.dtype}."
                )
            if not (np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_):
                raise ContractViolationError(
                    f"TabularCohort.{name} must contain exact binary {{0, 1}} integer or "
                    f"boolean values, got dtype {arr.dtype}."
                )
            frozen_i = np.array(arr, dtype=np.int64, copy=True)
            if not np.all((frozen_i == 0) | (frozen_i == 1)):
                raise ContractViolationError(
                    f"TabularCohort.{name} must contain only binary {{0, 1}} values."
                )
            frozen_i.flags.writeable = False
            object.__setattr__(self, name, frozen_i)

        if self.subgroups is not None:
            subgroups = tuple(self.subgroups)
            if len(subgroups) != n_samples:
                raise ContractViolationError(
                    f"TabularCohort.subgroups must have length {n_samples}, got {len(subgroups)}."
                )
            object.__setattr__(self, "subgroups", subgroups)
        if self.site_ids is not None:
            site_ids = tuple(self.site_ids)
            if len(site_ids) != n_samples:
                raise ContractViolationError(
                    f"TabularCohort.site_ids must have length {n_samples}, got {len(site_ids)}."
                )
            normalized_sites: list[str | None] = []
            for site_val in site_ids:
                if site_val is None:
                    normalized_sites.append(None)
                elif type(site_val) is str and site_val.strip():
                    normalized_sites.append(site_val.strip())
                else:
                    raise ContractViolationError(
                        "TabularCohort.site_ids entries must be non-empty strings or None."
                    )
            object.__setattr__(self, "site_ids", tuple(normalized_sites))
        case_records = tuple(self.case_records)
        if case_records and len(case_records) != n_samples:
            raise ContractViolationError(
                f"TabularCohort.case_records must have length {n_samples}, got {len(case_records)}."
            )
        object.__setattr__(self, "case_records", case_records)
        object.__setattr__(self, "lineage", tuple(self.lineage))


def _is_missing_token(raw_val: str | None) -> bool:
    return raw_val is None or raw_val.strip().lower() in _MISSING_TOKENS


def _parse_binary_cell(raw_val: str, *, col_name: str, row_idx: int) -> int:
    text = raw_val.strip()
    if _is_missing_token(text):
        raise InputError(
            f"Missing value in binary column {col_name!r} at data row {row_idx}; "
            "expected explicit 0 or 1."
        )
    try:
        num = float(text)
    except ValueError as exc:
        raise InputError(
            f"Non-numeric value in binary column {col_name!r} at data row {row_idx}; "
            "expected explicit 0 or 1."
        ) from exc
    if not math.isfinite(num) or num not in (0.0, 1.0):
        raise InputError(
            f"Invalid value in binary column {col_name!r} at data row {row_idx}; "
            "expected explicit 0 or 1."
        )
    return int(num)


def _parse_finite_float_cell(
    raw_val: str,
    *,
    col_name: str,
    row_idx: int,
    non_negative: bool = False,
) -> float:
    text = raw_val.strip()
    if _is_missing_token(text):
        raise InputError(
            f"Missing value in numeric column {col_name!r} at data row {row_idx}; "
            "expected a finite number."
        )
    try:
        num = float(text)
    except ValueError as exc:
        raise InputError(
            f"Non-numeric value in numeric column {col_name!r} at data row {row_idx}."
        ) from exc
    if not math.isfinite(num):
        raise InputError(f"Non-finite value in numeric column {col_name!r} at data row {row_idx}.")
    if non_negative and num < 0.0:
        raise InputError(
            f"Negative value in non-negative column {col_name!r} at data row {row_idx}."
        )
    return num


def load_cohort_csv(
    path: str | Path,
    *,
    time_col: str | None = None,
    event_col: str | None = None,
    label_col: str | None = None,
    score_col: str | None = None,
    subgroup_col: str | None = None,
    site_col: str | None = None,
    patient_col: str | None = None,
    time_unit: str = "months",
    cohort_name: str | None = None,
) -> TabularCohort:
    """Parse a CSV cohort table into a pseudonymized :class:`TabularCohort`.

    Uses only the Python standard library ``csv`` module. Missing feature cells
    matching explicit NA/blank tokens remain ``np.nan`` (never coerced to
    ``0.0``). All row and patient identifiers are pseudonymized sequentially to
    ``CASE_0000`` / ``PAT_0000`` so raw source IDs, names, or MRNs are never
    retained in output contracts, lineage, or exceptions.

    Parameters
    ----------
    path : str | pathlib.Path
        Path to a UTF-8 CSV file with a unique non-empty header row.
    time_col : str | None, optional
        Column name containing finite non-negative follow-up/event times
        (measured in ``time_unit``). Must be supplied together with ``event_col``.
    event_col : str | None, optional
        Column name containing binary ``{0, 1}`` event indicators. Must be
        supplied together with ``time_col``.
    label_col : str | None, optional
        Optional column name containing binary ``{0, 1}`` classification labels.
    score_col : str | None, optional
        Optional column name containing finite numeric risk or probability scores.
    subgroup_col : str | None, optional
        Optional column name containing subgroup labels (missing entries are
        preserved as ``None``).
    site_col : str | None, optional
        Optional column name containing source-site labels (missing entries are
        preserved as ``None``). Site labels are kept separate from biological or
        clinical subgroup labels.
    patient_col : str | None, optional
        Optional column name used strictly for patient-level grouping before
        replacing distinct values with sequential ``PAT_0000`` pseudonyms.
    time_unit : str, optional
        Unit label for ``time_col`` (e.g., ``"months"``, ``"days"``). Defaults to
        ``"months"``.
    cohort_name : str | None, optional
        Optional display name recorded in metadata/lineage. Defaults to the CSV
        file stem (never the parent directory path).

    Returns
    -------
    TabularCohort
        Pseudonymized cohort with validated ``FeatureTable``, optional survival /
        label / score / subgroup arrays, ``CaseRecord`` items, and
        :class:`~pynumbra.core.image.ProcessingStep` lineage.
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise InputError(f"Cohort CSV file does not exist: {p.name}")

    if (time_col is None) != (event_col is None):
        raise InputError("time_col and event_col must either both be provided or both be omitted.")
    if type(time_unit) is not str or not time_unit.strip():
        raise InputError("time_unit must be a non-empty string.")
    resolved_time_unit = time_unit.strip()

    resolved_name = (
        cohort_name.strip()
        if cohort_name is not None and cohort_name.strip()
        else (p.stem.strip() or "csv_cohort")
    )

    try:
        with p.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header_raw = next(reader, None)
            if header_raw is None:
                raise InputError(f"Cohort CSV file is empty: {p.name}")
            header = [col.strip() for col in header_raw]
            if not header or any(not col for col in header):
                raise InputError(f"Cohort CSV header contains empty column names: {p.name}")
            if len(set(header)) != len(header):
                raise InputError(f"Cohort CSV header contains duplicate column names: {p.name}")

            col_index = {name: idx for idx, name in enumerate(header)}
            optional_cols = (
                ("time_col", time_col),
                ("event_col", event_col),
                ("label_col", label_col),
                ("score_col", score_col),
                ("subgroup_col", subgroup_col),
                ("site_col", site_col),
                ("patient_col", patient_col),
            )
            reserved: set[str] = set()
            role_by_col: dict[str, str] = {}
            for arg_name, col_name in optional_cols:
                if col_name is not None:
                    if type(col_name) is not str or not col_name.strip():
                        raise InputError(f"{arg_name} must be a non-empty string or None.")
                    if col_name not in col_index:
                        raise InputError(
                            f"Requested {arg_name}={col_name!r} not found in CSV header."
                        )
                    if col_name in role_by_col:
                        raise InputError(
                            f"CSV column {col_name!r} cannot be assigned to both "
                            f"{role_by_col[col_name]} and {arg_name}."
                        )
                    role_by_col[col_name] = arg_name
                    reserved.add(col_name)

            feature_cols = tuple(col for col in header if col not in reserved)
            if not feature_cols:
                raise InputError(
                    "Cohort CSV contains zero feature columns after excluding reserved columns."
                )
            feature_indices = [col_index[name] for name in feature_cols]

            rows: list[list[str]] = []
            for line_num, row in enumerate(reader, start=2):
                if not row or all(not cell.strip() for cell in row):
                    continue
                if len(row) != len(header):
                    raise InputError(
                        f"Malformed CSV row at line {line_num}: expected {len(header)} columns, "
                        f"got {len(row)}."
                    )
                rows.append(row)
    except UnicodeDecodeError as exc:
        raise InputError(f"Cohort CSV file is not valid UTF-8: {p.name}") from exc
    except csv.Error as exc:
        raise InputError(f"Failed to parse CSV file {p.name}: {exc}") from exc

    if not rows:
        raise InputError(f"Cohort CSV contains zero data rows: {p.name}")

    n_rows = len(rows)
    n_features = len(feature_cols)
    sample_ids = tuple(f"CASE_{i:04d}" for i in range(n_rows))

    if patient_col is None:
        patient_ids = tuple(f"PAT_{i:04d}" for i in range(n_rows))
    else:
        p_idx = col_index[patient_col]
        pseudo_by_raw: dict[str, str] = {}
        pid_list: list[str] = []
        for r_i, row in enumerate(rows):
            raw_pid = row[p_idx].strip()
            if _is_missing_token(raw_pid):
                raise InputError(f"Missing value in patient_col {patient_col!r} at data row {r_i}.")
            pseudo = pseudo_by_raw.get(raw_pid)
            if pseudo is None:
                pseudo = f"PAT_{len(pseudo_by_raw):04d}"
                pseudo_by_raw[raw_pid] = pseudo
            pid_list.append(pseudo)
        patient_ids = tuple(pid_list)

    feat_mat = np.full((n_rows, n_features), np.nan, dtype=np.float64)
    for r_i, row in enumerate(rows):
        for f_i, c_idx in enumerate(feature_indices):
            cell = row[c_idx].strip()
            if _is_missing_token(cell):
                continue
            try:
                val = float(cell)
            except ValueError as exc:
                raise InputError(
                    f"Non-numeric value in feature column {feature_cols[f_i]!r} at data row {r_i}."
                ) from exc
            if not math.isfinite(val):
                raise InputError(
                    f"Non-finite value in feature column {feature_cols[f_i]!r} at data row {r_i}."
                )
            feat_mat[r_i, f_i] = val

    if np.all(np.isnan(feat_mat)):
        raise InputError("Cohort CSV feature table contains zero finite numeric observations.")

    event_times: NDArray[np.float64] | None = None
    event_observed: NDArray[np.int64] | None = None
    if time_col is not None and event_col is not None:
        t_idx = col_index[time_col]
        e_idx = col_index[event_col]
        event_times = np.array(
            [
                _parse_finite_float_cell(
                    row[t_idx], col_name=time_col, row_idx=r_i, non_negative=True
                )
                for r_i, row in enumerate(rows)
            ],
            dtype=np.float64,
        )
        event_observed = np.array(
            [
                _parse_binary_cell(row[e_idx], col_name=event_col, row_idx=r_i)
                for r_i, row in enumerate(rows)
            ],
            dtype=np.int64,
        )

    labels: NDArray[np.int64] | None = None
    if label_col is not None:
        l_idx = col_index[label_col]
        labels = np.array(
            [
                _parse_binary_cell(row[l_idx], col_name=label_col, row_idx=r_i)
                for r_i, row in enumerate(rows)
            ],
            dtype=np.int64,
        )

    scores: NDArray[np.float64] | None = None
    if score_col is not None:
        s_idx = col_index[score_col]
        scores = np.array(
            [
                _parse_finite_float_cell(row[s_idx], col_name=score_col, row_idx=r_i)
                for r_i, row in enumerate(rows)
            ],
            dtype=np.float64,
        )

    subgroups: tuple[str | None, ...] | None = None
    if subgroup_col is not None:
        g_idx = col_index[subgroup_col]
        subgroups = tuple(
            None if _is_missing_token(row[g_idx]) else row[g_idx].strip() for row in rows
        )

    site_ids: tuple[str | None, ...] | None = None
    if site_col is not None:
        site_idx = col_index[site_col]
        site_ids = tuple(
            None if _is_missing_token(row[site_idx]) else row[site_idx].strip() for row in rows
        )

    step = ProcessingStep(
        name="datasets.load_cohort_csv",
        parameters={
            "cohort_name": resolved_name,
            "n_samples": n_rows,
            "n_features": n_features,
            "time_unit": resolved_time_unit if time_col is not None else None,
            "has_survival": time_col is not None,
            "has_labels": label_col is not None,
            "has_scores": score_col is not None,
            "has_subgroups": subgroup_col is not None,
            "has_sites": site_col is not None,
        },
    )
    features = FeatureTable(
        modality="tabular",
        sample_ids=sample_ids,
        patient_ids=patient_ids,
        feature_names=feature_cols,
        values=feat_mat,
        lineage=(step,),
    )
    case_records = tuple(
        CaseRecord(
            case_id=sample_ids[i],
            patient_id=patient_ids[i],
            label=(
                int(labels[i])
                if labels is not None
                else (int(event_observed[i]) if event_observed is not None else None)
            ),
        )
        for i in range(n_rows)
    )
    return TabularCohort(
        cohort_name=resolved_name,
        sample_ids=sample_ids,
        patient_ids=patient_ids,
        features=features,
        event_times=event_times,
        event_observed=event_observed,
        time_unit=resolved_time_unit if time_col is not None else None,
        labels=labels,
        scores=scores,
        subgroups=subgroups,
        case_records=case_records,
        lineage=(step,),
        site_ids=site_ids,
    )


def _parse_optional_float(val: str | None) -> float:
    if val is None or val in {"NA", "[Not Available]", "[Discrepancy]", ""}:
        return float("nan")
    try:
        out = float(val)
    except ValueError:
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def _encode_clinical_attr(attr_id: str, raw_val: str | None) -> float:
    if raw_val is None or raw_val in {"NA", "[Not Available]", "[Discrepancy]", ""}:
        return float("nan")
    upper = attr_id.upper()
    if upper == "SEX":
        low = raw_val.strip().lower()
        if low == "male":
            return 1.0
        if low == "female":
            return 0.0
        return float("nan")
    if "HPV" in upper:
        low = raw_val.strip().lower()
        if "pos" in low:
            return 1.0
        if "neg" in low:
            return 0.0
        return float("nan")
    if "STAGE" in upper:
        s = raw_val.upper()
        for numeral, code in (("IV", 4.0), ("III", 3.0), ("II", 2.0), ("I", 1.0)):
            if numeral in s:
                return code
        return float("nan")
    return _parse_optional_float(raw_val)


def load_cbioportal_study_json(
    path: str | Path,
    *,
    clinical_attributes: Sequence[str] = (
        "AGE",
        "SEX",
        "CLINICAL_STAGE",
        "HPV_STATUS_P16",
        "SMOKING_PACK_YEARS",
    ),
    mutation_genes: Sequence[str] = ("TP53", "PIK3CA", "CDKN2A", "NOTCH1"),
    mrna_genes: Sequence[str] = ("EGFR", "CD274", "TP53", "CDKN2A"),
    survival_time_attr: str = "OS_MONTHS",
    survival_status_attr: str = "OS_STATUS",
    sequenced_patient_ids: Sequence[str] | None = None,
) -> CBioportalCohort:
    """Parse a cBioPortal multi-omic JSON bundle into typed PyNumbra contracts.

    Raw cohort patient IDs are never preserved in output ``FeatureTable`` or
    ``CaseRecord`` identifiers; sequential pseudonymous IDs (``PAT_0000``) are
    generated instead. When ``sequenced_patient_ids`` is supplied (or the JSON
    bundle includes a ``sample_by_patient`` mapping), patients without a
    profiled/sequenced sample receive explicit ``np.nan`` entries in
    :attr:`CBioportalCohort.mutations` rather than silently imputing wild-type
    ``0.0``. Bundles lacking both fall back to encoding zero mutation rows as
    ``0.0`` with an explicit provenance finding.
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise InputError(f"cBioPortal JSON file does not exist: {p}")

    try:
        raw_obj: Any = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise InputError(f"Failed to parse JSON from {p.name}: {exc}") from exc

    if not isinstance(raw_obj, dict) or "patient_ids" not in raw_obj or "clinical" not in raw_obj:
        raise ContractViolationError(
            "cBioPortal JSON must be a dictionary containing 'patient_ids' and 'clinical'."
        )
    raw = cast(dict[str, Any], raw_obj)

    study_id = str(raw.get("study_id", "cbioportal_study"))
    raw_pids: list[str] = [str(pid) for pid in cast(Sequence[Any], raw["patient_ids"])]
    clin_map: dict[str, dict[str, str]] = {pid: {} for pid in raw_pids}
    for row_obj in cast(Sequence[dict[str, Any]], raw.get("clinical", [])):
        pid = str(row_obj.get("patientId", ""))
        if pid in clin_map:
            clin_map[pid][str(row_obj["clinicalAttributeId"])] = str(row_obj["value"])

    mut_counts: dict[str, dict[str, int]] = {pid: {} for pid in raw_pids}
    for row_obj in cast(Sequence[dict[str, Any]], raw.get("mutations", [])):
        pid = str(row_obj.get("patientId", ""))
        gene_info = cast(dict[str, Any], row_obj.get("gene") or {})
        gene_sym = str(gene_info.get("hugoGeneSymbol", row_obj.get("entrezGeneId", "")))
        if pid in mut_counts and gene_sym:
            mut_counts[pid][gene_sym] = mut_counts[pid].get(gene_sym, 0) + 1

    entrez_defaults = {
        7157: "TP53",
        5290: "PIK3CA",
        1029: "CDKN2A",
        4851: "NOTCH1",
        1956: "EGFR",
        29126: "CD274",
    }
    rna_map: dict[str, dict[str, float]] = {pid: {} for pid in raw_pids}
    for row_obj in cast(Sequence[dict[str, Any]], raw.get("mrna_zscores", [])):
        pid = str(row_obj.get("patientId", ""))
        raw_sym = row_obj.get("hugoGeneSymbol")
        entrez_val = row_obj.get("entrezGeneId")
        sym: str | None = (
            str(raw_sym)
            if raw_sym is not None
            else entrez_defaults.get(int(entrez_val) if entrez_val is not None else -1)
        )
        val = row_obj.get("value")
        if pid in rna_map and sym is not None and val is not None:
            rna_map[pid][sym] = float(val)

    kept_pids: list[str] = []
    times: list[float] = []
    events: list[int] = []
    for pid in raw_pids:
        cm = clin_map[pid]
        t_val = _parse_optional_float(cm.get(survival_time_attr))
        raw_ev = cm.get(survival_status_attr, "")
        if np.isnan(t_val) or t_val <= 0.0 or not raw_ev:
            continue
        kept_pids.append(pid)
        times.append(t_val)
        events.append(1 if raw_ev.startswith("1:") else 0)

    if not kept_pids:
        raise InputError(
            f"No patients with valid {survival_time_attr}/{survival_status_attr} found."
        )

    n_pat = len(kept_pids)
    sample_ids = tuple(f"CASE_{i:04d}" for i in range(n_pat))
    patient_ids = tuple(f"PAT_{i:04d}" for i in range(n_pat))

    clin_arr = np.array(
        [
            [_encode_clinical_attr(attr, clin_map[pid].get(attr)) for attr in clinical_attributes]
            for pid in kept_pids
        ],
        dtype=np.float64,
    )
    profiled_patients: set[str] | None = None
    sampling_source: str | None = None
    if sequenced_patient_ids is not None:
        profiled_patients = {str(pid) for pid in sequenced_patient_ids}
        sampling_source = "sequenced_patient_ids"
    elif "sample_by_patient" in raw and raw["sample_by_patient"] is not None:
        raw_sbp = raw["sample_by_patient"]
        if not isinstance(raw_sbp, Mapping):
            raise ContractViolationError(
                "cBioPortal JSON field 'sample_by_patient' must be a mapping when present."
            )
        profiled_patients = {
            str(pid)
            for pid, sid in cast(Mapping[Any, Any], raw_sbp).items()
            if sid is not None and str(sid).strip() != ""
        }
        sampling_source = "sample_by_patient"

    mut_arr = np.array(
        [
            [
                float("nan")
                if (profiled_patients is not None and pid not in profiled_patients)
                else (1.0 if mut_counts[pid].get(g, 0) > 0 else 0.0)
                for g in mutation_genes
            ]
            for pid in kept_pids
        ],
        dtype=np.float64,
    )
    rna_arr = np.array(
        [[rna_map[pid].get(g, float("nan")) for g in mrna_genes] for pid in kept_pids],
        dtype=np.float64,
    )

    findings: list[Finding] = []
    if profiled_patients is not None:
        n_profiled = sum(1 for pid in kept_pids if pid in profiled_patients)
        n_unprofiled = n_pat - n_profiled
        findings.append(
            Finding(
                code="mutation_panel_coverage_assumed",
                severity="info",
                message=(
                    f"Mutation table uses {n_profiled}/{n_pat} profiled patients "
                    f"(from {sampling_source}); {n_unprofiled} un-sampled patient(s) are set to "
                    "NaN (missing). Sampled patients with zero mutation rows assume negative "
                    "(wild-type) calls unless panel-level sequencing coverage is supplied."
                ),
            )
        )
    else:
        findings.append(
            Finding(
                code="mutation_sampling_unverified",
                severity="info",
                message=(
                    "No sample_by_patient or sequenced_patient_ids mapping was provided; zero "
                    "mutation rows are encoded as 0.0 (wild-type) assuming complete profiling."
                ),
            )
        )

    step = ProcessingStep(
        name="datasets.load_cbioportal_study",
        parameters={
            "study_id": study_id,
            "n_patients": n_pat,
            "mutation_sampling_source": sampling_source or "none",
        },
    )
    clin_tbl = FeatureTable(
        modality="clinical",
        sample_ids=sample_ids,
        patient_ids=patient_ids,
        feature_names=tuple(clinical_attributes),
        values=clin_arr,
        lineage=(step,),
    )
    mut_tbl = FeatureTable(
        modality="mutations",
        sample_ids=sample_ids,
        patient_ids=patient_ids,
        feature_names=tuple(mutation_genes),
        values=mut_arr,
        lineage=(step,),
    )
    rna_tbl = FeatureTable(
        modality="transcriptomics",
        sample_ids=sample_ids,
        patient_ids=patient_ids,
        feature_names=tuple(mrna_genes),
        values=rna_arr,
        lineage=(step,),
    )
    case_records = tuple(
        CaseRecord(case_id=sid, patient_id=pid, label=int(ev))
        for sid, pid, ev in zip(sample_ids, patient_ids, events, strict=True)
    )
    return CBioportalCohort(
        study_id=study_id,
        sample_ids=sample_ids,
        patient_ids=patient_ids,
        clinical=clin_tbl,
        mutations=mut_tbl,
        transcriptomics=rna_tbl,
        event_times_months=np.array(times, dtype=np.float64),
        event_observed=np.array(events, dtype=np.int64),
        case_records=case_records,
        findings=tuple(findings),
    )


def _read_sparse_openkbp_csv(
    csv_path: Path,
    shape: tuple[int, int, int],
    *,
    is_binary: bool,
    fill_value: float = 0.0,
) -> NDArray[Any]:
    out = (
        np.zeros(shape, dtype=np.bool_)
        if is_binary
        else np.full(shape, fill_value, dtype=np.float32)
    )
    n_vox = shape[0] * shape[1] * shape[2]
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            first = row[0].strip()
            if not first or not first[0].isdigit():
                continue
            flat_idx = int(first)
            if flat_idx < 0 or flat_idx >= n_vox:
                raise InputError(f"OpenKBP sparse index {flat_idx} out of bounds for {shape}.")
            k, rem = divmod(flat_idx, shape[1] * shape[2])
            j, i = divmod(rem, shape[2])
            if is_binary:
                out[k, j, i] = True
            else:
                if len(row) < 2:
                    raise InputError(f"Missing numeric value in OpenKBP CSV row: {row}")
                out[k, j, i] = float(row[1])
    return out


def load_openkbp_case_csv(
    case_dir: str | Path,
    *,
    case_id: str = "OPENKBP_CASE",
    shape: tuple[int, int, int] = (128, 128, 128),
    spacing_mm: tuple[float, float, float] = (2.5, 3.90625, 3.90625),
    rois: Sequence[str] | None = None,
) -> OpenKBPCase:
    """Load an OpenKBP-formatted sparse CSV radiotherapy case into LPS ``SpatialImage``s.

    Parameters
    ----------
    case_dir : str | pathlib.Path
        Directory containing ``ct.csv``, optional ``dose.csv``,
        ``possible_dose_mask.csv``, and ROI mask CSVs (e.g., ``PTV70.csv``).
    case_id : str, optional
        Pseudonymous case identifier. Defaults to ``"OPENKBP_CASE"``.
    shape : tuple[int, int, int], optional
        3D grid shape in ``("slice", "row", "column")`` order.
    spacing_mm : tuple[float, float, float], optional
        Physical voxel spacing ``(slice_mm, row_mm, col_mm)``.
    rois : Sequence[str] | None, optional
        Explicit ROI stems to load; if ``None``, loads all remaining ``*.csv``
        mask files in ``case_dir``.
    """
    root = Path(case_dir)
    if not root.exists() or not root.is_dir():
        raise InputError(f"OpenKBP case directory does not exist: {root}")
    ct_path = root / "ct.csv"
    if not ct_path.is_file():
        raise InputError(f"Missing required OpenKBP file: {ct_path}")

    affine = np.diag([float(spacing_mm[2]), float(spacing_mm[1]), float(spacing_mm[0]), 1.0])
    # In SpatialGeometry LPS, col 0 = slice, col 1 = row, col 2 = col
    affine = np.array(
        [
            [0.0, 0.0, float(spacing_mm[2]), 0.0],
            [0.0, float(spacing_mm[1]), 0.0, 0.0],
            [float(spacing_mm[0]), 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    geom = SpatialGeometry(
        shape=shape,
        affine=affine,
        axes=("slice", "row", "column"),
        coordinate_system="LPS",
    )
    step = ProcessingStep(name="datasets.load_openkbp_csv", parameters={"shape": list(shape)})

    ct_arr = _read_sparse_openkbp_csv(ct_path, shape, is_binary=False, fill_value=-1000.0)
    ct_img = SpatialImage(array=ct_arr, geometry=geom, intensity_unit="HU", lineage=(step,))

    dose_path = root / "dose.csv"
    dose_img = (
        SpatialImage(
            array=_read_sparse_openkbp_csv(dose_path, shape, is_binary=False, fill_value=0.0),
            geometry=geom,
            intensity_unit="Gy",
            lineage=(step,),
        )
        if dose_path.is_file()
        else None
    )

    pdm_path = root / "possible_dose_mask.csv"
    pdm_img = (
        SpatialImage(
            array=_read_sparse_openkbp_csv(pdm_path, shape, is_binary=True),
            geometry=geom,
            intensity_unit="mask",
            lineage=(step,),
        )
        if pdm_path.is_file()
        else None
    )

    reserved = {"ct", "dose", "possible_dose_mask", "voxel_dimensions"}
    if rois is not None:
        roi_paths = [root / f"{name}.csv" for name in rois]
    else:
        roi_paths = sorted(p for p in root.glob("*.csv") if p.stem not in reserved)

    masks: dict[str, SpatialImage] = {}
    for rp in roi_paths:
        if not rp.is_file():
            raise InputError(f"Requested OpenKBP ROI file does not exist: {rp}")
        masks[rp.stem] = SpatialImage(
            array=_read_sparse_openkbp_csv(rp, shape, is_binary=True),
            geometry=geom,
            intensity_unit="mask",
            lineage=(step,),
        )

    return OpenKBPCase(
        case_id=case_id,
        ct=ct_img,
        dose=dose_img,
        possible_dose_mask=pdm_img,
        masks=masks,
    )
