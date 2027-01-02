# SPDX-License-Identifier: Apache-2.0
"""Immutable tabular, classification, and survival cohort container (ADR-0032)."""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.artifacts.hashing import sha256_array, sha256_file
from pynumbra.core.cohort_audit import CohortAuditResult, CohortRow, audit_cohort_integrity
from pynumbra.core.findings import Finding
from pynumbra.core.identity import sanitize_identifiers, validate_identifier
from pynumbra.core.splits import (
    CaseRecord,
    CrossValidationPlan,
    NestedSplitPlan,
    SplitAssignment,
    group_kfold_cases,
    group_split_cases,
    leave_site_out_splits,
    nested_splits,
)
from pynumbra.core.tabular import CombatParameters, FeatureTable
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.evaluation.survival import validate_survival_time_events
from pynumbra.imaging.datasets import load_cbioportal_study_json, load_cohort_csv

__all__ = ["CohortDataset"]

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


def _empty_blocks() -> Mapping[str, FeatureTable]:
    return MappingProxyType({})


def _empty_subgroups() -> Mapping[str, tuple[str, ...]]:
    return MappingProxyType({})


def _empty_digests() -> Mapping[str, str]:
    return MappingProxyType({})


def _empty_provenance() -> Mapping[str, Any]:
    return MappingProxyType({})


def _extract_column_mapping(data: Any) -> dict[str, Any]:
    """Extract a column-oriented mapping via duck typing without importing ``pandas``."""
    if isinstance(data, Mapping):
        mapping = cast(Mapping[Any, Any], data)
        out: dict[str, Any] = {}
        for key, value in mapping.items():
            if not isinstance(key, str) or not key.strip():
                raise ContractViolationError("Column keys must be non-empty strings.")
            out[key] = value
        return out
    if hasattr(data, "columns") and hasattr(data, "__getitem__"):
        cols = list(data.columns)
        out = {}
        for key in cols:
            if not isinstance(key, str) or not key.strip():
                raise ContractViolationError("DataFrame column names must be non-empty strings.")
            out[key] = data[key]
        return out
    raise ContractViolationError(
        "data must be a column mapping or DataFrame-like object exposing .columns and __getitem__."
    )


def _extract_1d_list(columns: Mapping[str, Any], col_name: str) -> list[Any]:
    if col_name not in columns:
        raise InputError(f"Column {col_name!r} not found in input data.")
    arr = np.asarray(columns[col_name], dtype=object)
    if arr.ndim != 1:
        raise ContractViolationError(f"Column {col_name!r} must be 1D, got shape {arr.shape}.")
    return cast(list[Any], arr.tolist())


def _resolve_identifiers(
    raw_values: list[Any],
    *,
    name: str,
    prefix: str,
    sanitize_ids: bool,
) -> tuple[tuple[str, ...], bool]:
    texts: list[str] = []
    for idx, entry in enumerate(raw_values):
        if entry is None or isinstance(entry, bool | np.bool_):
            raise ContractViolationError(f"{name} row {idx} must be a non-empty string.")
        text = str(entry).strip()
        if not text:
            raise ContractViolationError(f"{name} row {idx} must be a non-empty string.")
        texts.append(text)
    if sanitize_ids:
        mapping = sanitize_identifiers(texts, prefix=prefix)
        mapped = tuple(mapping[t] for t in texts)
        changed = mapped != tuple(texts)
        return mapped, changed
    for text in texts:
        validate_identifier(name, text)
    return tuple(texts), False


def _parse_binary_labels(
    raw_values: Sequence[Any] | NDArray[Any], *, name: str
) -> NDArray[np.int64]:
    raw = np.asarray(raw_values)
    if raw.ndim != 1 or raw.size == 0:
        raise ContractViolationError(f"{name} must be a non-empty 1D array.")
    if np.issubdtype(raw.dtype, np.bool_):
        return np.asarray(raw, dtype=np.int64)
    try:
        flt = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(f"{name} must contain binary {{0, 1}} values: {exc}") from exc
    if not np.all(np.isfinite(flt)) or not np.all((flt == 0.0) | (flt == 1.0)):
        raise InputError(f"{name} must contain only binary values {{0, 1}}.")
    return np.asarray(flt, dtype=np.int64)


def _parse_csv_cell(text: str) -> float | str | None:
    stripped = text.strip()
    if stripped.lower() in _MISSING_TOKENS:
        return None
    try:
        num = float(stripped)
    except ValueError:
        return stripped
    return num if math.isfinite(num) else stripped


@dataclass(frozen=True, eq=False)
class CohortDataset:
    """Immutable, aligned cohort container binding features, sites, outcomes, and provenance.

    Parameters
    ----------
    table : FeatureTable
        Primary numeric feature matrix aligned with all cohort vectors.
    blocks : Mapping[str, FeatureTable], optional
        Optional named feature blocks (each aligned on ``sample_ids`` and ``patient_ids``).
    case_records : tuple[CaseRecord, ...], optional
        Canonical splitting records aligned row-for-row with ``table``. When omitted,
        records are synthesized from ``table``, ``labels``, and ``site_ids``.
    site_ids : tuple[str, ...] | None, optional
        Optional pseudonymous site/institution identifier per row.
    labels : numpy.ndarray | None, optional
        Optional 1D binary ``int64`` classification target in ``{0, 1}``.
    event_times : numpy.ndarray | None, optional
        Optional 1D non-negative finite follow-up times (in ``time_unit``).
        Must be supplied together with ``event_observed``.
    event_observed : numpy.ndarray | None, optional
        Optional 1D boolean event indicators aligned with ``event_times``.
    time_unit : str, optional
        Explicit time unit for survival follow-up (default ``"months"``).
    subgroups : Mapping[str, tuple[str, ...]], optional
        Optional categorical subgroup columns aligned with ``table`` rows.
    findings : tuple[Finding, ...], optional
        Structured ingestion/default diagnostics emitted during construction.
    input_digests : Mapping[str, str], optional
        SHA-256 content fingerprints of ingested inputs and feature matrices.
    provenance : Mapping[str, Any], optional
        Explicit provenance flags (e.g., ``identifier_policy``, ``patient_id_source``,
        ``combat_fit_scope``).
    """

    table: FeatureTable
    blocks: Mapping[str, FeatureTable] = field(default_factory=_empty_blocks)
    case_records: tuple[CaseRecord, ...] = ()
    site_ids: tuple[str, ...] | None = None
    labels: NDArray[np.int64] | None = None
    event_times: NDArray[np.float64] | None = None
    event_observed: NDArray[np.bool_] | None = None
    time_unit: str = "months"
    subgroups: Mapping[str, tuple[str, ...]] = field(default_factory=_empty_subgroups)
    findings: tuple[Finding, ...] = ()
    input_digests: Mapping[str, str] = field(default_factory=_empty_digests)
    provenance: Mapping[str, Any] = field(default_factory=_empty_provenance)

    def __post_init__(self) -> None:
        """Validate alignment across all vectors, freeze arrays and mappings, and hash inputs."""
        if not isinstance(cast(Any, self.table), FeatureTable):
            raise ContractViolationError("CohortDataset.table must be a FeatureTable instance.")
        n_samples = self.table.n_samples

        frozen_blocks: dict[str, FeatureTable] = {}
        for name, blk in self.blocks.items():
            if type(name) is not str or not name.strip():
                raise ContractViolationError("CohortDataset.blocks keys must be non-empty strings.")
            if not isinstance(cast(Any, blk), FeatureTable):
                raise ContractViolationError(
                    f"CohortDataset.blocks[{name!r}] must be a FeatureTable instance."
                )
            if blk.sample_ids != self.table.sample_ids or blk.patient_ids != self.table.patient_ids:
                raise ContractViolationError(
                    f"CohortDataset.blocks[{name!r}] must share identical sample_ids and "
                    "patient_ids order with table."
                )
            frozen_blocks[name] = blk
        object.__setattr__(self, "blocks", MappingProxyType(frozen_blocks))

        if self.site_ids is not None:
            sites = tuple(self.site_ids)
            if len(sites) != n_samples:
                raise ContractViolationError(
                    f"CohortDataset.site_ids length ({len(sites)}) must match "
                    f"n_samples ({n_samples})."
                )
            for sid in sites:
                if type(sid) is not str or not sid.strip():
                    raise ContractViolationError(
                        "All entries in CohortDataset.site_ids must be non-empty strings."
                    )
                validate_identifier("site_id", sid)
            object.__setattr__(self, "site_ids", sites)

        if self.labels is not None:
            lbl_arr = _parse_binary_labels(self.labels, name="CohortDataset.labels")
            if lbl_arr.shape[0] != n_samples:
                raise ContractViolationError(
                    f"CohortDataset.labels length ({lbl_arr.shape[0]}) must match "
                    f"n_samples ({n_samples})."
                )
            lbl_ro = lbl_arr.copy()
            lbl_ro.flags.writeable = False
            object.__setattr__(self, "labels", lbl_ro)

        if (self.event_times is None) != (self.event_observed is None):
            raise ContractViolationError(
                "CohortDataset.event_times and event_observed must be provided together."
            )
        if type(self.time_unit) is not str or not self.time_unit.strip():
            raise ContractViolationError("CohortDataset.time_unit must be a non-empty string.")
        object.__setattr__(self, "time_unit", self.time_unit.strip())

        if self.event_times is not None and self.event_observed is not None:
            t_arr, e_arr = validate_survival_time_events(self.event_times, self.event_observed)
            if t_arr.shape[0] != n_samples:
                raise ContractViolationError(
                    f"Survival array length ({t_arr.shape[0]}) must match n_samples ({n_samples})."
                )
            t_ro = t_arr.copy()
            e_ro = e_arr.copy()
            t_ro.flags.writeable = False
            e_ro.flags.writeable = False
            object.__setattr__(self, "event_times", t_ro)
            object.__setattr__(self, "event_observed", e_ro)

        frozen_subgroups: dict[str, tuple[str, ...]] = {}
        for key, vals in self.subgroups.items():
            if type(key) is not str or not key.strip():
                raise ContractViolationError(
                    "CohortDataset.subgroups keys must be non-empty strings."
                )
            tup = tuple(str(v) for v in vals)
            if len(tup) != n_samples:
                raise ContractViolationError(
                    f"CohortDataset.subgroups[{key!r}] length ({len(tup)}) must match "
                    f"n_samples ({n_samples})."
                )
            frozen_subgroups[key] = tup
        object.__setattr__(self, "subgroups", MappingProxyType(frozen_subgroups))

        if not self.case_records:
            synthesized = tuple(
                CaseRecord(
                    case_id=self.table.sample_ids[i],
                    patient_id=self.table.patient_ids[i],
                    label=(int(self.labels[i]) if self.labels is not None else None),
                    site_id=(self.site_ids[i] if self.site_ids is not None else None),
                )
                for i in range(n_samples)
            )
            object.__setattr__(self, "case_records", synthesized)
        else:
            recs = tuple(self.case_records)
            if len(recs) != n_samples:
                raise ContractViolationError(
                    f"CohortDataset.case_records length ({len(recs)}) must match "
                    f"n_samples ({n_samples})."
                )
            for idx, rec in enumerate(recs):
                if (
                    rec.case_id != self.table.sample_ids[idx]
                    or rec.patient_id != self.table.patient_ids[idx]
                ):
                    raise ContractViolationError(
                        "CohortDataset.case_records must align with table.sample_ids "
                        "and table.patient_ids."
                    )
                expected_site = self.site_ids[idx] if self.site_ids is not None else None
                if rec.site_id != expected_site:
                    raise ContractViolationError(
                        "CohortDataset.case_records must align with site_ids."
                    )
                if self.labels is not None and rec.label != int(self.labels[idx]):
                    raise ContractViolationError(
                        "CohortDataset.case_records must align with labels."
                    )
            object.__setattr__(self, "case_records", recs)

        object.__setattr__(self, "findings", tuple(self.findings))

        digests = dict(self.input_digests)
        digests.setdefault("table_values_sha256", sha256_array(self.table.values))
        for blk_name, blk in sorted(frozen_blocks.items()):
            digests.setdefault(f"block:{blk_name}:values_sha256", sha256_array(blk.values))
        object.__setattr__(self, "input_digests", MappingProxyType(digests))
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))

    @property
    def n_samples(self) -> int:
        """Number of sample rows in this cohort."""
        return self.table.n_samples

    @property
    def sample_ids(self) -> tuple[str, ...]:
        """Ordered pseudonymous sample/case identifiers."""
        return self.table.sample_ids

    @property
    def patient_ids(self) -> tuple[str, ...]:
        """Ordered pseudonymous patient identifiers aligned with rows."""
        return self.table.patient_ids

    @classmethod
    def from_dataframe(
        cls,
        data: Any,
        *,
        case_id_col: str,
        patient_id_col: str | None = None,
        site_id_col: str | None = None,
        label_col: str | None = None,
        time_col: str | None = None,
        event_col: str | None = None,
        feature_cols: Sequence[str] | None = None,
        feature_blocks: Mapping[str, Sequence[str]] | None = None,
        subgroup_cols: Sequence[str] = (),
        modality: str = "tabular",
        time_unit: str = "months",
        sanitize_ids: bool = False,
    ) -> CohortDataset:
        """Build a :class:`CohortDataset` from a mapping or DataFrame-like object.

        Requires zero ``pandas`` or ``pyarrow`` imports (uses duck-typed column
        protocol). Identifiers are validated strictly via
        :func:`~pynumbra.core.identity.validate_identifier` unless
        ``sanitize_ids=True`` is explicitly passed.
        """
        columns = _extract_column_mapping(data)
        if type(sanitize_ids) is not bool:
            raise ContractViolationError("sanitize_ids must be a boolean.")
        if (time_col is None) != (event_col is None):
            raise ContractViolationError("time_col and event_col must be supplied together.")

        raw_case_ids = _extract_1d_list(columns, case_id_col)
        case_ids, case_sanitized = _resolve_identifiers(
            raw_case_ids, name="case_id", prefix="CASE_", sanitize_ids=sanitize_ids
        )
        n_samples = len(case_ids)
        if n_samples == 0:
            raise ContractViolationError("Input data must contain at least one row.")

        findings: list[Finding] = []
        any_sanitized = case_sanitized
        if patient_id_col is None:
            patient_ids = case_ids
            patient_id_source = "case_id_fallback"
            findings.append(
                Finding(
                    code="patient_id_defaulted_to_case_id",
                    severity="warning",
                    message=(
                        "patient_id_col was omitted; treating each case_id as an independent "
                        "patient cluster. Supply patient_id_col for multi-sample patients."
                    ),
                )
            )
        else:
            raw_patient_ids = _extract_1d_list(columns, patient_id_col)
            if len(raw_patient_ids) != n_samples:
                raise ContractViolationError(
                    f"Column {patient_id_col!r} length ({len(raw_patient_ids)}) must match "
                    f"{case_id_col!r} length ({n_samples})."
                )
            patient_ids, pat_sanitized = _resolve_identifiers(
                raw_patient_ids, name="patient_id", prefix="PAT_", sanitize_ids=sanitize_ids
            )
            any_sanitized = any_sanitized or pat_sanitized
            patient_id_source = "explicit_column"

        site_ids: tuple[str, ...] | None = None
        if site_id_col is not None:
            raw_site_ids = _extract_1d_list(columns, site_id_col)
            if len(raw_site_ids) != n_samples:
                raise ContractViolationError(
                    f"Column {site_id_col!r} length ({len(raw_site_ids)}) must match "
                    f"{case_id_col!r} length ({n_samples})."
                )
            site_ids, site_sanitized = _resolve_identifiers(
                raw_site_ids, name="site_id", prefix="SITE_", sanitize_ids=sanitize_ids
            )
            any_sanitized = any_sanitized or site_sanitized

        if sanitize_ids:
            detail = (
                "Raw identifiers were sanitized via sanitize_identifiers."
                if any_sanitized
                else "sanitize_ids=True was enabled; all identifiers already passed validation."
            )
            findings.append(
                Finding(
                    code="cohort_identifiers_sanitized",
                    severity="info",
                    message=detail,
                )
            )

        labels: NDArray[np.int64] | None = None
        if label_col is not None:
            raw_labels = _extract_1d_list(columns, label_col)
            if len(raw_labels) != n_samples:
                raise ContractViolationError(
                    f"Column {label_col!r} length ({len(raw_labels)}) must match n_samples."
                )
            labels = _parse_binary_labels(raw_labels, name=label_col)

        event_times: NDArray[np.float64] | None = None
        event_observed: NDArray[np.bool_] | None = None
        if time_col is not None and event_col is not None:
            raw_times = _extract_1d_list(columns, time_col)
            raw_events = _extract_1d_list(columns, event_col)
            if len(raw_times) != n_samples or len(raw_events) != n_samples:
                raise ContractViolationError("Survival columns must match case_id_col length.")
            event_times, event_observed = validate_survival_time_events(raw_times, raw_events)

        subgroups: dict[str, tuple[str, ...]] = {}
        for sg_col in subgroup_cols:
            raw_sg = _extract_1d_list(columns, sg_col)
            if len(raw_sg) != n_samples:
                raise ContractViolationError(
                    f"Subgroup column {sg_col!r} length ({len(raw_sg)}) must match n_samples."
                )
            subgroups[sg_col] = tuple("" if v is None else str(v) for v in raw_sg)

        reserved_cols = {
            c
            for c in (
                case_id_col,
                patient_id_col,
                site_id_col,
                label_col,
                time_col,
                event_col,
                *subgroup_cols,
            )
            if c is not None
        }

        block_defs: dict[str, tuple[str, ...]] = {}
        if feature_blocks is not None:
            if not feature_blocks:
                raise InputError("feature_blocks must contain at least one block when provided.")
            for blk_name, blk_cols in feature_blocks.items():
                if type(blk_name) is not str or not blk_name.strip():
                    raise ContractViolationError("feature_blocks keys must be non-empty strings.")
                if not blk_cols:
                    raise InputError(f"feature_blocks[{blk_name!r}] must not be empty.")
                block_defs[blk_name] = tuple(blk_cols)

        if feature_cols is not None:
            resolved_feature_cols = tuple(feature_cols)
        elif block_defs:
            seen: set[str] = set()
            union_cols: list[str] = []
            for blk_cols in block_defs.values():
                for col in blk_cols:
                    if col not in seen:
                        seen.add(col)
                        union_cols.append(col)
            resolved_feature_cols = tuple(union_cols)
        else:
            resolved_feature_cols = tuple(c for c in columns if c not in reserved_cols)

        if not resolved_feature_cols:
            raise InputError("No feature columns resolved for CohortDataset.")

        # Feed validated/sanitized identifiers into FeatureTable.from_column_mapping.
        work_cols: dict[str, Any] = {
            "__pyn_sample_id__": list(case_ids),
            "__pyn_patient_id__": list(patient_ids),
        }
        all_needed = set(resolved_feature_cols)
        for blk_cols in block_defs.values():
            all_needed.update(blk_cols)
        for col in sorted(all_needed):
            if col not in columns:
                raise InputError(f"Feature column {col!r} not found in input data.")
            work_cols[col] = columns[col]

        table = FeatureTable.from_column_mapping(
            work_cols,
            sample_id_col="__pyn_sample_id__",
            patient_id_col="__pyn_patient_id__",
            feature_cols=resolved_feature_cols,
            modality=modality,
        )
        blocks = {
            blk_name: FeatureTable.from_column_mapping(
                work_cols,
                sample_id_col="__pyn_sample_id__",
                patient_id_col="__pyn_patient_id__",
                feature_cols=blk_cols,
                modality=blk_name,
            )
            for blk_name, blk_cols in block_defs.items()
        }

        provenance: dict[str, Any] = {
            "identifier_policy": "sanitized" if sanitize_ids else "strict_validated",
            "patient_id_source": patient_id_source,
            "source_kind": "dataframe",
        }
        return cls(
            table=table,
            blocks=blocks,
            site_ids=site_ids,
            labels=labels,
            event_times=event_times,
            event_observed=event_observed,
            time_unit=time_unit,
            subgroups=subgroups,
            findings=tuple(findings),
            provenance=provenance,
        )

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        case_id_col: str | None = None,
        patient_id_col: str | None = None,
        site_id_col: str | None = None,
        label_col: str | None = None,
        time_col: str | None = None,
        event_col: str | None = None,
        feature_cols: Sequence[str] | None = None,
        feature_blocks: Mapping[str, Sequence[str]] | None = None,
        subgroup_cols: Sequence[str] = (),
        time_unit: str = "months",
        sanitize_ids: bool = False,
    ) -> CohortDataset:
        """Load a :class:`CohortDataset` from a UTF-8 CSV file.

        When ``case_id_col``, ``feature_blocks``, and ``subgroup_cols`` are all
        omitted, delegates directly to
        :func:`~pynumbra.imaging.datasets.load_cohort_csv`.
        """
        if type(sanitize_ids) is not bool:
            raise ContractViolationError("sanitize_ids must be a boolean.")
        csv_path = Path(path)
        file_digest = sha256_file(csv_path)
        if case_id_col is None and feature_blocks is None and not subgroup_cols:
            if feature_cols is not None:
                if isinstance(feature_cols, str | bytes) or not feature_cols:
                    raise ContractViolationError(
                        "feature_cols must be a non-empty sequence of column names."
                    )
                if (time_col is None) != (event_col is None):
                    raise ContractViolationError(
                        "time_col and event_col must be supplied together."
                    )
                req_features = tuple(feature_cols)
                with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                    reader = csv.reader(handle)
                    header_raw = next(reader, None)
                    if not header_raw:
                        raise InputError("CSV file has no header row.")
                    header = [col.strip() for col in header_raw]
                    if any(not col for col in header):
                        raise InputError("CSV header contains empty column names.")
                    if len(set(header)) != len(header):
                        raise InputError("CSV header contains duplicate column names.")
                    col_index = {name: idx for idx, name in enumerate(header)}
                    needed_cols: list[str] = list(req_features)
                    for opt in (patient_id_col, site_id_col, label_col, time_col, event_col):
                        if opt is not None:
                            needed_cols.append(opt)
                    for col in needed_cols:
                        if col not in col_index:
                            raise InputError(f"Column {col!r} not found in CSV header.")
                    raw_rows: list[list[str]] = []
                    for line_num, row in enumerate(reader, start=2):
                        if not row or all(not cell.strip() for cell in row):
                            continue
                        if len(row) != len(header):
                            raise InputError(
                                f"Malformed CSV row at line {line_num}: expected {len(header)} "
                                f"columns, got {len(row)}."
                            )
                        raw_rows.append(row)
                if not raw_rows:
                    raise InputError("CSV contains zero data rows.")

                n_rows = len(raw_rows)
                syn_case_key = "__pyn_auto_case_id__"
                while syn_case_key in col_index:
                    syn_case_key = f"_{syn_case_key}"
                col_buffers: dict[str, list[Any]] = {
                    syn_case_key: [f"CASE_{i:04d}" for i in range(n_rows)]
                }

                syn_pat_key: str | None = None
                if patient_id_col is not None:
                    syn_pat_key = "__pyn_auto_patient_id__"
                    while syn_pat_key in col_index or syn_pat_key == syn_case_key:
                        syn_pat_key = f"_{syn_pat_key}"
                    p_idx = col_index[patient_id_col]
                    pseudo_by_raw: dict[str, str] = {}
                    pat_buf: list[str] = []
                    for r_i, row in enumerate(raw_rows):
                        raw_pid = row[p_idx].strip()
                        if raw_pid.lower() in _MISSING_TOKENS:
                            raise InputError(
                                f"Missing value in patient_id_col {patient_id_col!r} at row {r_i}."
                            )
                        pseudo = pseudo_by_raw.get(raw_pid)
                        if pseudo is None:
                            pseudo = f"PAT_{len(pseudo_by_raw):04d}"
                            pseudo_by_raw[raw_pid] = pseudo
                        pat_buf.append(pseudo)
                    col_buffers[syn_pat_key] = pat_buf

                if site_id_col is not None:
                    s_idx = col_index[site_id_col]
                    site_buf: list[str] = []
                    for row in raw_rows:
                        raw_site = row[s_idx].strip()
                        if raw_site.lower() in _MISSING_TOKENS:
                            raise InputError("CSV site_col contains missing site values.")
                        site_buf.append(raw_site)
                    col_buffers[site_id_col] = site_buf

                for col in req_features:
                    c_idx = col_index[col]
                    col_buffers[col] = [_parse_csv_cell(row[c_idx]) for row in raw_rows]
                for opt in (label_col, time_col, event_col):
                    if opt is not None and opt not in col_buffers:
                        o_idx = col_index[opt]
                        col_buffers[opt] = [_parse_csv_cell(row[o_idx]) for row in raw_rows]

                ds_auto = cls.from_dataframe(
                    col_buffers,
                    case_id_col=syn_case_key,
                    patient_id_col=syn_pat_key,
                    site_id_col=site_id_col,
                    label_col=label_col,
                    time_col=time_col,
                    event_col=event_col,
                    feature_cols=req_features,
                    time_unit=time_unit,
                    sanitize_ids=sanitize_ids,
                )
                return CohortDataset(
                    table=ds_auto.table,
                    blocks=ds_auto.blocks,
                    case_records=ds_auto.case_records,
                    site_ids=ds_auto.site_ids,
                    labels=ds_auto.labels,
                    event_times=ds_auto.event_times,
                    event_observed=ds_auto.event_observed,
                    time_unit=ds_auto.time_unit,
                    subgroups=ds_auto.subgroups,
                    findings=ds_auto.findings,
                    input_digests={**ds_auto.input_digests, "csv_sha256": file_digest},
                    provenance={
                        **ds_auto.provenance,
                        "identifier_policy": (
                            "sanitized" if sanitize_ids else "pseudonymized_by_csv_loader"
                        ),
                        "source_kind": "csv",
                    },
                )

            tab = load_cohort_csv(
                csv_path,
                time_col=time_col,
                event_col=event_col,
                label_col=label_col,
                site_col=site_id_col,
                patient_col=patient_id_col,
                time_unit=time_unit,
            )
            csv_findings: list[Finding] = []
            if patient_id_col is None:
                csv_findings.append(
                    Finding(
                        code="patient_id_defaulted_to_case_id",
                        severity="warning",
                        message=(
                            "patient_id_col was omitted; treating each case_id as an independent "
                            "patient cluster. Supply patient_id_col for multi-sample patients."
                        ),
                    )
                )
            site_tuple: tuple[str, ...] | None = None
            site_changed = False
            if tab.site_ids is not None:
                if any(s is None or not s.strip() for s in tab.site_ids):
                    raise InputError("CSV site_col contains missing site values.")
                site_tuple, site_changed = _resolve_identifiers(
                    [str(s).strip() for s in tab.site_ids],
                    name="site_id",
                    prefix="SITE_",
                    sanitize_ids=sanitize_ids,
                )
            if sanitize_ids:
                detail = (
                    "Raw identifiers were sanitized via sanitize_identifiers."
                    if site_changed
                    else "sanitize_ids=True was enabled; all identifiers already passed validation."
                )
                csv_findings.append(
                    Finding(
                        code="cohort_identifiers_sanitized",
                        severity="info",
                        message=detail,
                    )
                )
            subgroups = (
                {"subgroup": tuple("" if s is None else s for s in tab.subgroups)}
                if tab.subgroups is not None
                else {}
            )
            return cls(
                table=tab.features,
                site_ids=site_tuple,
                labels=tab.labels,
                event_times=tab.event_times,
                event_observed=(
                    tab.event_observed.astype(np.bool_) if tab.event_observed is not None else None
                ),
                time_unit=tab.time_unit or time_unit,
                subgroups=subgroups,
                findings=tuple(csv_findings),
                input_digests={"csv_sha256": file_digest},
                provenance={
                    "identifier_policy": (
                        "sanitized" if sanitize_ids else "pseudonymized_by_csv_loader"
                    ),
                    "patient_id_source": (
                        "explicit_column" if patient_id_col is not None else "case_id_fallback"
                    ),
                    "source_kind": "csv",
                },
            )

        if case_id_col is None:
            raise ContractViolationError(
                "case_id_col is required when feature_blocks or subgroup_cols are provided."
            )
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise InputError("CSV file has no header row.")
            col_buffers: dict[str, list[Any]] = {name: [] for name in reader.fieldnames}
            id_like = {c for c in (case_id_col, patient_id_col, site_id_col, *subgroup_cols) if c}
            for row in reader:
                for name in reader.fieldnames:
                    raw = row.get(name, "")
                    col_buffers[name].append(
                        raw.strip() if name in id_like else _parse_csv_cell(raw)
                    )
        ds = cls.from_dataframe(
            col_buffers,
            case_id_col=case_id_col,
            patient_id_col=patient_id_col,
            site_id_col=site_id_col,
            label_col=label_col,
            time_col=time_col,
            event_col=event_col,
            feature_cols=feature_cols,
            feature_blocks=feature_blocks,
            subgroup_cols=subgroup_cols,
            time_unit=time_unit,
            sanitize_ids=sanitize_ids,
        )
        digests = {**ds.input_digests, "csv_sha256": file_digest}
        prov = {**ds.provenance, "source_kind": "csv"}
        return CohortDataset(
            table=ds.table,
            blocks=ds.blocks,
            case_records=ds.case_records,
            site_ids=ds.site_ids,
            labels=ds.labels,
            event_times=ds.event_times,
            event_observed=ds.event_observed,
            time_unit=ds.time_unit,
            subgroups=ds.subgroups,
            findings=ds.findings,
            input_digests=digests,
            provenance=prov,
        )

    @classmethod
    def from_cbioportal(cls, path: str | Path) -> CohortDataset:
        """Load a multi-block survival :class:`CohortDataset` from a cBioPortal JSON bundle."""
        json_path = Path(path)
        file_digest = sha256_file(json_path)
        cb = load_cbioportal_study_json(json_path)
        combined_names = (
            *(f"clinical:{n}" for n in cb.clinical.feature_names),
            *(f"mutations:{n}" for n in cb.mutations.feature_names),
            *(f"transcriptomics:{n}" for n in cb.transcriptomics.feature_names),
        )
        combined_vals = np.hstack(
            [cb.clinical.values, cb.mutations.values, cb.transcriptomics.values]
        )
        combined = FeatureTable(
            modality="multiomics",
            sample_ids=cb.sample_ids,
            patient_ids=cb.patient_ids,
            feature_names=combined_names,
            values=combined_vals,
        )
        return cls(
            table=combined,
            blocks={
                "clinical": cb.clinical,
                "mutations": cb.mutations,
                "transcriptomics": cb.transcriptomics,
            },
            case_records=cb.case_records,
            event_times=cb.event_times_months,
            event_observed=cb.event_observed.astype(np.bool_),
            time_unit="months",
            findings=cb.findings,
            input_digests={"cbioportal_json_sha256": file_digest},
            provenance={
                "identifier_policy": "pseudonymized_by_cbioportal_loader",
                "patient_id_source": "explicit_column",
                "source_kind": "cbioportal_json",
            },
        )

    @classmethod
    def from_feature_table(
        cls,
        table: FeatureTable,
        *,
        site_ids: Sequence[str] | None = None,
        labels: Sequence[int] | Sequence[bool] | NDArray[Any] | None = None,
        event_times: Sequence[float] | NDArray[Any] | None = None,
        event_observed: Sequence[int | bool] | NDArray[Any] | None = None,
        blocks: Mapping[str, FeatureTable] | None = None,
        subgroups: Mapping[str, Sequence[str]] | None = None,
        time_unit: str = "months",
        sanitize_ids: bool = False,
    ) -> CohortDataset:
        """Wrap an existing :class:`FeatureTable` with aligned sites, outcomes, and blocks."""
        if not isinstance(cast(Any, table), FeatureTable):
            raise ContractViolationError("table must be a FeatureTable instance.")
        if type(sanitize_ids) is not bool:
            raise ContractViolationError("sanitize_ids must be a boolean.")

        orig_sample_ids = table.sample_ids
        orig_patient_ids = table.patient_ids
        validated_blocks: dict[str, FeatureTable] = {}
        if blocks is not None:
            for name, blk in blocks.items():
                if type(name) is not str or not name.strip():
                    raise ContractViolationError(
                        "CohortDataset.blocks keys must be non-empty strings."
                    )
                if not isinstance(cast(Any, blk), FeatureTable):
                    raise ContractViolationError(
                        f"CohortDataset.blocks[{name!r}] must be a FeatureTable instance."
                    )
                if blk.sample_ids != orig_sample_ids or blk.patient_ids != orig_patient_ids:
                    raise ContractViolationError(
                        f"CohortDataset.blocks[{name!r}] must share identical sample_ids and "
                        "patient_ids order with table."
                    )
                validated_blocks[name] = blk

        findings: list[Finding] = []
        any_sanitized = False
        if sanitize_ids:
            c_ids, c_changed = _resolve_identifiers(
                list(orig_sample_ids), name="case_id", prefix="CASE_", sanitize_ids=True
            )
            p_ids, p_changed = _resolve_identifiers(
                list(orig_patient_ids), name="patient_id", prefix="PAT_", sanitize_ids=True
            )
            any_sanitized = c_changed or p_changed
            table = FeatureTable(
                modality=table.modality,
                sample_ids=c_ids,
                patient_ids=p_ids,
                feature_names=table.feature_names,
                values=table.values,
                units=dict(table.units),
                lineage=table.lineage,
            )
            validated_blocks = {
                name: FeatureTable(
                    modality=blk.modality,
                    sample_ids=c_ids,
                    patient_ids=p_ids,
                    feature_names=blk.feature_names,
                    values=blk.values,
                    units=dict(blk.units),
                    lineage=blk.lineage,
                )
                for name, blk in validated_blocks.items()
            }
        else:
            _resolve_identifiers(
                list(orig_sample_ids), name="case_id", prefix="CASE_", sanitize_ids=False
            )
            _resolve_identifiers(
                list(orig_patient_ids), name="patient_id", prefix="PAT_", sanitize_ids=False
            )

        sites_out: tuple[str, ...] | None = None
        if site_ids is not None:
            sites_out, site_changed = _resolve_identifiers(
                list(site_ids), name="site_id", prefix="SITE_", sanitize_ids=sanitize_ids
            )
            any_sanitized = any_sanitized or site_changed

        if sanitize_ids:
            detail = (
                "Raw identifiers were sanitized via sanitize_identifiers."
                if any_sanitized
                else "sanitize_ids=True was enabled; all identifiers already passed validation."
            )
            findings.append(
                Finding(
                    code="cohort_identifiers_sanitized",
                    severity="info",
                    message=detail,
                )
            )
        lbl_out = _parse_binary_labels(labels, name="labels") if labels is not None else None
        t_out: NDArray[np.float64] | None = None
        e_out: NDArray[np.bool_] | None = None
        if (event_times is None) != (event_observed is None):
            raise ContractViolationError(
                "event_times and event_observed must be provided together."
            )
        if event_times is not None and event_observed is not None:
            t_out, e_out = validate_survival_time_events(event_times, event_observed)
        sg_out = {k: tuple(str(v) for v in vs) for k, vs in (subgroups or {}).items()}
        return cls(
            table=table,
            blocks=validated_blocks,
            site_ids=sites_out,
            labels=lbl_out,
            event_times=t_out,
            event_observed=e_out,
            time_unit=time_unit,
            subgroups=sg_out,
            findings=tuple(findings),
            provenance={
                "identifier_policy": "sanitized" if sanitize_ids else "strict_validated",
                "patient_id_source": "explicit_column",
                "source_kind": "feature_table",
            },
        )

    def subset(self, case_ids: Sequence[str]) -> CohortDataset:
        """Return a new :class:`CohortDataset` filtered and ordered by ``case_ids``."""
        sub_table = self.table.subset_samples(case_ids)
        index_by_case = {cid: i for i, cid in enumerate(self.sample_ids)}
        indices = [index_by_case[cid] for cid in sub_table.sample_ids]
        idx_arr = np.asarray(indices, dtype=np.int64)
        return CohortDataset(
            table=sub_table,
            blocks={k: blk.subset_samples(sub_table.sample_ids) for k, blk in self.blocks.items()},
            case_records=tuple(self.case_records[i] for i in indices),
            site_ids=(
                tuple(self.site_ids[i] for i in indices) if self.site_ids is not None else None
            ),
            labels=(self.labels[idx_arr] if self.labels is not None else None),
            event_times=(self.event_times[idx_arr] if self.event_times is not None else None),
            event_observed=(
                self.event_observed[idx_arr] if self.event_observed is not None else None
            ),
            time_unit=self.time_unit,
            subgroups={k: tuple(vs[i] for i in indices) for k, vs in self.subgroups.items()},
            findings=self.findings,
            provenance={**self.provenance, "subset_n_samples": len(indices)},
        )

    def with_block(self, name: str, block: FeatureTable) -> CohortDataset:
        """Return a copy with an added or replaced named feature block."""
        if type(name) is not str or not name.strip():
            raise ContractViolationError("Block name must be a non-empty string.")
        if not isinstance(cast(Any, block), FeatureTable):
            raise ContractViolationError("block must be a FeatureTable instance.")
        new_blocks = {**self.blocks, name: block}
        return CohortDataset(
            table=self.table,
            blocks=new_blocks,
            case_records=self.case_records,
            site_ids=self.site_ids,
            labels=self.labels,
            event_times=self.event_times,
            event_observed=self.event_observed,
            time_unit=self.time_unit,
            subgroups=self.subgroups,
            findings=self.findings,
            input_digests={**self.input_digests},
            provenance=self.provenance,
        )

    def audit_integrity(
        self,
        *,
        placeholder_ids: Sequence[str] | None = None,
        max_cases_per_patient_warning: int = 5,
        max_patient_share_warning: float = 0.5,
        max_missingness_gap: float = 0.15,
        max_label_discordance: float = 0.1,
        max_prevalence_spread: float = 0.15,
        max_smd_warning: float = 0.2,
        max_metadata_columns: int = 32,
    ) -> CohortAuditResult:
        """Delegate pre-modeling cohort integrity auditing to :func:`audit_cohort_integrity`."""
        sorted_names = sorted(set(self.table.feature_names))[:max_metadata_columns]
        col_idx = {name: i for i, name in enumerate(self.table.feature_names)}
        rows: list[CohortRow] = []
        for i in range(self.n_samples):
            metadata: dict[str, Any] = {}
            for name in sorted_names:
                val = float(self.table.values[i, col_idx[name]])
                metadata[name] = val if math.isfinite(val) else None
            if self.labels is not None:
                lbl: int | None = int(self.labels[i])
            elif self.event_observed is not None:
                lbl = int(self.event_observed[i])
            else:
                lbl = None
            rows.append(
                CohortRow(
                    case_id=self.sample_ids[i],
                    patient_id=self.patient_ids[i],
                    site_id=(self.site_ids[i] if self.site_ids is not None else None),
                    label=lbl,
                    metadata=metadata,
                )
            )
        return audit_cohort_integrity(
            rows,
            placeholder_ids=placeholder_ids,
            max_cases_per_patient_warning=max_cases_per_patient_warning,
            max_patient_share_warning=max_patient_share_warning,
            max_missingness_gap=max_missingness_gap,
            max_label_discordance=max_label_discordance,
            max_prevalence_spread=max_prevalence_spread,
            max_smd_warning=max_smd_warning,
        )

    def split(
        self,
        *,
        train_fraction: float = 0.70,
        val_fraction: float = 0.15,
        test_fraction: float = 0.15,
        stratify: bool = False,
        seed: int = 0,
    ) -> SplitAssignment:
        """Create a patient-grouped train/val/test :class:`SplitAssignment`."""
        return group_split_cases(
            self.case_records,
            train_fraction=train_fraction,
            val_fraction=val_fraction,
            test_fraction=test_fraction,
            stratify=stratify,
            seed=seed,
        )

    def cv_plan(
        self,
        *,
        strategy: Literal["leave_site_out", "group_kfold"] = "leave_site_out",
        n_splits: int = 5,
        stratify: bool = False,
        seed: int = 0,
    ) -> CrossValidationPlan:
        """Create a deterministic :class:`CrossValidationPlan`."""
        if strategy == "leave_site_out":
            return leave_site_out_splits(self.case_records)
        if strategy == "group_kfold":
            return group_kfold_cases(
                self.case_records,
                n_splits=n_splits,
                stratify=stratify,
                seed=seed,
            )
        raise ContractViolationError(
            f"Unsupported strategy {strategy!r}; expected 'leave_site_out' or 'group_kfold'."
        )

    def nested_plan(
        self,
        *,
        outer_strategy: Literal["leave_site_out", "group_kfold"] = "leave_site_out",
        n_outer_splits: int = 5,
        n_inner_splits: int = 5,
        stratify: bool = False,
        seed: int = 0,
    ) -> NestedSplitPlan:
        """Create a deterministic leakage-free :class:`NestedSplitPlan`."""
        return nested_splits(
            self.case_records,
            outer_strategy=outer_strategy,
            n_outer_splits=n_outer_splits,
            n_inner_splits=n_inner_splits,
            stratify=stratify,
            seed=seed,
        )

    def harmonize_combat(
        self,
        split: SplitAssignment,
        *,
        n_iter: int = 15,
    ) -> tuple[CohortDataset, CombatParameters]:
        """Fit ComBat strictly on ``split.train`` and transform all rows without refitting.

        Accepts **only** a :class:`SplitAssignment`. Cross-validation and nested
        CV plans are rejected explicitly because fold-wise harmonization must run
        inside :meth:`AuditWorkflow.evaluate_classification` with
        ``combat_harmonize=True`` to prevent cross-fold leakage.
        """
        if not isinstance(cast(Any, split), SplitAssignment):
            raise ContractViolationError(
                "harmonize_combat requires a SplitAssignment (got "
                f"{type(split).__name__}). For cross-validation plans, pass "
                "combat_harmonize=True to AuditWorkflow.evaluate_classification(...)."
            )
        if self.site_ids is None:
            raise ContractViolationError("harmonize_combat requires CohortDataset.site_ids.")
        index_by_case = {cid: i for i, cid in enumerate(self.sample_ids)}
        train_case_ids = split.case_ids("train")
        if not train_case_ids:
            raise ContractViolationError("SplitAssignment.train must not be empty.")
        train_idx: list[int] = []
        for cid in train_case_ids:
            if cid not in index_by_case:
                raise ContractViolationError(
                    f"SplitAssignment.train references unknown case_id {cid!r}."
                )
            train_idx.append(index_by_case[cid])

        harm_table, params = self.table.combat_harmonize(
            self.site_ids,
            fit_indices=train_idx,
            n_iter=n_iter,
        )
        harm_feature_set = set(harm_table.feature_names)
        harm_blocks: dict[str, FeatureTable] = {}
        for blk_name, blk in self.blocks.items():
            if set(blk.feature_names).issubset(harm_feature_set):
                sliced = harm_table.select_features(blk.feature_names)
                harm_blocks[blk_name] = FeatureTable(
                    modality=blk.modality,
                    sample_ids=sliced.sample_ids,
                    patient_ids=sliced.patient_ids,
                    feature_names=sliced.feature_names,
                    values=sliced.values,
                    units=dict(blk.units),
                    lineage=(*blk.lineage, sliced.lineage[-1]),
                )
            else:
                blk_harm, _ = blk.combat_harmonize(
                    self.site_ids,
                    fit_indices=train_idx,
                    n_iter=n_iter,
                )
                harm_blocks[blk_name] = blk_harm

        harmonized = CohortDataset(
            table=harm_table,
            blocks=harm_blocks,
            case_records=self.case_records,
            site_ids=self.site_ids,
            labels=self.labels,
            event_times=self.event_times,
            event_observed=self.event_observed,
            time_unit=self.time_unit,
            subgroups=self.subgroups,
            findings=self.findings,
            provenance={
                **self.provenance,
                "combat_fit_scope": "split_train_only",
                "combat_split_digest": split.digest(),
                "combat_n_iter": n_iter,
            },
        )
        return harmonized, params

    def to_column_dict(self) -> dict[str, NDArray[Any]]:
        """Export feature columns and aligned metadata/outcome arrays as fresh copies."""
        out = self.table.to_column_dict()
        extras: list[tuple[str, NDArray[Any]]] = []
        if self.site_ids is not None:
            extras.append(("site_id", np.asarray(self.site_ids, dtype=object)))
        if self.labels is not None:
            extras.append(("label", self.labels.copy()))
        if self.event_times is not None and self.event_observed is not None:
            extras.append(("event_time", self.event_times.copy()))
            extras.append(("event_observed", self.event_observed.copy()))
        for key, vals in self.subgroups.items():
            extras.append((key, np.asarray(vals, dtype=object)))
        for key, arr in extras:
            if key in out:
                raise ContractViolationError(
                    f"Column name collision while exporting CohortDataset.to_column_dict(): "
                    f"{key!r} is already present."
                )
            out[key] = arr
        return out
