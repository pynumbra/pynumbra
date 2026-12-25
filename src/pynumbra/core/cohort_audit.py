# SPDX-License-Identifier: Apache-2.0
"""Domain-agnostic pre-modeling cohort, metadata, and label integrity auditing."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from pynumbra.core.findings import Finding
from pynumbra.errors import InputError

__all__ = [
    "CohortAuditResult",
    "CohortRow",
    "CovariateShiftSummary",
    "CovariateSiteStats",
    "LabelDiscordanceSummary",
    "PatientCluster",
    "audit_cohort_integrity",
]

_UNSPECIFIED_SITE = "__unspecified__"
_DEFAULT_PLACEHOLDER_IDS: tuple[str, ...] = (
    "unknown",
    "na",
    "n/a",
    "none",
    "null",
    "anon",
    "anonymous",
    "0",
    "0000",
)


def _json_safe(value: Any) -> Any:
    """Recursively convert a value to strict RFC-8259 JSON-compatible objects."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(cast(Any, value))
    if isinstance(value, (int, np.integer)):
        return int(cast(Any, value))
    if isinstance(value, (float, np.floating)):
        numeric = float(cast(Any, value))
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        items = sorted(
            ((str(key), _json_safe(item)) for key, item in mapping.items()),
            key=lambda pair: pair[0],
        )
        return {key: item for key, item in items}
    if isinstance(value, (list, tuple)):
        sequence = cast(Sequence[Any], value)
        return [_json_safe(item) for item in sequence]
    if isinstance(value, np.ndarray):
        array_items = cast(list[Any], value.tolist())
        return [_json_safe(item) for item in array_items]
    if isinstance(value, (set, frozenset)):
        set_items = cast(set[Any] | frozenset[Any], value)
        return sorted((_json_safe(item) for item in set_items), key=lambda item: str(item))
    return str(value)


def _require_nonempty_string(name: str, value: Any) -> str:
    """Validate that an input is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{name} must be a non-empty string.")
    return value


def _is_missing(value: Any) -> bool:
    """Return True for None, empty/whitespace strings, and NaN values."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (float, np.floating)):
        return bool(math.isnan(float(cast(Any, value))))
    return False


def _is_number(value: Any) -> bool:
    """Return True for real numeric scalars excluding booleans."""
    if isinstance(value, (bool, np.bool_)):
        return False
    return isinstance(value, (int, float, np.integer, np.floating))


_LabelIdentity = tuple[Any, ...]


def _label_identity(value: Any) -> _LabelIdentity:
    """Return a typed, precision-preserving identity key for a label value."""
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(cast(Any, value)))
    if isinstance(value, (int, np.integer)):
        return ("number", Fraction(int(cast(Any, value))))
    if isinstance(value, (float, np.floating)):
        numeric = float(cast(Any, value))
        if math.isinf(numeric):
            return ("infinity", numeric)
        return ("number", Fraction(numeric))
    type_name = f"{type(value).__module__}.{type(value).__qualname__}"
    return ("other", type_name, str(value))


def _identity_sort_key(identity: _LabelIdentity) -> tuple[str, str]:
    """Return a deterministic sort key for a label identity tuple."""
    return (str(identity[0]), str(identity[1:]))


def _label_base_token(identity: _LabelIdentity) -> str:
    """Return a human-readable base token for a label identity."""
    tag = str(identity[0])
    value = identity[1]
    if tag == "str":
        return str(value)
    if tag == "bool":
        return "True" if bool(value) else "False"
    if tag == "number":
        fraction = cast(Fraction, value)
        if fraction.denominator == 1:
            return str(fraction.numerator)
        return format(float(fraction), ".15g")
    if tag == "infinity":
        return str(value)
    return str(identity[2])


def _label_display_tokens(identities: Iterable[_LabelIdentity]) -> dict[_LabelIdentity, str]:
    """Assign deterministic, collision-free display tokens to label identities."""
    ordered = sorted(set(identities), key=_identity_sort_key)
    bases = {identity: _label_base_token(identity) for identity in ordered}
    base_counts = Counter(bases.values())
    used = {base for base, count in base_counts.items() if count == 1}
    mapping: dict[_LabelIdentity, str] = {}
    for identity in ordered:
        base = bases[identity]
        if base_counts[base] == 1:
            mapping[identity] = base
        else:
            candidate = f"{identity[0]}:{base}"
            suffix = 2
            while candidate in used:
                candidate = f"{identity[0]}:{base}#{suffix}"
                suffix += 1
            used.add(candidate)
            mapping[identity] = candidate
    return mapping


def _timepoint_token(value: Any) -> str | None:
    """Return a deterministic timepoint token, or None when missing."""
    if _is_missing(value):
        return None
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, np.integer)):
        return str(int(cast(Any, value)))
    numeric = float(value)
    return str(numeric) if not math.isfinite(numeric) else format(numeric, ".15g")


def _site_key(site_id: str | None) -> str:
    """Return the reporting site label, using a sentinel when absent."""
    if site_id is None or not site_id.strip():
        return _UNSPECIFIED_SITE
    return site_id.strip()


@dataclass(frozen=True, slots=True)
class CohortRow:
    """One domain-agnostic cohort row for pre-modeling integrity auditing.

    Parameters
    ----------
    case_id : str
        Non-empty pseudonymous case identifier. Duplicate values are reported.
    patient_id : str
        Non-empty pseudonymous patient identifier used for grouping checks.
    site_id : str | None, optional
        Optional site or source identifier. Missing values are reported under
        the ``"__unspecified__"`` site bucket.
    timepoint : float | str | None, optional
        Optional longitudinal timepoint value. ``NaN`` and blank strings are
        treated as missing.
    label : Any, optional
        Primary classification label. ``None``, blank strings, and ``NaN`` are
        treated as missing.
    secondary_labels : Mapping[str, Any], optional
        Mapping from secondary label source name to that source's label value.
    metadata : Mapping[str, Any], optional
        Arbitrary row metadata used for missingness and covariate shift checks.
    """

    case_id: str
    patient_id: str
    site_id: str | None = None
    timepoint: float | str | None = None
    label: Any = None
    secondary_labels: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        """Validate required identifiers and freeze mapping fields."""
        _require_nonempty_string("case_id", self.case_id)
        _require_nonempty_string("patient_id", self.patient_id)
        site_id_raw: Any = self.site_id
        if site_id_raw is not None and not isinstance(site_id_raw, str):
            raise InputError("site_id must be a string or None.")
        timepoint_raw: Any = self.timepoint
        if timepoint_raw is not None and (
            isinstance(timepoint_raw, (bool, np.bool_))
            or not isinstance(timepoint_raw, (str, int, float, np.integer, np.floating))
        ):
            raise InputError("timepoint must be a float, string, or None.")
        for field_name in ("secondary_labels", "metadata"):
            mapping_raw: Any = getattr(self, field_name)
            if not isinstance(mapping_raw, Mapping):
                raise InputError(f"{field_name} must be a mapping.")
            mapping = cast(Mapping[Any, Any], mapping_raw)
            copied: dict[str, Any] = {}
            for key, value in mapping.items():
                if not isinstance(key, str) or not key.strip():
                    raise InputError(f"{field_name} keys must be non-empty strings.")
                copied[key] = value
            object.__setattr__(self, field_name, MappingProxyType(copied))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the row to a strict JSON-compatible dictionary."""
        return {
            "case_id": self.case_id,
            "patient_id": self.patient_id,
            "site_id": self.site_id,
            "timepoint": _json_safe(self.timepoint),
            "label": _json_safe(self.label),
            "secondary_labels": _json_safe(self.secondary_labels),
            "metadata": _json_safe(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class PatientCluster:
    """Repeated-patient cluster with longitudinal timepoint counts.

    Parameters
    ----------
    patient_id : str
        Repeated pseudonymous patient identifier.
    case_ids : tuple[str, ...]
        Sorted case identifiers belonging to the patient.
    site_ids : tuple[str, ...]
        Sorted distinct site labels observed for the patient.
    case_count : int
        Number of rows belonging to the patient.
    timepoint_counts : Mapping[str, int]
        Counts of non-missing timepoint tokens.
    distinct_timepoint_count : int
        Number of distinct non-missing timepoint tokens.
    missing_timepoint_count : int
        Number of rows without a timepoint value.
    cross_site : bool
        True when the patient appears under more than one distinct known site.
    """

    patient_id: str
    case_ids: tuple[str, ...]
    site_ids: tuple[str, ...]
    case_count: int
    timepoint_counts: Mapping[str, int]
    distinct_timepoint_count: int
    missing_timepoint_count: int
    cross_site: bool

    def __post_init__(self) -> None:
        """Freeze identifiers, sequence fields, and timepoint count mapping."""
        object.__setattr__(self, "case_ids", tuple(self.case_ids))
        object.__setattr__(self, "site_ids", tuple(self.site_ids))
        object.__setattr__(self, "timepoint_counts", MappingProxyType(dict(self.timepoint_counts)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the cluster to a strict JSON-compatible dictionary."""
        return {
            "patient_id": self.patient_id,
            "case_ids": list(self.case_ids),
            "site_ids": list(self.site_ids),
            "case_count": self.case_count,
            "timepoint_counts": _json_safe(self.timepoint_counts),
            "distinct_timepoint_count": self.distinct_timepoint_count,
            "missing_timepoint_count": self.missing_timepoint_count,
            "cross_site": self.cross_site,
        }


@dataclass(frozen=True, slots=True)
class LabelDiscordanceSummary:
    """Primary-versus-secondary label agreement and discordance summary.

    Parameters
    ----------
    secondary_label : str
        Secondary label source key.
    n_compared : int
        Number of rows where both primary and secondary labels are non-missing.
    discordant_count : int
        Number of compared rows with unequal labels.
    agreement_rate : float | None
        Exact agreement fraction, or None when no rows were compared.
    discordance_rate : float | None
        Discordance fraction, or None when no rows were compared.
    cohen_kappa : float | None
        Cohen's kappa, or None for degenerate single-class comparisons.
    confusion : Mapping[str, Mapping[str, int]]
        Nested primary label -> secondary label -> count confusion matrix.
    per_site_discordance : Mapping[str, int]
        Discordant counts for each site with at least one compared row.
    per_site_compared : Mapping[str, int]
        Compared counts for each site with at least one compared row.
    per_site_discordance_rate : Mapping[str, float | None]
        Discordance rates for each site with at least one compared row.
    """

    secondary_label: str
    n_compared: int
    discordant_count: int
    agreement_rate: float | None
    discordance_rate: float | None
    cohen_kappa: float | None
    confusion: Mapping[str, Mapping[str, int]]
    per_site_discordance: Mapping[str, int]
    per_site_compared: Mapping[str, int]
    per_site_discordance_rate: Mapping[str, float | None]

    def __post_init__(self) -> None:
        """Freeze nested confusion and per-site mappings."""
        frozen_confusion = MappingProxyType(
            {key: MappingProxyType(dict(value)) for key, value in self.confusion.items()}
        )
        object.__setattr__(self, "confusion", frozen_confusion)
        for field_name in (
            "per_site_discordance",
            "per_site_compared",
            "per_site_discordance_rate",
        ):
            object.__setattr__(
                self,
                field_name,
                MappingProxyType(dict(getattr(self, field_name))),
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the discordance summary to a strict JSON-compatible dictionary."""
        return {
            "secondary_label": self.secondary_label,
            "n_compared": self.n_compared,
            "discordant_count": self.discordant_count,
            "agreement_rate": _json_safe(self.agreement_rate),
            "discordance_rate": _json_safe(self.discordance_rate),
            "cohen_kappa": _json_safe(self.cohen_kappa),
            "confusion": _json_safe(self.confusion),
            "per_site_discordance": _json_safe(self.per_site_discordance),
            "per_site_compared": _json_safe(self.per_site_compared),
            "per_site_discordance_rate": _json_safe(self.per_site_discordance_rate),
        }


@dataclass(frozen=True, slots=True)
class CovariateSiteStats:
    """Descriptive finite-value statistics for one site and numeric field.

    Parameters
    ----------
    n_finite : int
        Number of finite numeric values used for statistics.
    median : float | None
        Median value, or None when no finite values exist.
    iqr : float | None
        Interquartile range (75th minus 25th percentile), or None when empty.
    mean : float | None
        Arithmetic mean, or None when no finite values exist.
    std : float | None
        Population standard deviation (``ddof=0``), or None when empty.
    """

    n_finite: int
    median: float | None
    iqr: float | None
    mean: float | None
    std: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the site statistics to a strict JSON-compatible dictionary."""
        return {
            "n_finite": self.n_finite,
            "median": _json_safe(self.median),
            "iqr": _json_safe(self.iqr),
            "mean": _json_safe(self.mean),
            "std": _json_safe(self.std),
        }


@dataclass(frozen=True, slots=True)
class CovariateShiftSummary:
    """Cross-site numeric covariate shift summary for one metadata field.

    Standardized mean differences use the pooled population standard deviation
    ``sqrt((std_a**2 + std_b**2) / 2)`` with ``ddof=0`` per-site standard
    deviations. Signed pairwise SMD values are ordered by lexicographically
    sorted site names (``mean(site_a) - mean(site_b)``).

    Parameters
    ----------
    field_name : str
        Numeric metadata field name.
    site_stats : Mapping[str, CovariateSiteStats]
        Per-site descriptive statistics.
    pairwise_smd : Mapping[str, float | None]
        Signed standardized mean difference per ``"site_a|site_b"`` pair.
    max_abs_smd : float | None
        Maximum pairwise absolute SMD, or None when fewer than two sites have
        finite values. Infinite values are serialized as None by ``to_dict``.
    max_smd_site_pair : tuple[str, str] | None
        Site pair attaining ``max_abs_smd``.
    """

    field_name: str
    site_stats: Mapping[str, CovariateSiteStats]
    pairwise_smd: Mapping[str, float | None]
    max_abs_smd: float | None
    max_smd_site_pair: tuple[str, str] | None

    def __post_init__(self) -> None:
        """Freeze site statistics, pairwise SMD mappings, and site pair."""
        object.__setattr__(self, "site_stats", MappingProxyType(dict(self.site_stats)))
        object.__setattr__(self, "pairwise_smd", MappingProxyType(dict(self.pairwise_smd)))
        if self.max_smd_site_pair is not None:
            object.__setattr__(self, "max_smd_site_pair", tuple(self.max_smd_site_pair))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the covariate shift summary to a strict JSON-compatible dictionary."""
        return {
            "field_name": self.field_name,
            "site_stats": {
                site: stats.to_dict() for site, stats in sorted(self.site_stats.items())
            },
            "pairwise_smd": _json_safe(self.pairwise_smd),
            "max_abs_smd": _json_safe(self.max_abs_smd),
            "max_smd_site_pair": (
                list(self.max_smd_site_pair) if self.max_smd_site_pair is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class CohortAuditResult:
    """Immutable pre-modeling cohort integrity audit report.

    Parameters are the serialized result fields documented in
    :func:`audit_cohort_integrity`, including duplicate and repeated patient
    summaries, missingness tables, label discordance summaries, prevalence and
    covariate shift summaries, and structured findings.
    """

    n_rows: int
    n_unique_cases: int
    n_unique_patients: int
    sites: tuple[str, ...]
    duplicate_case_ids: tuple[str, ...]
    duplicate_case_counts: Mapping[str, int]
    repeat_patient_clusters: tuple[PatientCluster, ...]
    cross_site_patient_ids: tuple[str, ...]
    placeholder_patient_id_counts: Mapping[str, int]
    placeholder_row_count: int
    patient_id_collapse_flagged: bool
    max_cases_per_patient: int
    max_patient_case_share: float
    metadata_columns: tuple[str, ...]
    overall_missingness: Mapping[str, float]
    site_missingness: Mapping[str, Mapping[str, float]]
    missingness_gap_by_field: Mapping[str, float]
    max_missingness_gap: float
    label_discordance: Mapping[str, LabelDiscordanceSummary]
    site_class_counts: Mapping[str, Mapping[str, int]]
    site_label_prevalence: Mapping[str, Mapping[str, float]]
    max_prevalence_spread: float
    prevalence_shift_flagged: bool
    numeric_covariate_shift: Mapping[str, CovariateShiftSummary]
    findings: tuple[Finding, ...]

    def __post_init__(self) -> None:
        """Freeze collected mappings and sequence fields."""
        for tuple_field in (
            "sites",
            "duplicate_case_ids",
            "repeat_patient_clusters",
            "cross_site_patient_ids",
            "metadata_columns",
            "findings",
        ):
            object.__setattr__(self, tuple_field, tuple(getattr(self, tuple_field)))
        for mapping_field in (
            "duplicate_case_counts",
            "placeholder_patient_id_counts",
            "overall_missingness",
            "missingness_gap_by_field",
        ):
            object.__setattr__(
                self,
                mapping_field,
                MappingProxyType(dict(getattr(self, mapping_field))),
            )
        object.__setattr__(
            self,
            "site_missingness",
            MappingProxyType(
                {
                    site: MappingProxyType(dict(fields))
                    for site, fields in self.site_missingness.items()
                }
            ),
        )
        object.__setattr__(
            self,
            "site_class_counts",
            MappingProxyType(
                {
                    site: MappingProxyType(dict(counts))
                    for site, counts in self.site_class_counts.items()
                }
            ),
        )
        object.__setattr__(
            self,
            "site_label_prevalence",
            MappingProxyType(
                {
                    site: MappingProxyType(dict(rates))
                    for site, rates in self.site_label_prevalence.items()
                }
            ),
        )
        object.__setattr__(
            self,
            "label_discordance",
            MappingProxyType(dict(self.label_discordance)),
        )
        object.__setattr__(
            self,
            "numeric_covariate_shift",
            MappingProxyType(dict(self.numeric_covariate_shift)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a strict RFC-8259 JSON-compatible dictionary."""
        return {
            "n_rows": self.n_rows,
            "n_unique_cases": self.n_unique_cases,
            "n_unique_patients": self.n_unique_patients,
            "sites": list(self.sites),
            "duplicate_case_ids": list(self.duplicate_case_ids),
            "duplicate_case_counts": _json_safe(self.duplicate_case_counts),
            "repeat_patient_clusters": [
                cluster.to_dict() for cluster in self.repeat_patient_clusters
            ],
            "cross_site_patient_ids": list(self.cross_site_patient_ids),
            "placeholder_patient_id_counts": _json_safe(self.placeholder_patient_id_counts),
            "placeholder_row_count": self.placeholder_row_count,
            "patient_id_collapse_flagged": self.patient_id_collapse_flagged,
            "max_cases_per_patient": self.max_cases_per_patient,
            "max_patient_case_share": _json_safe(self.max_patient_case_share),
            "metadata_columns": list(self.metadata_columns),
            "overall_missingness": _json_safe(self.overall_missingness),
            "site_missingness": _json_safe(self.site_missingness),
            "missingness_gap_by_field": _json_safe(self.missingness_gap_by_field),
            "max_missingness_gap": _json_safe(self.max_missingness_gap),
            "label_discordance": {
                key: value.to_dict() for key, value in sorted(self.label_discordance.items())
            },
            "site_class_counts": _json_safe(self.site_class_counts),
            "site_label_prevalence": _json_safe(self.site_label_prevalence),
            "max_prevalence_spread": _json_safe(self.max_prevalence_spread),
            "prevalence_shift_flagged": self.prevalence_shift_flagged,
            "numeric_covariate_shift": {
                key: value.to_dict() for key, value in sorted(self.numeric_covariate_shift.items())
            },
            "findings": [finding.to_dict() for finding in self.findings],
        }

    def to_markdown(self) -> str:
        """Render a deterministic Markdown summary and findings list."""
        lines = [
            "# Cohort Integrity Audit",
            "",
            "## Summary",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Rows | {self.n_rows} |",
            f"| Unique cases | {self.n_unique_cases} |",
            f"| Unique patients | {self.n_unique_patients} |",
            f"| Sites | {len(self.sites)} |",
            f"| Duplicate case IDs | {len(self.duplicate_case_ids)} |",
            f"| Cross-site patient IDs | {len(self.cross_site_patient_ids)} |",
            f"| Placeholder rows | {self.placeholder_row_count} |",
            f"| Patient collapse flagged | {'yes' if self.patient_id_collapse_flagged else 'no'} |",
            f"| Max cases per patient | {self.max_cases_per_patient} |",
            f"| Max patient case share | {_format_float(self.max_patient_case_share)} |",
            f"| Max site missingness gap | {_format_float(self.max_missingness_gap)} |",
            f"| Max prevalence spread | {_format_float(self.max_prevalence_spread)} |",
            "",
            "## Site-Stratified Missingness",
            "",
            "| Site | Field | Missing Rate |",
            "| --- | --- | --- |",
        ]
        for site in sorted(self.site_missingness):
            for field_name in sorted(self.site_missingness[site]):
                rate = self.site_missingness[site][field_name]
                lines.append(
                    f"| {_md_cell(site)} | {_md_cell(field_name)} | {_format_float(rate)} |"
                )
        lines.extend(
            [
                "",
                "## Label Discordance",
                "",
                "| Source | Compared | Discordant | Agreement | Cohen's Kappa |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for source in sorted(self.label_discordance):
            summary = self.label_discordance[source]
            lines.append(
                f"| {_md_cell(source)} | {summary.n_compared} | {summary.discordant_count} | "
                f"{_format_float(summary.agreement_rate)} | "
                f"{_format_float(summary.cohen_kappa)} |"
            )
        lines.extend(
            [
                "",
                "### Discordance by Site",
                "",
                "| Source | Site | Compared | Discordant | Discordance Rate |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for source in sorted(self.label_discordance):
            summary = self.label_discordance[source]
            for site in sorted(summary.per_site_compared):
                compared = summary.per_site_compared[site]
                discordant = summary.per_site_discordance.get(site, 0)
                rate = summary.per_site_discordance_rate.get(site)
                lines.append(
                    f"| {_md_cell(source)} | {_md_cell(site)} | {compared} | "
                    f"{discordant} | {_format_float(rate)} |"
                )
        lines.extend(
            [
                "",
                "## Site Label Prevalence",
                "",
                "| Site | Class | Count | Prevalence |",
                "| --- | --- | --- | --- |",
            ]
        )
        for site in sorted(self.site_class_counts):
            for label_token in sorted(self.site_class_counts[site]):
                count = self.site_class_counts[site][label_token]
                prevalence = self.site_label_prevalence.get(site, {}).get(label_token, 0.0)
                lines.append(
                    f"| {_md_cell(site)} | {_md_cell(label_token)} | {count} | "
                    f"{_format_float(prevalence)} |"
                )
        lines.extend(
            [
                "",
                "## Cross-Site Covariate Shift",
                "",
                "| Field | Site | Finite Count | Median | IQR | Mean | Std |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for field_name in sorted(self.numeric_covariate_shift):
            summary = self.numeric_covariate_shift[field_name]
            for site in sorted(summary.site_stats):
                stats = summary.site_stats[site]
                lines.append(
                    f"| {_md_cell(field_name)} | {_md_cell(site)} | {stats.n_finite} | "
                    f"{_format_float(stats.median)} | {_format_float(stats.iqr)} | "
                    f"{_format_float(stats.mean)} | {_format_float(stats.std)} |"
                )
        lines.extend(
            [
                "",
                "### Pairwise Standardized Mean Differences",
                "",
                "| Field | Site Pair | SMD |",
                "| --- | --- | --- |",
            ]
        )
        for field_name in sorted(self.numeric_covariate_shift):
            summary = self.numeric_covariate_shift[field_name]
            for pair in sorted(summary.pairwise_smd):
                lines.append(
                    f"| {_md_cell(field_name)} | {_md_cell(pair)} | "
                    f"{_format_float(summary.pairwise_smd[pair])} |"
                )
        lines.extend(["", "## Findings", ""])
        if self.findings:
            for finding in self.findings:
                lines.append(
                    f"- **[{finding.severity}] `{finding.code}`**: {_md_cell(finding.message)}"
                )
        else:
            lines.append("- No findings.")
        return "\n".join(lines) + "\n"


def _format_float(value: float | None) -> str:
    """Format an optional numeric value deterministically for Markdown."""
    if value is None:
        return "n/a"
    if not math.isfinite(value):
        return "-inf" if value < 0 else "inf"
    return f"{value:.3f}"


def _md_cell(value: str) -> str:
    """Escape a string for use inside a Markdown table cell or list item."""
    return value.replace("|", "\\|").replace("\n", " ")


def _coerce_row(row: CohortRow | Mapping[str, Any], index: int) -> CohortRow:
    """Validate and coerce one input row into a CohortRow."""
    if isinstance(row, CohortRow):
        return row
    row_raw: Any = row
    if not isinstance(row_raw, Mapping):
        raise InputError(
            f"Row at index {index} must be a CohortRow or mapping, got {type(row_raw).__name__}."
        )
    row_map = cast(Mapping[str, Any], row_raw)
    for required in ("case_id", "patient_id"):
        if required not in row_map:
            raise InputError(f"Row at index {index} is missing required field '{required}'.")
    try:
        return CohortRow(
            case_id=row_map["case_id"],
            patient_id=row_map["patient_id"],
            site_id=row_map.get("site_id"),
            timepoint=row_map.get("timepoint"),
            label=row_map.get("label"),
            secondary_labels=row_map.get("secondary_labels", MappingProxyType({})),
            metadata=row_map.get("metadata", MappingProxyType({})),
        )
    except InputError as exc:
        raise InputError(f"Invalid cohort row at index {index}: {exc}") from exc


def _validate_count_threshold(name: str, value: Any) -> int:
    """Validate a positive integer warning threshold."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(cast(Any, value)) < 1
    ):
        raise InputError(f"{name} must be an integer >= 1.")
    return int(cast(Any, value))


def _validate_rate_threshold(name: str, value: Any) -> float:
    """Validate a finite rate threshold in ``[0, 1]``."""
    if isinstance(value, (bool, np.bool_)) or not _is_number(value):
        raise InputError(f"{name} must be a finite number in [0, 1].")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
        raise InputError(f"{name} must be a finite number in [0, 1].")
    return numeric


def _validate_nonnegative_threshold(name: str, value: Any) -> float:
    """Validate a finite non-negative numeric threshold."""
    if isinstance(value, (bool, np.bool_)) or not _is_number(value):
        raise InputError(f"{name} must be a finite number >= 0.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise InputError(f"{name} must be a finite number >= 0.")
    return numeric


def _normalize_placeholder_ids(placeholder_ids: Iterable[str] | None) -> set[str]:
    """Normalize default and custom placeholder patient identifier tokens."""
    normalized = set(_DEFAULT_PLACEHOLDER_IDS)
    if placeholder_ids is None:
        return normalized
    raw_items: list[Any]
    if isinstance(placeholder_ids, str):
        raw_items = [placeholder_ids]
    else:
        try:
            raw_items = list(placeholder_ids)
        except TypeError as exc:
            raise InputError("placeholder_ids must be an iterable of strings.") from exc
    for item in raw_items:
        if not isinstance(item, str) or not item.strip():
            raise InputError("placeholder_ids entries must be non-empty strings.")
        normalized.add(item.strip().lower())
    return normalized


def _compute_site_covariate_stats(values: Sequence[float]) -> CovariateSiteStats:
    """Compute finite-value descriptive statistics for one site."""
    if not values:
        return CovariateSiteStats(
            n_finite=0,
            median=None,
            iqr=None,
            mean=None,
            std=None,
        )
    array = np.asarray(values, dtype=np.float64)
    q25 = float(np.percentile(array, 25.0))
    q75 = float(np.percentile(array, 75.0))
    return CovariateSiteStats(
        n_finite=int(array.size),
        median=float(np.median(array)),
        iqr=q75 - q25,
        mean=float(np.mean(array)),
        std=float(np.std(array, ddof=0)),
    )


def _compute_kappa(confusion: Mapping[str, Mapping[str, int]], n_compared: int) -> float | None:
    """Compute Cohen's kappa from a confusion matrix using pure NumPy arithmetic."""
    if n_compared <= 0:
        return None
    labels = sorted({label for row in confusion.values() for label in row} | set(confusion))
    index = {label: position for position, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for primary, row in confusion.items():
        for secondary, count in row.items():
            matrix[index[primary], index[secondary]] = count
    observed_rate = float(np.trace(matrix)) / n_compared
    row_totals = np.asarray(matrix.sum(axis=1), dtype=np.float64)
    col_totals = np.asarray(matrix.sum(axis=0), dtype=np.float64)
    expected_rate = float(np.dot(row_totals, col_totals)) / float(n_compared**2)
    denominator = 1.0 - expected_rate
    if abs(denominator) <= 1e-12:
        return None
    return float((observed_rate - expected_rate) / denominator)


def _metadata_field_entries(metadata_columns: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Assign collision-free missingness report field names to metadata keys."""
    used = {"label"}
    entries: list[tuple[str, str]] = []
    for key in metadata_columns:
        report_key = key
        while report_key in used:
            report_key = f"metadata.{report_key}"
        used.add(report_key)
        entries.append((report_key, key))
    return tuple(entries)


def _site_prevalence_and_shift(
    rows: Sequence[CohortRow],
    site_rows: Mapping[str, list[CohortRow]],
    sites: Sequence[str],
) -> tuple[
    Mapping[str, Mapping[str, int]],
    Mapping[str, Mapping[str, float]],
    float,
]:
    """Compute per-site label class counts, prevalence, and maximum spread."""
    identities = sorted(
        {_label_identity(row.label) for row in rows if not _is_missing(row.label)},
        key=_identity_sort_key,
    )
    tokens = _label_display_tokens(identities)
    counts_by_site: dict[str, Counter[_LabelIdentity]] = {}
    nonmissing_by_site: dict[str, int] = {}
    for site in sites:
        counts: Counter[_LabelIdentity] = Counter()
        nonmissing = 0
        for row in site_rows[site]:
            if _is_missing(row.label):
                continue
            counts[_label_identity(row.label)] += 1
            nonmissing += 1
        counts_by_site[site] = counts
        nonmissing_by_site[site] = nonmissing
    class_counts: dict[str, dict[str, int]] = {}
    prevalence: dict[str, dict[str, float]] = {}
    for site in sites:
        counts = counts_by_site[site]
        nonmissing = nonmissing_by_site[site]
        class_counts[site] = {tokens[identity]: counts.get(identity, 0) for identity in identities}
        prevalence[site] = {
            tokens[identity]: (counts.get(identity, 0) / nonmissing if nonmissing > 0 else 0.0)
            for identity in identities
        }
    max_spread = 0.0
    for identity in identities:
        token = tokens[identity]
        rates = [prevalence[site][token] for site in sites if nonmissing_by_site[site] > 0]
        if len(rates) >= 2:
            max_spread = max(max_spread, max(rates) - min(rates))
    return class_counts, prevalence, max_spread


def _covariate_shift_for_field(
    field_name: str,
    site_rows: Mapping[str, list[CohortRow]],
    sites: Sequence[str],
) -> CovariateShiftSummary:
    """Compute per-site statistics and pairwise SMDs for one numeric field."""
    stats_by_site: dict[str, CovariateSiteStats] = {}
    for site in sites:
        values: list[float] = []
        for row in site_rows[site]:
            value = row.metadata.get(field_name)
            if _is_missing(value):
                continue
            numeric = float(cast(Any, value))
            if math.isfinite(numeric):
                values.append(numeric)
        stats_by_site[site] = _compute_site_covariate_stats(values)
    eligible = [site for site in sites if stats_by_site[site].n_finite > 0]
    pairwise_smd: dict[str, float | None] = {}
    max_abs_smd: float | None = None
    max_pair: tuple[str, str] | None = None
    for left_index in range(len(eligible)):
        for right_index in range(left_index + 1, len(eligible)):
            left = eligible[left_index]
            right = eligible[right_index]
            left_stats = stats_by_site[left]
            right_stats = stats_by_site[right]
            mean_left = cast(float, left_stats.mean)
            mean_right = cast(float, right_stats.mean)
            std_left = cast(float, left_stats.std)
            std_right = cast(float, right_stats.std)
            difference = mean_left - mean_right
            pooled_std = math.sqrt((std_left**2 + std_right**2) / 2.0)
            if pooled_std > 0.0:
                smd: float = difference / pooled_std
            elif difference == 0.0:
                smd = 0.0
            else:
                smd = math.copysign(math.inf, difference)
            pairwise_smd[f"{left}|{right}"] = smd
            abs_smd = abs(smd)
            if max_abs_smd is None or abs_smd > max_abs_smd:
                max_abs_smd = abs_smd
                max_pair = (left, right)
    return CovariateShiftSummary(
        field_name=field_name,
        site_stats=stats_by_site,
        pairwise_smd=pairwise_smd,
        max_abs_smd=max_abs_smd,
        max_smd_site_pair=max_pair,
    )


def audit_cohort_integrity(
    rows: Sequence[CohortRow | Mapping[str, Any]],
    *,
    placeholder_ids: Iterable[str] | None = None,
    max_cases_per_patient_warning: int = 5,
    max_patient_share_warning: float = 0.5,
    max_missingness_gap: float = 0.15,
    max_label_discordance: float = 0.1,
    max_prevalence_spread: float = 0.15,
    max_smd_warning: float = 0.2,
) -> CohortAuditResult:
    """Audit a cohort table for pre-modeling integrity failures.

    Parameters
    ----------
    rows : Sequence[CohortRow | Mapping[str, Any]]
        Cohort rows as :class:`CohortRow` objects or mappings with non-empty
        string ``case_id`` and ``patient_id`` keys and optional ``site_id``,
        ``timepoint``, ``label``, ``secondary_labels``, and ``metadata`` keys.
    placeholder_ids : Iterable[str] | None, optional
        Extra placeholder patient identifiers (case-insensitive) added to the
        default placeholder set.
    max_cases_per_patient_warning : int, optional
        Warning threshold for the maximum number of rows per patient.
    max_patient_share_warning : float, optional
        Warning threshold for the maximum single-patient share of cohort rows.
    max_missingness_gap : float, optional
        Maximum allowed cross-site missingness range before warning.
    max_label_discordance : float, optional
        Maximum allowed primary/secondary label discordance rate before warning.
    max_prevalence_spread : float, optional
        Maximum allowed cross-site label prevalence spread before warning.
    max_smd_warning : float, optional
        Absolute standardized mean difference threshold for covariate warnings.

    Returns
    -------
    CohortAuditResult
        Immutable audit report with structured findings and JSON-safe export.
        Metadata keys are reported verbatim in missingness tables unless they
        collide with the reserved ``"label"`` key or another generated report
        field name, in which case they are prefixed with ``"metadata."``
        repeatedly until unique.

    Raises
    ------
    InputError
        If rows, required identifiers, containers, or thresholds are invalid.
    """
    if isinstance(rows, (str, bytes, Mapping)):
        raise InputError("rows must be a sequence of CohortRow instances or row mappings.")
    try:
        materialized = tuple(rows)
    except TypeError as exc:
        raise InputError("rows must be a sequence of CohortRow instances or row mappings.") from exc
    cohort_rows = tuple(_coerce_row(row, index) for index, row in enumerate(materialized))

    max_count_threshold = _validate_count_threshold(
        "max_cases_per_patient_warning", max_cases_per_patient_warning
    )
    share_threshold = _validate_rate_threshold(
        "max_patient_share_warning", max_patient_share_warning
    )
    missingness_threshold = _validate_rate_threshold("max_missingness_gap", max_missingness_gap)
    discordance_threshold = _validate_rate_threshold("max_label_discordance", max_label_discordance)
    prevalence_threshold = _validate_rate_threshold("max_prevalence_spread", max_prevalence_spread)
    smd_threshold = _validate_nonnegative_threshold("max_smd_warning", max_smd_warning)
    placeholder_tokens = _normalize_placeholder_ids(placeholder_ids)

    findings: list[Finding] = []
    n_rows = len(cohort_rows)
    case_counts = Counter(row.case_id for row in cohort_rows)
    patient_counts = Counter(row.patient_id for row in cohort_rows)
    duplicate_case_counts = {
        case_id: count for case_id, count in sorted(case_counts.items()) if count > 1
    }
    duplicate_case_ids = tuple(duplicate_case_counts)
    if duplicate_case_ids:
        extra_rows = sum(count - 1 for count in duplicate_case_counts.values())
        findings.append(
            Finding(
                code="duplicate_case_ids",
                message=(
                    f"Detected {len(duplicate_case_ids)} duplicated case_id value(s) "
                    f"across {extra_rows} extra row(s)."
                ),
                severity="error",
            )
        )

    patient_rows: dict[str, list[CohortRow]] = {}
    for row in cohort_rows:
        patient_rows.setdefault(row.patient_id, []).append(row)
    repeat_clusters: list[PatientCluster] = []
    cross_site_patient_ids: list[str] = []
    for patient_id in sorted(patient_rows):
        patient_group = patient_rows[patient_id]
        if len(patient_group) <= 1:
            continue
        site_ids = tuple(sorted({_site_key(row.site_id) for row in patient_group}))
        known_sites = {site for site in site_ids if site != _UNSPECIFIED_SITE}
        cross_site = len(known_sites) > 1
        if cross_site:
            cross_site_patient_ids.append(patient_id)
        timepoint_counts: Counter[str] = Counter()
        missing_timepoints = 0
        for row in patient_group:
            token = _timepoint_token(row.timepoint)
            if token is None:
                missing_timepoints += 1
            else:
                timepoint_counts[token] += 1
        repeat_clusters.append(
            PatientCluster(
                patient_id=patient_id,
                case_ids=tuple(sorted(row.case_id for row in patient_group)),
                site_ids=site_ids,
                case_count=len(patient_group),
                timepoint_counts=dict(sorted(timepoint_counts.items())),
                distinct_timepoint_count=len(timepoint_counts),
                missing_timepoint_count=missing_timepoints,
                cross_site=cross_site,
            )
        )
    if cross_site_patient_ids:
        findings.append(
            Finding(
                code="cross_site_patient_collision",
                message=(
                    f"Detected {len(cross_site_patient_ids)} patient_id value(s) recorded "
                    "under more than one distinct site_id."
                ),
                severity="error",
            )
        )

    placeholder_counts: Counter[str] = Counter()
    for row in cohort_rows:
        normalized = row.patient_id.strip().lower()
        if normalized in placeholder_tokens:
            placeholder_counts[normalized] += 1
    placeholder_total = sum(placeholder_counts.values())
    if placeholder_counts:
        findings.append(
            Finding(
                code="placeholder_patient_ids",
                message=(
                    f"Detected {placeholder_total} cohort row(s) using placeholder "
                    "patient_id values."
                ),
                severity="warning",
            )
        )

    max_cases = max(patient_counts.values(), default=0)
    max_share = (max_cases / n_rows) if n_rows else 0.0
    collapse_flagged = max_cases > max_count_threshold or (
        max_cases > 1 and max_share > share_threshold
    )
    if collapse_flagged:
        findings.append(
            Finding(
                code="patient_id_collapse",
                message=(
                    f"One patient_id accounts for {max_cases} case(s) "
                    f"(share {max_share:.3f}), exceeding configured collapse thresholds."
                ),
                severity="warning",
            )
        )

    sites = tuple(sorted({_site_key(row.site_id) for row in cohort_rows}))
    site_rows: dict[str, list[CohortRow]] = {site: [] for site in sites}
    for row in cohort_rows:
        site_rows[_site_key(row.site_id)].append(row)
    metadata_columns = tuple(sorted({key for row in cohort_rows for key in row.metadata}))
    metadata_entries = _metadata_field_entries(metadata_columns)
    field_specs: tuple[tuple[str, str | None], ...] = (("label", None), *metadata_entries)
    overall_missingness: dict[str, float] = {}
    site_missingness: dict[str, dict[str, float]] = {site: {} for site in sites}
    if n_rows:
        for field_name, metadata_key in field_specs:
            if metadata_key is None:
                missing_total = sum(1 for row in cohort_rows if _is_missing(row.label))
            else:
                missing_total = sum(
                    1 for row in cohort_rows if _is_missing(row.metadata.get(metadata_key))
                )
            overall_missingness[field_name] = missing_total / n_rows
            for site in sites:
                site_total = len(site_rows[site])
                if metadata_key is None:
                    site_missing = sum(1 for row in site_rows[site] if _is_missing(row.label))
                else:
                    site_missing = sum(
                        1 for row in site_rows[site] if _is_missing(row.metadata.get(metadata_key))
                    )
                site_missingness[site][field_name] = site_missing / site_total
    else:
        overall_missingness["label"] = 0.0
    missingness_gap_by_field: dict[str, float] = {}
    for field_name, _metadata_key in field_specs:
        rates = [site_missingness[site][field_name] for site in sites]
        missingness_gap_by_field[field_name] = max(rates) - min(rates) if len(rates) >= 2 else 0.0
    max_missingness_gap_value = max(missingness_gap_by_field.values(), default=0.0)
    for field_name in sorted(missingness_gap_by_field):
        gap = missingness_gap_by_field[field_name]
        if gap > missingness_threshold:
            findings.append(
                Finding(
                    code="site_missingness_disparity",
                    message=(
                        f"Site-stratified missingness gap for field '{field_name}' is "
                        f"{gap:.3f} (threshold {missingness_threshold:.3f})."
                    ),
                    severity="warning",
                )
            )

    secondary_sources = tuple(sorted({key for row in cohort_rows for key in row.secondary_labels}))
    label_discordance: dict[str, LabelDiscordanceSummary] = {}
    for source in secondary_sources:
        identity_confusion: dict[_LabelIdentity, Counter[_LabelIdentity]] = {}
        compared_identities: set[_LabelIdentity] = set()
        n_compared = 0
        discordant_count = 0
        per_site_compared: Counter[str] = Counter()
        per_site_discordant: Counter[str] = Counter()
        for row in cohort_rows:
            primary = row.label
            secondary = row.secondary_labels.get(source)
            if _is_missing(primary) or _is_missing(secondary):
                continue
            primary_identity = _label_identity(primary)
            secondary_identity = _label_identity(secondary)
            n_compared += 1
            site = _site_key(row.site_id)
            per_site_compared[site] += 1
            identity_confusion.setdefault(primary_identity, Counter())[secondary_identity] += 1
            compared_identities.add(primary_identity)
            compared_identities.add(secondary_identity)
            if primary_identity != secondary_identity:
                discordant_count += 1
                per_site_discordant[site] += 1
        agreement_rate = (n_compared - discordant_count) / n_compared if n_compared > 0 else None
        discordance_rate = discordant_count / n_compared if n_compared > 0 else None
        tokens = _label_display_tokens(compared_identities)
        confusion_view = {
            tokens[primary]: {
                tokens[secondary]: count
                for secondary, count in sorted(
                    row_counts.items(), key=lambda item: _identity_sort_key(item[0])
                )
            }
            for primary, row_counts in sorted(
                identity_confusion.items(), key=lambda item: _identity_sort_key(item[0])
            )
        }
        per_site_rates = {
            site: per_site_discordant.get(site, 0) / compared
            for site, compared in sorted(per_site_compared.items())
        }
        kappa = _compute_kappa(confusion_view, n_compared)
        label_discordance[source] = LabelDiscordanceSummary(
            secondary_label=source,
            n_compared=n_compared,
            discordant_count=discordant_count,
            agreement_rate=agreement_rate,
            discordance_rate=discordance_rate,
            cohen_kappa=kappa,
            confusion=confusion_view,
            per_site_discordance={
                site: per_site_discordant.get(site, 0) for site in sorted(per_site_compared)
            },
            per_site_compared=dict(sorted(per_site_compared.items())),
            per_site_discordance_rate=per_site_rates,
        )
        if discordance_rate is not None and discordance_rate > discordance_threshold:
            findings.append(
                Finding(
                    code="label_discordance",
                    message=(
                        f"Secondary label source '{source}' disagrees with the primary "
                        f"label on {discordant_count}/{n_compared} compared row(s) "
                        f"(rate {discordance_rate:.3f} > threshold "
                        f"{discordance_threshold:.3f})."
                    ),
                    severity="warning",
                )
            )

    site_class_counts, site_prevalence, max_spread = _site_prevalence_and_shift(
        cohort_rows, site_rows, sites
    )
    prevalence_flagged = max_spread > prevalence_threshold
    if prevalence_flagged:
        findings.append(
            Finding(
                code="site_prevalence_shift",
                message=(
                    f"Maximum cross-site label prevalence spread is {max_spread:.3f}, "
                    f"exceeding threshold {prevalence_threshold:.3f}."
                ),
                severity="warning",
            )
        )

    numeric_columns: list[str] = []
    for column in metadata_columns:
        seen_nonmissing = False
        all_numeric = True
        for row in cohort_rows:
            value = row.metadata.get(column)
            if _is_missing(value):
                continue
            if not _is_number(value):
                all_numeric = False
                break
            seen_nonmissing = True
        if seen_nonmissing and all_numeric:
            numeric_columns.append(column)
    covariate_shift: dict[str, CovariateShiftSummary] = {}
    for column in numeric_columns:
        summary = _covariate_shift_for_field(column, site_rows, sites)
        covariate_shift[column] = summary
        if summary.max_abs_smd is not None and summary.max_abs_smd >= smd_threshold:
            smd_text = "inf" if math.isinf(summary.max_abs_smd) else f"{summary.max_abs_smd:.3f}"
            findings.append(
                Finding(
                    code="site_covariate_shift",
                    message=(
                        f"Numeric metadata field '{column}' shows cross-site covariate "
                        f"shift (max |SMD| = {smd_text}; threshold {smd_threshold:.3f})."
                    ),
                    severity="warning",
                )
            )

    return CohortAuditResult(
        n_rows=n_rows,
        n_unique_cases=len(case_counts),
        n_unique_patients=len(patient_counts),
        sites=sites,
        duplicate_case_ids=duplicate_case_ids,
        duplicate_case_counts=duplicate_case_counts,
        repeat_patient_clusters=tuple(repeat_clusters),
        cross_site_patient_ids=tuple(cross_site_patient_ids),
        placeholder_patient_id_counts=dict(sorted(placeholder_counts.items())),
        placeholder_row_count=placeholder_total,
        patient_id_collapse_flagged=collapse_flagged,
        max_cases_per_patient=max_cases,
        max_patient_case_share=max_share,
        metadata_columns=metadata_columns,
        overall_missingness=overall_missingness,
        site_missingness=site_missingness,
        missingness_gap_by_field=missingness_gap_by_field,
        max_missingness_gap=max_missingness_gap_value,
        label_discordance=label_discordance,
        site_class_counts=site_class_counts,
        site_label_prevalence=site_prevalence,
        max_prevalence_spread=max_spread,
        prevalence_shift_flagged=prevalence_flagged,
        numeric_covariate_shift=covariate_shift,
        findings=tuple(findings),
    )
