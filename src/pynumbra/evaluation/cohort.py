# SPDX-License-Identifier: Apache-2.0
"""Patient-clustered cohort evaluation, bootstrap CIs, denominators, and failure ranking."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from pynumbra.core.findings import Finding
from pynumbra.core.identity import CaseRef, validate_identifier
from pynumbra.core.splits import CaseRecord
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "CaseMetricRecord",
    "CohortResult",
    "MetricSummary",
    "aggregate_cohort_metrics",
]


def _json_opt_float(value: float | None) -> float | None:
    if value is None:
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _empty_nested_summaries() -> Mapping[str, Mapping[str, MetricSummary]]:
    return MappingProxyType({})


@dataclass(frozen=True)
class CaseMetricRecord:
    """Per-case evaluation metrics paired with pseudonymous patient grouping metadata.

    Parameters
    ----------
    case_ref : CaseRef
        Pseudonymous case reference.
    patient_id : str
        Pseudonymous patient grouping identifier used for clustered bootstrap CIs.
    metrics : Mapping[str, float | None]
        Named scalar evaluation metrics for the case. ``None`` or non-finite values
        are tracked explicitly in cohort missingness denominators.
    subgroup : str | None, optional
        Optional stratification/subgroup label (e.g., ``"site_a"``, ``"parotid_l"``).
    excluded_reason : str | None, optional
        If non-``None``, marks the case as excluded from metric aggregation while
        preserving exclusion accounting in :class:`CohortResult`.
    site_id : str | None, optional
        Optional pseudonymous source-site identifier matching
        ``^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$``. Kept strictly distinct from
        biological or clinical ``subgroup``.
    """

    case_ref: CaseRef
    patient_id: str
    metrics: Mapping[str, float | None]
    subgroup: str | None = None
    excluded_reason: str | None = None
    site_id: str | None = None

    def __post_init__(self) -> None:
        """Validate identifiers and freeze normalized metric dictionary."""
        validate_identifier("patient_id", self.patient_id)
        if self.site_id is not None:
            if type(self.site_id) is not str:
                raise ContractViolationError("CaseMetricRecord.site_id must be a string or None.")
            validate_identifier("site_id", self.site_id)
        if self.subgroup is not None and (
            type(self.subgroup) is not str or not self.subgroup.strip()
        ):
            raise ContractViolationError("CaseMetricRecord.subgroup must be non-empty when set.")
        if self.excluded_reason is not None and (
            type(self.excluded_reason) is not str or not self.excluded_reason.strip()
        ):
            raise ContractViolationError(
                "CaseMetricRecord.excluded_reason must be non-empty when set."
            )

        frozen_metrics: dict[str, float | None] = {}
        for key, val in self.metrics.items():
            if type(key) is not str or not key.strip():
                raise ContractViolationError("Metric names must be non-empty strings.")
            if val is None:
                frozen_metrics[key] = None
            elif isinstance(val, bool):
                raise ContractViolationError(f"Metric {key!r} must be numeric or None, not bool.")
            else:
                frozen_metrics[key] = float(val)
        object.__setattr__(self, "metrics", MappingProxyType(frozen_metrics))

    @classmethod
    def from_case_record(
        cls,
        record: CaseRecord,
        metrics: Mapping[str, float | None],
        *,
        subgroup: str | None = None,
        excluded_reason: str | None = None,
    ) -> CaseMetricRecord:
        """Build a :class:`CaseMetricRecord` from a :class:`~pynumbra.core.splits.CaseRecord`.

        Preserves ``case_id``, ``timepoint``, ``lesion_id``, ``patient_id``, and
        ``site_id`` distinctly from ``subgroup``.
        """
        if not isinstance(cast(Any, record), CaseRecord):
            raise ContractViolationError(
                "CaseMetricRecord.from_case_record requires a CaseRecord instance."
            )
        return cls(
            case_ref=CaseRef(
                case_id=record.case_id,
                timepoint=record.timepoint,
                lesion_id=record.lesion_id,
            ),
            patient_id=record.patient_id,
            metrics=metrics,
            subgroup=subgroup,
            excluded_reason=excluded_reason,
            site_id=record.site_id,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize record without emitting non-finite JSON values."""
        safe_metrics: dict[str, float | None] = {
            k: _json_opt_float(v) for k, v in sorted(self.metrics.items())
        }
        return {
            "case": self.case_ref.to_dict(),
            "patient_id": self.patient_id,
            "subgroup": self.subgroup,
            "site_id": self.site_id,
            "excluded_reason": self.excluded_reason,
            "metrics": safe_metrics,
        }


@dataclass(frozen=True)
class MetricSummary:
    """Summary distribution and patient-clustered bootstrap confidence interval."""

    metric_name: str
    n_cases: int
    n_patients: int
    n_finite: int
    n_missing_or_nonfinite: int
    mean: float | None
    std: float | None
    median: float | None
    iqr: float | None
    ci_low: float | None
    ci_high: float | None
    ci_level: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to a strict JSON-compatible dictionary."""
        return {
            "metric_name": self.metric_name,
            "n_cases": self.n_cases,
            "n_patients": self.n_patients,
            "n_finite": self.n_finite,
            "n_missing_or_nonfinite": self.n_missing_or_nonfinite,
            "mean": _json_opt_float(self.mean),
            "std": _json_opt_float(self.std),
            "median": _json_opt_float(self.median),
            "iqr": _json_opt_float(self.iqr),
            "ci_low": _json_opt_float(self.ci_low),
            "ci_high": _json_opt_float(self.ci_high),
            "ci_level": _json_opt_float(self.ci_level),
        }


def _summarize_metric(
    metric_name: str,
    records: Sequence[CaseMetricRecord],
    *,
    ci_level: float,
    n_bootstrap: int,
    seed: int,
    findings: list[Finding],
    scope_label: str,
) -> MetricSummary:
    patient_vals: dict[str, list[float]] = defaultdict(list)
    finite_vals: list[float] = []
    n_missing = 0

    for rec in records:
        raw = rec.metrics.get(metric_name)
        if raw is not None and math.isfinite(raw):
            fval = float(raw)
            finite_vals.append(fval)
            patient_vals[rec.patient_id].append(fval)
        else:
            n_missing += 1

    n_cases = len(records)
    n_finite = len(finite_vals)
    unique_patients = sorted(patient_vals)
    n_patients = len({r.patient_id for r in records})

    if n_finite == 0:
        findings.append(
            Finding(
                code="all_values_missing_or_nonfinite",
                severity="warning",
                message=f"Metric {metric_name!r} in {scope_label} has no finite observations.",
            )
        )
        return MetricSummary(
            metric_name=metric_name,
            n_cases=n_cases,
            n_patients=n_patients,
            n_finite=0,
            n_missing_or_nonfinite=n_missing,
            mean=None,
            std=None,
            median=None,
            iqr=None,
            ci_low=None,
            ci_high=None,
            ci_level=ci_level,
        )

    arr = np.asarray(finite_vals, dtype=np.float64)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    median_val = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75.0, 25.0])
    iqr_val = float(q75 - q25)

    ci_low: float | None = None
    ci_high: float | None = None
    if len(unique_patients) >= 2 and n_bootstrap > 0:
        cluster_sums = np.array(
            [sum(patient_vals[pid]) for pid in unique_patients], dtype=np.float64
        )
        cluster_cnts = np.array(
            [len(patient_vals[pid]) for pid in unique_patients], dtype=np.float64
        )
        rng = np.random.default_rng(seed)
        n_cl = len(unique_patients)
        boot_means = np.empty(n_bootstrap, dtype=np.float64)
        for b_idx in range(n_bootstrap):
            sampled = rng.integers(0, n_cl, size=n_cl)
            boot_means[b_idx] = float(np.sum(cluster_sums[sampled]) / np.sum(cluster_cnts[sampled]))
        alpha = 1.0 - ci_level
        low_pct, high_pct = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)
        ci_low = float(np.percentile(boot_means, low_pct))
        ci_high = float(np.percentile(boot_means, high_pct))
    else:
        findings.append(
            Finding(
                code="insufficient_patients_for_ci",
                severity="warning",
                message=(
                    f"Metric {metric_name!r} in {scope_label} has fewer than 2 patients with "
                    "finite values; confidence interval omitted."
                ),
            )
        )

    return MetricSummary(
        metric_name=metric_name,
        n_cases=n_cases,
        n_patients=n_patients,
        n_finite=n_finite,
        n_missing_or_nonfinite=n_missing,
        mean=mean_val,
        std=std_val,
        median=median_val,
        iqr=iqr_val,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=ci_level,
    )


@dataclass(frozen=True)
class CohortResult:
    """Cohort-level evaluation summary with denominators, subgroups, and failure ranking."""

    records: tuple[CaseMetricRecord, ...]
    excluded_records: tuple[CaseMetricRecord, ...]
    overall: Mapping[str, MetricSummary]
    by_subgroup: Mapping[str, Mapping[str, MetricSummary]]
    ci_level: float
    n_bootstrap: int
    seed: int
    findings: tuple[Finding, ...] = ()
    by_site: Mapping[str, Mapping[str, MetricSummary]] = field(
        default_factory=_empty_nested_summaries
    )

    def worst_cases(
        self,
        metric_name: str,
        *,
        k: int = 5,
        lower_is_better: bool = False,
    ) -> tuple[CaseMetricRecord, ...]:
        """Return up to ``k`` worst-performing included cases for ``metric_name``."""
        if k <= 0:
            raise ContractViolationError(f"k must be positive, got {k}.")
        if not any(metric_name in rec.metrics for rec in self.records):
            raise InputError(f"Unknown metric {metric_name!r} in CohortResult.")

        def _sort_key(rec: CaseMetricRecord) -> tuple[int, float, str]:
            val = rec.metrics.get(metric_name)
            if val is None or not math.isfinite(val):
                # Non-finite or missing metric values always rank as worst failures.
                return (0, 0.0, rec.case_ref.case_id)
            score = -float(val) if lower_is_better else float(val)
            return (1, score, rec.case_ref.case_id)

        ranked = sorted(self.records, key=_sort_key)
        return tuple(ranked[:k])

    def to_dict(self) -> dict[str, Any]:
        """Serialize cohort results cleanly without raw paths, patient IDs, or NaN/Inf."""
        payload: dict[str, Any] = {
            "n_included_cases": len(self.records),
            "n_excluded_cases": len(self.excluded_records),
            "n_included_patients": len({r.patient_id for r in self.records}),
            "ci_level": _json_opt_float(self.ci_level),
            "n_bootstrap": self.n_bootstrap,
            "seed": self.seed,
            "overall": {k: v.to_dict() for k, v in sorted(self.overall.items())},
            "by_subgroup": {
                sg: {mk: mv.to_dict() for mk, mv in sorted(m_map.items())}
                for sg, m_map in sorted(self.by_subgroup.items())
            },
            "excluded_reasons": {
                r.case_ref.case_id: r.excluded_reason for r in self.excluded_records
            },
            "findings": [f.to_dict() for f in self.findings],
        }
        if self.by_site:
            payload["by_site"] = {
                site: {mk: mv.to_dict() for mk, mv in sorted(m_map.items())}
                for site, m_map in sorted(self.by_site.items())
            }
        return payload


def aggregate_cohort_metrics(
    records: Sequence[CaseMetricRecord],
    *,
    ci_level: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> CohortResult:
    """Aggregate case-level metrics into patient-clustered cohort summaries.

    Parameters
    ----------
    records : Sequence[CaseMetricRecord]
        Case-level metric records with pseudonymous ``patient_id`` clustering keys.
    ci_level : float, optional
        Confidence level in ``(0, 1)`` for patient-clustered percentile bootstrap CIs.
        Defaults to ``0.95``.
    n_bootstrap : int, optional
        Number of bootstrap replicates across patient clusters. Defaults to ``1000``.
    seed : int, optional
        Deterministic NumPy RNG seed. Defaults to ``0``.
    """
    if not records:
        raise ContractViolationError("Cannot aggregate an empty sequence of CaseMetricRecord.")
    if not math.isfinite(ci_level) or not (0.0 < ci_level < 1.0):
        raise ContractViolationError(f"ci_level must lie in (0, 1), got {ci_level}.")
    if n_bootstrap < 0:
        raise ContractViolationError(f"n_bootstrap must be >= 0, got {n_bootstrap}.")

    included = tuple(
        sorted(
            (r for r in records if r.excluded_reason is None),
            key=lambda r: (r.patient_id, r.case_ref.case_id),
        )
    )
    excluded = tuple(
        sorted(
            (r for r in records if r.excluded_reason is not None),
            key=lambda r: (r.patient_id, r.case_ref.case_id),
        )
    )
    if not included:
        raise ContractViolationError(
            "All cohort records are marked excluded; nothing to aggregate."
        )

    findings: list[Finding] = []
    if excluded:
        findings.append(
            Finding(
                code="cohort_cases_excluded",
                severity="info",
                message=f"Excluded {len(excluded)} case(s) with explicit exclusion reasons.",
            )
        )

    metric_names = sorted({k for r in included for k in r.metrics})
    if not metric_names:
        raise ContractViolationError("Included cohort records contain no metrics.")

    overall = MappingProxyType(
        {
            name: _summarize_metric(
                name,
                included,
                ci_level=ci_level,
                n_bootstrap=n_bootstrap,
                seed=seed,
                findings=findings,
                scope_label="overall",
            )
            for name in metric_names
        }
    )

    subgroup_buckets: dict[str, list[CaseMetricRecord]] = defaultdict(list)
    for rec in included:
        if rec.subgroup is not None:
            subgroup_buckets[rec.subgroup].append(rec)

    by_subgroup = MappingProxyType(
        {
            sg: MappingProxyType(
                {
                    name: _summarize_metric(
                        name,
                        sg_recs,
                        ci_level=ci_level,
                        n_bootstrap=n_bootstrap,
                        seed=seed,
                        findings=findings,
                        scope_label=f"subgroup:{sg}",
                    )
                    for name in metric_names
                }
            )
            for sg, sg_recs in sorted(subgroup_buckets.items())
        }
    )

    site_buckets: dict[str, list[CaseMetricRecord]] = defaultdict(list)
    for rec in included:
        if rec.site_id is not None:
            site_buckets[rec.site_id].append(rec)

    by_site = MappingProxyType(
        {
            site: MappingProxyType(
                {
                    name: _summarize_metric(
                        name,
                        site_recs,
                        ci_level=ci_level,
                        n_bootstrap=n_bootstrap,
                        seed=seed,
                        findings=findings,
                        scope_label=f"site:{site}",
                    )
                    for name in metric_names
                }
            )
            for site, site_recs in sorted(site_buckets.items())
        }
    )

    return CohortResult(
        records=included,
        excluded_records=excluded,
        overall=overall,
        by_subgroup=by_subgroup,
        ci_level=ci_level,
        n_bootstrap=n_bootstrap,
        seed=seed,
        findings=tuple(findings),
        by_site=by_site,
    )
