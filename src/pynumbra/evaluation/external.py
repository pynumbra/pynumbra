# SPDX-License-Identifier: Apache-2.0
"""Cross-task external validation comparing reference vs. external cohorts."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.evaluation.cohort import (
    CaseMetricRecord,
    CohortResult,
    aggregate_cohort_metrics,
)

__all__ = [
    "ExternalValidationReport",
    "SiteMetricComparison",
    "evaluate_external_validation",
]


@dataclass(frozen=True)
class SiteMetricComparison:
    """Patient-clustered comparison of an external site vs. reference cohort on one metric."""

    site_name: str
    metric_name: str
    reference_mean: float
    external_mean: float
    delta_mean: float
    delta_ci_low: float | None
    delta_ci_high: float | None
    lower_is_better: bool
    degradation_detected: bool
    reference_n_patients: int
    external_n_patients: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize cross-site metric comparison to a strict JSON dictionary."""
        return {
            "site_name": self.site_name,
            "metric_name": self.metric_name,
            "reference_mean": self.reference_mean,
            "external_mean": self.external_mean,
            "delta_mean": self.delta_mean,
            "delta_ci_low": self.delta_ci_low,
            "delta_ci_high": self.delta_ci_high,
            "lower_is_better": self.lower_is_better,
            "degradation_detected": self.degradation_detected,
            "reference_n_patients": self.reference_n_patients,
            "external_n_patients": self.external_n_patients,
        }


@dataclass(frozen=True)
class ExternalValidationReport:
    """Multi-site external validation report across reference and candidate cohorts."""

    reference_site_name: str
    reference_cohort: CohortResult
    external_cohorts: Mapping[str, CohortResult]
    comparisons: Mapping[str, Mapping[str, SiteMetricComparison]]
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize external validation report and site comparisons to JSON."""
        return {
            "reference_site_name": self.reference_site_name,
            "reference_cohort": self.reference_cohort.to_dict(),
            "external_cohorts": {k: v.to_dict() for k, v in sorted(self.external_cohorts.items())},
            "comparisons": {
                site: {m: cmp.to_dict() for m, cmp in sorted(mmap.items())}
                for site, mmap in sorted(self.comparisons.items())
            },
            "findings": [f.to_dict() for f in self.findings],
        }


def _patient_cluster_totals(
    records: Sequence[CaseMetricRecord],
    metric_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    by_pat: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        val = rec.metrics.get(metric_name)
        if val is not None and math.isfinite(val):
            by_pat[rec.patient_id].append(float(val))
    sums = np.array([float(sum(vs)) for vs in by_pat.values()], dtype=np.float64)
    cnts = np.array([len(vs) for vs in by_pat.values()], dtype=np.float64)
    return sums, cnts


def evaluate_external_validation(
    reference_records: Sequence[CaseMetricRecord],
    external_sites: Mapping[str, Sequence[CaseMetricRecord]],
    *,
    reference_site_name: str = "internal",
    lower_is_better: Mapping[str, bool] | None = None,
    ci_level: float = 0.95,
    n_bootstrap: int = 500,
    seed: int = 0,
) -> ExternalValidationReport:
    """Compare one or more external cohorts against a reference cohort by metric.

    Uses independent patient-clustered bootstrap resampling on both cohorts to
    estimate a two-sample confidence interval for ``external_mean - reference_mean``.

    Parameters
    ----------
    reference_records : Sequence[CaseMetricRecord]
        Evaluated metric records from the internal/reference validation cohort.
    external_sites : Mapping[str, Sequence[CaseMetricRecord]]
        External cohort records keyed by pseudonymous site/cohort name.
    reference_site_name : str, optional
        Label identifying the reference cohort (default ``"internal"``).
    lower_is_better : Mapping[str, bool] | None, optional
        Metric direction map (``True`` for error metrics like ``hd95_mm`` or ``mae``;
        default ``False``, i.e. higher is better).
    ci_level : float, optional
        Confidence interval level in ``(0, 1)`` (default ``0.95``).
    n_bootstrap : int, optional
        Number of patient-clustered bootstrap replicates (default ``500``).
    seed : int, optional
        Deterministic PRNG seed.

    Returns
    -------
    ExternalValidationReport
        Aggregated site cohorts, paired bootstrap delta CIs, and degradation warnings.
    """
    ref_list = list(reference_records)
    if not ref_list:
        raise InputError("reference_records must contain at least one CaseMetricRecord.")
    if not external_sites:
        raise InputError("external_sites must contain at least one site entry.")
    if type(reference_site_name) is not str or not reference_site_name.strip():
        raise ContractViolationError("reference_site_name must be a non-empty string.")
    if not (0.0 < ci_level < 1.0):
        raise ContractViolationError(f"ci_level must lie in (0, 1), got {ci_level}.")
    if isinstance(n_bootstrap, bool) or n_bootstrap < 10:
        raise ContractViolationError(f"n_bootstrap must be >= 10, got {n_bootstrap}.")

    dir_map = dict(lower_is_better) if lower_is_better is not None else {}
    ref_cohort = aggregate_cohort_metrics(
        ref_list, ci_level=ci_level, n_bootstrap=n_bootstrap, seed=seed
    )

    ext_cohorts: dict[str, CohortResult] = {}
    comparisons: dict[str, Mapping[str, SiteMetricComparison]] = {}
    findings: list[Finding] = []
    alpha = 1.0 - ci_level
    low_pct = 100.0 * (alpha / 2.0)
    high_pct = 100.0 * (1.0 - alpha / 2.0)

    for site_idx, (site_name, site_recs) in enumerate(sorted(external_sites.items())):
        if type(site_name) is not str or not site_name.strip():
            raise ContractViolationError("External site names must be non-empty strings.")
        site_list = list(site_recs)
        if not site_list:
            raise InputError(f"External site {site_name!r} has zero CaseMetricRecord entries.")
        site_cohort = aggregate_cohort_metrics(
            site_list,
            ci_level=ci_level,
            n_bootstrap=n_bootstrap,
            seed=seed + 1000 * (site_idx + 1),
        )
        ext_cohorts[site_name] = site_cohort

        site_cmps: dict[str, SiteMetricComparison] = {}
        shared_metrics = sorted(set(ref_cohort.overall.keys()) & set(site_cohort.overall.keys()))
        rng = np.random.default_rng(seed + 5000 + site_idx)
        for metric_name in shared_metrics:
            ref_m = ref_cohort.overall[metric_name]
            ext_m = site_cohort.overall[metric_name]
            if ref_m.mean is None or ext_m.mean is None:
                continue

            delta_mean = float(ext_m.mean - ref_m.mean)
            is_lower = bool(dir_map.get(metric_name, False))

            ref_sums, ref_cnts = _patient_cluster_totals(ref_cohort.records, metric_name)
            ext_sums, ext_cnts = _patient_cluster_totals(site_cohort.records, metric_name)

            delta_ci_low: float | None = None
            delta_ci_high: float | None = None
            degraded = False
            if ref_sums.size >= 2 and ext_sums.size >= 2:
                boot_deltas = np.empty(n_bootstrap, dtype=np.float64)
                for b_idx in range(n_bootstrap):
                    rs = rng.integers(0, ref_sums.size, size=ref_sums.size)
                    es = rng.integers(0, ext_sums.size, size=ext_sums.size)
                    r_mean = float(np.sum(ref_sums[rs]) / np.sum(ref_cnts[rs]))
                    e_mean = float(np.sum(ext_sums[es]) / np.sum(ext_cnts[es]))
                    boot_deltas[b_idx] = e_mean - r_mean
                delta_ci_low = float(np.percentile(boot_deltas, low_pct))
                delta_ci_high = float(np.percentile(boot_deltas, high_pct))
                degraded = (delta_ci_low > 0.0) if is_lower else (delta_ci_high < 0.0)

            site_cmps[metric_name] = SiteMetricComparison(
                site_name=site_name,
                metric_name=metric_name,
                reference_mean=float(ref_m.mean),
                external_mean=float(ext_m.mean),
                delta_mean=delta_mean,
                delta_ci_low=delta_ci_low,
                delta_ci_high=delta_ci_high,
                lower_is_better=is_lower,
                degradation_detected=degraded,
                reference_n_patients=ref_m.n_patients,
                external_n_patients=ext_m.n_patients,
            )
            if degraded:
                findings.append(
                    Finding(
                        code="external_performance_degradation",
                        severity="warning",
                        message=(
                            f"External site {site_name!r} shows degradation on {metric_name!r}: "
                            f"delta={delta_mean:+.4f} "
                            f"(CI [{delta_ci_low:.4f}, {delta_ci_high:.4f}])."
                        ),
                    )
                )

        comparisons[site_name] = MappingProxyType(site_cmps)

    return ExternalValidationReport(
        reference_site_name=reference_site_name,
        reference_cohort=ref_cohort,
        external_cohorts=MappingProxyType(ext_cohorts),
        comparisons=MappingProxyType(comparisons),
        findings=tuple(findings),
    )
