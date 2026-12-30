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

from pynumbra.core._metrics import (
    clip_probabilities,
    compute_binned_calibration,
    draw_bootstrap_indices,
    fit_calibration_intercept,
    fit_logistic_recalibration_2d,
    logit,
    prepare_bootstrap_clusters,
    tie_aware_auroc,
    validate_nonempty_str_1d,
)
from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.evaluation.cohort import (
    CaseMetricRecord,
    CohortResult,
    aggregate_cohort_metrics,
)
from pynumbra.evaluation.survival import (
    compute_harrell_c_index,
    compute_ipcw_auroc_at_horizon,
    compute_ipcw_brier_at_horizon,
    compute_kaplan_meier_censoring_jumps,
    compute_kaplan_meier_survival_at_horizon,
    compute_survival_oe_ratio,
    validate_survival_horizon_time,
    validate_survival_probabilities,
    validate_survival_scores,
    validate_survival_time_events,
)

__all__ = [
    "ExternalValidationReport",
    "SiteClassificationSummary",
    "SiteGeneralizationReport",
    "SiteMetricComparison",
    "SiteSurvivalResult",
    "SiteSurvivalSummary",
    "evaluate_external_validation",
    "evaluate_site_classification",
    "evaluate_site_survival",
]


def _clean_json_float(value: float | None) -> float | None:
    if value is None:
        return None
    return float(value) if math.isfinite(value) else None


def _validate_allow_patient_overlap(allow_patient_overlap: Any) -> bool:
    if type(allow_patient_overlap) is not bool:
        raise ContractViolationError(
            f"allow_patient_overlap must be a boolean, got {allow_patient_overlap!r}."
        )
    return allow_patient_overlap


def _check_cross_site_patient_overlap(
    site_patient_sets: Sequence[tuple[str, set[str]]],
    *,
    allow_patient_overlap: bool,
) -> list[Finding]:
    """Detect pairwise patient_id overlap across sites without leaking raw IDs."""
    patient_site_counts: dict[str, int] = defaultdict(int)
    for _site_name, pid_set in site_patient_sets:
        for pid in pid_set:
            patient_site_counts[pid] += 1
    n_overlapping_patients = sum(1 for cnt in patient_site_counts.values() if cnt > 1)
    if n_overlapping_patients == 0:
        return []

    n_overlapping_pairs = 0
    for i in range(len(site_patient_sets)):
        pids_i = site_patient_sets[i][1]
        for j in range(i + 1, len(site_patient_sets)):
            if pids_i & site_patient_sets[j][1]:
                n_overlapping_pairs += 1

    message = (
        f"Cross-site patient_id overlap detected: {n_overlapping_patients} patient(s) "
        f"shared across {n_overlapping_pairs} site pair(s)."
    )
    if not allow_patient_overlap:
        raise ContractViolationError(
            f"{message} Pass allow_patient_overlap=True to evaluate with overlap recorded."
        )
    return [
        Finding(
            code="cross_site_patient_overlap",
            severity="error",
            message=message,
        )
    ]


def _bootstrap_auroc_ci(
    y: np.ndarray,
    scores: np.ndarray,
    cluster_indices: list[np.ndarray],
    n_clusters: int,
    clustered: bool,
    *,
    n_bootstrap: int,
    ci_level: float,
    seed: int,
) -> tuple[float | None, float | None]:
    """Compute deterministic (optionally patient-clustered) percentile AUROC CIs."""
    if y.size < 2 or n_clusters < 2 or np.unique(y).size < 2:
        return None, None
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_bootstrap):
        idx = draw_bootstrap_indices(rng, cluster_indices, n_clusters, clustered)
        yb = y[idx]
        if np.unique(yb).size < 2:
            continue
        values.append(tie_aware_auroc(yb, scores[idx]))
    if not values:
        return None, None
    alpha = 1.0 - ci_level
    low = float(np.percentile(values, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(values, 100.0 * (1.0 - alpha / 2.0)))
    return _clean_json_float(low), _clean_json_float(high)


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
    allow_patient_overlap: bool = False,
) -> ExternalValidationReport:
    """Compare one or more external cohorts against a reference cohort by metric.

    Uses independent patient-clustered bootstrap resampling on both cohorts to
    estimate a two-sample confidence interval for ``external_mean - reference_mean``.
    By default, raises :class:`~pynumbra.errors.ContractViolationError` if any
    ``patient_id`` appears in more than one site (reference vs. external or
    external vs. external).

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
    allow_patient_overlap : bool, optional
        When ``False`` (default), cross-site ``patient_id`` overlap raises
        :class:`~pynumbra.errors.ContractViolationError`. When ``True``, permits
        execution and emits a ``cross_site_patient_overlap`` error finding with
        aggregate overlap counts only (no raw patient IDs).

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
    allow_overlap = _validate_allow_patient_overlap(allow_patient_overlap)

    ordered_external: list[tuple[str, list[CaseMetricRecord]]] = []
    for site_name, site_recs in sorted(external_sites.items()):
        if type(site_name) is not str or not site_name.strip():
            raise ContractViolationError("External site names must be non-empty strings.")
        site_list = list(site_recs)
        if not site_list:
            raise InputError(f"External site {site_name!r} has zero CaseMetricRecord entries.")
        ordered_external.append((site_name, site_list))

    site_patient_sets: list[tuple[str, set[str]]] = [
        (reference_site_name, {rec.patient_id for rec in ref_list})
    ]
    for site_name, site_list in ordered_external:
        site_patient_sets.append((site_name, {rec.patient_id for rec in site_list}))
    findings: list[Finding] = _check_cross_site_patient_overlap(
        site_patient_sets,
        allow_patient_overlap=allow_overlap,
    )

    dir_map = dict(lower_is_better) if lower_is_better is not None else {}
    ref_cohort = aggregate_cohort_metrics(
        ref_list, ci_level=ci_level, n_bootstrap=n_bootstrap, seed=seed
    )

    ext_cohorts: dict[str, CohortResult] = {}
    comparisons: dict[str, Mapping[str, SiteMetricComparison]] = {}
    alpha = 1.0 - ci_level
    low_pct = 100.0 * (alpha / 2.0)
    high_pct = 100.0 * (1.0 - alpha / 2.0)

    for site_idx, (site_name, site_list) in enumerate(ordered_external):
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


@dataclass(frozen=True, slots=True)
class SiteClassificationSummary:
    """Discrimination and TRIPOD+AI calibration summary for a single site."""

    site_id: str
    n_samples: int
    n_positive: int
    prevalence: float
    auroc: float | None
    brier_score: float | None
    ece: float | None
    oe_ratio: float | None
    calibration_intercept: float | None
    calibration_slope: float | None
    auroc_ci_low: float | None = None
    auroc_ci_high: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the per-site summary to a strict RFC-8259 JSON-safe dictionary."""
        return {
            "site_id": self.site_id,
            "n_samples": self.n_samples,
            "n_positive": self.n_positive,
            "prevalence": _clean_json_float(self.prevalence),
            "auroc": _clean_json_float(self.auroc),
            "auroc_ci_low": _clean_json_float(self.auroc_ci_low),
            "auroc_ci_high": _clean_json_float(self.auroc_ci_high),
            "brier_score": _clean_json_float(self.brier_score),
            "ece": _clean_json_float(self.ece),
            "oe_ratio": _clean_json_float(self.oe_ratio),
            "calibration_intercept": _clean_json_float(self.calibration_intercept),
            "calibration_slope": _clean_json_float(self.calibration_slope),
        }


@dataclass(frozen=True, slots=True)
class SiteGeneralizationReport:
    """Pooled versus per-site discrimination, calibration drift, and Simpson-shift audit."""

    n_samples: int
    n_sites: int
    pooled_auroc: float
    weighted_within_site_auroc: float | None
    simpson_gap: float | None
    pooled_brier_score: float | None
    pooled_ece: float | None
    pooled_oe_ratio: float | None
    pooled_calibration_intercept: float | None
    pooled_calibration_slope: float | None
    site_summaries: tuple[SiteClassificationSummary, ...]
    findings: tuple[Finding, ...]
    pooled_auroc_ci_low: float | None = None
    pooled_auroc_ci_high: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the multi-site generalization report to a strict JSON-safe dictionary."""
        return {
            "n_samples": self.n_samples,
            "n_sites": self.n_sites,
            "pooled_auroc": _clean_json_float(self.pooled_auroc),
            "pooled_auroc_ci_low": _clean_json_float(self.pooled_auroc_ci_low),
            "pooled_auroc_ci_high": _clean_json_float(self.pooled_auroc_ci_high),
            "weighted_within_site_auroc": _clean_json_float(self.weighted_within_site_auroc),
            "simpson_gap": _clean_json_float(self.simpson_gap),
            "pooled_brier_score": _clean_json_float(self.pooled_brier_score),
            "pooled_ece": _clean_json_float(self.pooled_ece),
            "pooled_oe_ratio": _clean_json_float(self.pooled_oe_ratio),
            "pooled_calibration_intercept": _clean_json_float(self.pooled_calibration_intercept),
            "pooled_calibration_slope": _clean_json_float(self.pooled_calibration_slope),
            "site_summaries": [summary.to_dict() for summary in self.site_summaries],
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _site_calibration_stats(
    y_int: np.ndarray,
    probs: np.ndarray,
    *,
    n_bins: int,
    eps: float,
) -> tuple[float, float, float | None, float | None, float | None]:
    clipped = clip_probabilities(probs, eps=eps)
    y_flt = y_int.astype(np.float64)
    brier = float(np.mean((probs - y_flt) ** 2))
    ece, _mce, _cnts, _confs, _accs = compute_binned_calibration(probs, y_flt, n_bins=n_bins)
    obs_rate = float(np.mean(y_flt))
    exp_rate = float(np.mean(probs))
    oe_raw = float(obs_rate / max(exp_rate, 1e-12))
    eta = logit(clipped)
    citl_raw = fit_calibration_intercept(y_int, eta)
    _a2, slope_raw, _conv = fit_logistic_recalibration_2d(y_int, eta)
    return (
        brier,
        ece,
        _clean_json_float(oe_raw),
        _clean_json_float(citl_raw),
        _clean_json_float(slope_raw),
    )


def evaluate_site_classification(
    y_true: Sequence[int] | Sequence[bool] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    site_ids: Sequence[str] | np.ndarray,
    *,
    patient_ids: Sequence[str] | np.ndarray | None = None,
    allow_patient_overlap: bool = False,
    n_bootstrap: int | None = None,
    ci_level: float = 0.95,
    seed: int = 0,
    probabilities_calibrated: bool = True,
    min_site_samples: int = 10,
    simpson_gap_threshold: float = 0.05,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> SiteGeneralizationReport:
    """Evaluate pooled versus per-site discrimination and calibration across sites.

    Uses the repository's canonical pure-NumPy primitives from
    :mod:`pynumbra.core._metrics` (``tie_aware_auroc``, ``compute_binned_calibration``,
    ``fit_calibration_intercept``, and ``fit_logistic_recalibration_2d``). When
    ``patient_ids`` is provided, checks for cross-site ``patient_id`` overlap and
    clusters bootstrap AUROC CIs at the patient level using
    ``_prepare_bootstrap_clusters`` / ``_draw_bootstrap_indices``.

    Parameters
    ----------
    y_true : array_like
        1D binary reference labels in ``{0, 1}`` with both classes present.
    y_score : array_like
        1D finite scalar scores (bounded in ``[0, 1]`` when
        ``probabilities_calibrated=True``) aligned with ``y_true``.
    site_ids : Sequence[str] | numpy.ndarray
        1D non-empty site identifiers aligned with ``y_true`` containing at least
        two distinct sites.
    patient_ids : Sequence[str] | numpy.ndarray | None, optional
        Optional 1D non-empty pseudonymous patient identifiers aligned with
        ``y_true``. When provided, enforces zero cross-site overlap (unless
        ``allow_patient_overlap=True``) and clusters bootstrap AUROC CIs by
        patient.
    allow_patient_overlap : bool, optional
        When ``False`` (default), cross-site ``patient_id`` overlap raises
        :class:`~pynumbra.errors.ContractViolationError`. When ``True``, permits
        execution and emits a ``cross_site_patient_overlap`` error finding with
        aggregate counts only (no raw patient IDs).
    n_bootstrap : int | None, optional
        Number of bootstrap replicates for pooled and per-site AUROC CIs
        (``>= 10`` when specified). When ``None``, skips bootstrap if
        ``patient_ids`` is ``None`` (backward-compatible), or defaults to ``200``
        patient-clustered replicates when ``patient_ids`` is provided.
    ci_level : float, optional
        Two-sided bootstrap confidence level strictly in ``(0, 1)``.
        Defaults to ``0.95``.
    seed : int, optional
        Non-negative deterministic PRNG seed for bootstrap resampling.
        Defaults to ``0``.
    probabilities_calibrated : bool, optional
        When ``True``, computes pooled and per-site Brier score, ECE, O/E ratio,
        CITL intercept, and logistic calibration slope. Defaults to ``True``.
    min_site_samples : int, optional
        Minimum site sample count required for per-site AUROC and calibration
        summaries. Defaults to ``10``.
    simpson_gap_threshold : float, optional
        Minimum ``weighted_within_site_auroc - pooled_auroc`` gap triggering a
        ``pooled_site_simpson_shift`` warning. Defaults to ``0.05``.
    n_bins : int, optional
        Number of equal-width bins used for ECE. Defaults to ``10``.
    eps : float, optional
        Symmetrical probability clipping bound strictly in ``(0.0, 0.5)``.
        Defaults to ``1e-6``.

    Returns
    -------
    SiteGeneralizationReport
        Pooled metrics, per-site breakdowns, Simpson gap, optional bootstrap
        AUROC CIs, and diagnostic findings.
    """
    allow_overlap = _validate_allow_patient_overlap(allow_patient_overlap)
    n_boot_eff: int | None = None
    if n_bootstrap is not None:
        if (
            isinstance(n_bootstrap, bool | np.bool_)
            or type(n_bootstrap) is not int
            or n_bootstrap < 10
        ):
            raise ContractViolationError(
                f"n_bootstrap must be an integer >= 10, got {n_bootstrap!r}."
            )
        n_boot_eff = n_bootstrap
    if isinstance(seed, bool | np.bool_) or type(seed) is not int or seed < 0:
        raise ContractViolationError(f"seed must be a non-negative integer, got {seed!r}.")
    raw_ci: Any = ci_level
    if isinstance(raw_ci, bool | np.bool_) or not isinstance(
        raw_ci, int | float | np.integer | np.floating
    ):
        raise ContractViolationError(
            f"ci_level must be a finite real scalar in (0, 1), got {ci_level!r}."
        )
    ci_val = float(raw_ci.item() if isinstance(raw_ci, np.generic) else raw_ci)
    if not math.isfinite(ci_val) or not (0.0 < ci_val < 1.0):
        raise ContractViolationError(f"ci_level must lie strictly in (0, 1), got {ci_level!r}.")

    raw_min: Any = min_site_samples
    if isinstance(raw_min, bool | np.bool_) or not isinstance(raw_min, int | np.integer):
        raise InputError(f"min_site_samples must be an integer >= 2, got {min_site_samples!r}.")
    min_n = int(raw_min.item() if isinstance(raw_min, np.generic) else raw_min)
    if min_n < 2:
        raise InputError(f"min_site_samples must be an integer >= 2, got {min_site_samples!r}.")

    raw_gap: Any = simpson_gap_threshold
    if isinstance(raw_gap, bool | np.bool_) or not isinstance(
        raw_gap, int | float | np.integer | np.floating
    ):
        raise InputError(
            f"simpson_gap_threshold must be a finite scalar >= 0, got {simpson_gap_threshold!r}."
        )
    gap_thr = float(raw_gap.item() if isinstance(raw_gap, np.generic) else raw_gap)
    if not math.isfinite(gap_thr) or gap_thr < 0.0:
        raise InputError(
            f"simpson_gap_threshold must be a finite scalar >= 0, got {simpson_gap_threshold!r}."
        )

    raw_bins: Any = n_bins
    if isinstance(raw_bins, bool | np.bool_) or not isinstance(raw_bins, int | np.integer):
        raise InputError(f"n_bins must be a positive integer, got {n_bins!r}.")
    bins_int = int(raw_bins.item() if isinstance(raw_bins, np.generic) else raw_bins)
    if bins_int < 1:
        raise InputError(f"n_bins must be a positive integer, got {n_bins!r}.")

    y_raw = np.asarray(y_true)
    s_raw = np.asarray(y_score)
    site_raw = np.asarray(site_ids, dtype=object)
    if y_raw.ndim != 1 or s_raw.ndim != 1 or site_raw.ndim != 1:
        raise InputError("y_true, y_score, and site_ids must all be 1D arrays.")
    if y_raw.size == 0 or not (y_raw.size == s_raw.size == site_raw.size):
        raise InputError("y_true, y_score, and site_ids must be non-empty and equal length.")

    if np.issubdtype(y_raw.dtype, np.bool_):
        y = y_raw.astype(np.int64)
    else:
        try:
            y_flt = np.asarray(y_raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise InputError(f"y_true must be binary numeric or bool: {exc}") from exc
        if not np.all(np.isfinite(y_flt)) or not np.all((y_flt == 0.0) | (y_flt == 1.0)):
            raise InputError("y_true must be binary with values strictly in {0, 1}.")
        y = y_flt.astype(np.int64)
    if np.unique(y).size < 2:
        raise InputError("y_true must contain both classes (0 and 1).")

    if np.issubdtype(s_raw.dtype, np.bool_):
        raise InputError("y_score must contain numeric values, not booleans.")
    try:
        scores = np.asarray(s_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"y_score must be numeric: {exc}") from exc
    if not np.all(np.isfinite(scores)):
        raise InputError("y_score must contain only finite values.")
    if probabilities_calibrated:
        # Validate [0, 1] bounds and eps strictly via shared helper.
        _ = clip_probabilities(scores, eps=eps)

    site_strings: list[str] = []
    for entry in site_raw.tolist():
        if type(entry) is not str or not entry.strip():
            raise InputError("All entries in site_ids must be non-empty strings.")
        site_strings.append(entry.strip())
    sites = np.asarray(site_strings, dtype=np.str_)

    unique_sites = sorted(set(site_strings))
    if len(unique_sites) < 2:
        raise InputError("evaluate_site_classification requires >= 2 distinct sites.")

    findings: list[Finding] = []
    pids_clean: np.ndarray | None = None
    if patient_ids is not None:
        pids_clean = validate_nonempty_str_1d(patient_ids, int(y.size), "patient_ids")
        site_patient_sets: list[tuple[str, set[str]]] = [
            (site, set(pids_clean[sites == site].tolist())) for site in unique_sites
        ]
        findings.extend(
            _check_cross_site_patient_overlap(
                site_patient_sets,
                allow_patient_overlap=allow_overlap,
            )
        )
        if n_boot_eff is None:
            n_boot_eff = 200

    pooled_auc = tie_aware_auroc(y, scores)
    pooled_auc_ci_low: float | None = None
    pooled_auc_ci_high: float | None = None
    if n_boot_eff is not None:
        p_clusters, p_n_clusters, p_clustered = prepare_bootstrap_clusters(int(y.size), pids_clean)
        pooled_auc_ci_low, pooled_auc_ci_high = _bootstrap_auroc_ci(
            y,
            scores,
            p_clusters,
            p_n_clusters,
            p_clustered,
            n_bootstrap=n_boot_eff,
            ci_level=ci_val,
            seed=seed,
        )

    pooled_brier: float | None = None
    pooled_ece: float | None = None
    pooled_oe: float | None = None
    pooled_citl: float | None = None
    pooled_slope: float | None = None
    if probabilities_calibrated:
        pooled_brier, pooled_ece, pooled_oe, pooled_citl, pooled_slope = _site_calibration_stats(
            y, scores, n_bins=bins_int, eps=eps
        )

    summaries: list[SiteClassificationSummary] = []
    ws_aucs: list[float] = []
    ws_ns: list[int] = []

    for site_index, site in enumerate(unique_sites):
        mask = sites == site
        ys = y[mask]
        ss = scores[mask]
        n_s = int(ys.size)
        n_pos = int(np.count_nonzero(ys == 1))
        prev = float(n_pos / n_s)

        can_rank = n_s >= min_n and np.unique(ys).size == 2
        auc_s = tie_aware_auroc(ys, ss) if can_rank else None
        auc_s_ci_low: float | None = None
        auc_s_ci_high: float | None = None
        if auc_s is not None:
            ws_aucs.append(auc_s)
            ws_ns.append(n_s)
            if n_boot_eff is not None:
                s_pids = pids_clean[mask] if pids_clean is not None else None
                s_clusters, s_n_clusters, s_clustered = prepare_bootstrap_clusters(n_s, s_pids)
                auc_s_ci_low, auc_s_ci_high = _bootstrap_auroc_ci(
                    ys,
                    ss,
                    s_clusters,
                    s_n_clusters,
                    s_clustered,
                    n_bootstrap=n_boot_eff,
                    ci_level=ci_val,
                    seed=seed + 1000 * (site_index + 1),
                )

        brier_s: float | None = None
        ece_s: float | None = None
        oe_s: float | None = None
        citl_s: float | None = None
        slope_s: float | None = None
        if probabilities_calibrated and n_s >= min_n:
            brier_s, ece_s, oe_s, citl_s, slope_s = _site_calibration_stats(
                ys, ss, n_bins=bins_int, eps=eps
            )
            if oe_s is not None and (oe_s < 0.80 or oe_s > 1.25):
                findings.append(
                    Finding(
                        code="site_calibration_drift",
                        severity="warning",
                        message=f"Site '{site}' O/E ratio ({oe_s:.2f}) falls outside [0.80, 1.25].",
                    )
                )

        summaries.append(
            SiteClassificationSummary(
                site_id=site,
                n_samples=n_s,
                n_positive=n_pos,
                prevalence=prev,
                auroc=auc_s,
                brier_score=brier_s,
                ece=ece_s,
                oe_ratio=oe_s,
                calibration_intercept=citl_s,
                calibration_slope=slope_s,
                auroc_ci_low=auc_s_ci_low,
                auroc_ci_high=auc_s_ci_high,
            )
        )

    w_within = float(np.average(ws_aucs, weights=ws_ns)) if ws_aucs else None
    gap = (w_within - pooled_auc) if w_within is not None else None
    if gap is not None and gap >= gap_thr:
        findings.append(
            Finding(
                code="pooled_site_simpson_shift",
                severity="warning",
                message=(
                    f"Pooled AUROC ({pooled_auc:.3f}) trails weighted within-site AUROC "
                    f"({w_within:.3f}, gap={gap:.3f}), indicating cross-site "
                    "offset/prevalence shift."
                ),
            )
        )

    return SiteGeneralizationReport(
        n_samples=int(y.size),
        n_sites=len(unique_sites),
        pooled_auroc=pooled_auc,
        weighted_within_site_auroc=w_within,
        simpson_gap=gap,
        pooled_brier_score=pooled_brier,
        pooled_ece=pooled_ece,
        pooled_oe_ratio=pooled_oe,
        pooled_calibration_intercept=pooled_citl,
        pooled_calibration_slope=pooled_slope,
        site_summaries=tuple(summaries),
        findings=tuple(findings),
        pooled_auroc_ci_low=pooled_auc_ci_low,
        pooled_auroc_ci_high=pooled_auc_ci_high,
    )


@dataclass(frozen=True, slots=True)
class SiteSurvivalSummary:
    """Discrimination, horizon IPCW metrics, and event summary for one site."""

    site_id: str
    n_samples: int
    n_events: int
    event_rate: float
    c_index: float | None
    c_index_ci_low: float | None
    c_index_ci_high: float | None
    ipcw_auroc: float | None = None
    ipcw_brier_score: float | None = None
    oe_ratio: float | None = None
    observed_event_probability: float | None = None
    mean_predicted_event_probability: float | None = None

    @property
    def ipcw_auroc_at_horizon(self) -> float | None:
        """Alias exposing the horizon IPCW time-dependent AUROC."""
        return self.ipcw_auroc

    @property
    def ipcw_brier_at_horizon(self) -> float | None:
        """Alias exposing the horizon IPCW Brier score."""
        return self.ipcw_brier_score

    @property
    def oe_ratio_at_horizon(self) -> float | None:
        """Alias exposing the horizon observed/expected event ratio."""
        return self.oe_ratio

    @property
    def c_index_ci(self) -> tuple[float, float] | None:
        """Return the bootstrap C-index confidence interval, or ``None``."""
        if self.c_index_ci_low is None or self.c_index_ci_high is None:
            return None
        return (self.c_index_ci_low, self.c_index_ci_high)

    def to_dict(self) -> dict[str, Any]:
        """Serialize one site survival summary to strict RFC-8259 JSON."""
        return {
            "site_id": self.site_id,
            "n_samples": self.n_samples,
            "n_events": self.n_events,
            "event_rate": _clean_json_float(self.event_rate),
            "c_index": _clean_json_float(self.c_index),
            "c_index_ci_low": _clean_json_float(self.c_index_ci_low),
            "c_index_ci_high": _clean_json_float(self.c_index_ci_high),
            "ipcw_auroc": _clean_json_float(self.ipcw_auroc),
            "ipcw_brier_score": _clean_json_float(self.ipcw_brier_score),
            "oe_ratio": _clean_json_float(self.oe_ratio),
            "observed_event_probability": _clean_json_float(self.observed_event_probability),
            "mean_predicted_event_probability": _clean_json_float(
                self.mean_predicted_event_probability
            ),
        }


@dataclass(frozen=True, slots=True)
class SiteSurvivalResult:
    """Pooled versus per-site survival discrimination, horizon metrics, and findings."""

    n_samples: int
    n_events: int
    event_rate: float
    n_sites: int
    horizon_time: float | None
    pooled_c_index: float | None
    pooled_c_index_ci_low: float | None
    pooled_c_index_ci_high: float | None
    weighted_within_site_c_index: float | None
    pooled_vs_within_site_gap: float | None
    worst_site_c_index: float | None
    event_rate_spread: float
    pooled_ipcw_auroc: float | None
    pooled_ipcw_brier_score: float | None
    pooled_oe_ratio: float | None
    pooled_observed_event_probability: float | None
    pooled_mean_predicted_event_probability: float | None
    site_summaries: tuple[SiteSurvivalSummary, ...]
    findings: tuple[Finding, ...] = ()

    def __post_init__(self) -> None:
        """Freeze site summaries into an immutable tuple."""
        object.__setattr__(self, "site_summaries", tuple(self.site_summaries))

    @property
    def simpson_gap(self) -> float | None:
        """Alias for the pooled-versus-within-site C-index gap."""
        return self.pooled_vs_within_site_gap

    @property
    def pooled_c_index_ci(self) -> tuple[float, float] | None:
        """Return the pooled bootstrap C-index confidence interval, or ``None``."""
        if self.pooled_c_index_ci_low is None or self.pooled_c_index_ci_high is None:
            return None
        return (self.pooled_c_index_ci_low, self.pooled_c_index_ci_high)

    @property
    def pooled_ipcw_auroc_at_horizon(self) -> float | None:
        """Alias exposing the pooled horizon IPCW time-dependent AUROC."""
        return self.pooled_ipcw_auroc

    @property
    def pooled_ipcw_brier_at_horizon(self) -> float | None:
        """Alias exposing the pooled horizon IPCW Brier score."""
        return self.pooled_ipcw_brier_score

    @property
    def pooled_oe_ratio_at_horizon(self) -> float | None:
        """Alias exposing the pooled horizon observed/expected event ratio."""
        return self.pooled_oe_ratio

    def to_dict(self) -> dict[str, Any]:
        """Serialize the multi-site survival report to strict RFC-8259 JSON."""
        return {
            "n_samples": self.n_samples,
            "n_events": self.n_events,
            "event_rate": _clean_json_float(self.event_rate),
            "n_sites": self.n_sites,
            "horizon_time": _clean_json_float(self.horizon_time),
            "pooled_c_index": _clean_json_float(self.pooled_c_index),
            "pooled_c_index_ci_low": _clean_json_float(self.pooled_c_index_ci_low),
            "pooled_c_index_ci_high": _clean_json_float(self.pooled_c_index_ci_high),
            "weighted_within_site_c_index": _clean_json_float(self.weighted_within_site_c_index),
            "pooled_vs_within_site_gap": _clean_json_float(self.pooled_vs_within_site_gap),
            "worst_site_c_index": _clean_json_float(self.worst_site_c_index),
            "event_rate_spread": _clean_json_float(self.event_rate_spread),
            "pooled_ipcw_auroc": _clean_json_float(self.pooled_ipcw_auroc),
            "pooled_ipcw_brier_score": _clean_json_float(self.pooled_ipcw_brier_score),
            "pooled_oe_ratio": _clean_json_float(self.pooled_oe_ratio),
            "pooled_observed_event_probability": _clean_json_float(
                self.pooled_observed_event_probability
            ),
            "pooled_mean_predicted_event_probability": _clean_json_float(
                self.pooled_mean_predicted_event_probability
            ),
            "site_summaries": [summary.to_dict() for summary in self.site_summaries],
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _bootstrap_c_index_ci(
    times: np.ndarray,
    events: np.ndarray,
    risks: np.ndarray,
    cluster_ids: Sequence[str],
    *,
    n_bootstrap: int,
    ci_level: float,
    seed: int,
) -> tuple[float | None, float | None]:
    """Compute deterministic patient-clustered percentile bootstrap C-index CIs."""
    if times.size < 2 or not cluster_ids:
        return None, None
    groups: dict[str, list[int]] = defaultdict(list)
    for index, cluster_id in enumerate(cluster_ids):
        groups[cluster_id].append(index)
    ordered_keys = sorted(groups)
    group_indices = [np.asarray(groups[key], dtype=np.int64) for key in ordered_keys]
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_bootstrap):
        draws = rng.integers(0, len(group_indices), size=len(group_indices))
        pieces = [group_indices[int(draw)] for draw in draws.tolist()]
        sample_indices = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)
        _comparable, estimate = compute_harrell_c_index(
            np.asarray(times[sample_indices], dtype=np.float64),
            np.asarray(events[sample_indices], dtype=np.bool_),
            np.asarray(risks[sample_indices], dtype=np.float64),
        )
        if estimate is not None and math.isfinite(estimate):
            values.append(estimate)
    if not values:
        return None, None
    alpha = 1.0 - ci_level
    low = float(np.percentile(values, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(values, 100.0 * (1.0 - alpha / 2.0)))
    return _clean_json_float(low), _clean_json_float(high)


def _horizon_survival_metrics(
    times: np.ndarray,
    events: np.ndarray,
    risks: np.ndarray,
    predicted: np.ndarray | None,
    horizon_time: float,
) -> tuple[float | None, float | None, float | None, float, float | None]:
    """Compute horizon IPCW AUROC, Brier, O/E, and observed/expected event risks."""
    cens_times, g_vals = compute_kaplan_meier_censoring_jumps(times, events)
    observed_probability = float(
        1.0 - compute_kaplan_meier_survival_at_horizon(times, events, horizon_time)
    )
    known = ((times <= horizon_time) & events) | (times > horizon_time)
    if not bool(np.any(known)):
        mean_predicted = None if predicted is None else float(np.mean(1.0 - predicted))
        return None, None, None, observed_probability, mean_predicted
    auroc = compute_ipcw_auroc_at_horizon(times, events, risks, horizon_time, cens_times, g_vals)
    if predicted is None:
        return auroc, None, None, observed_probability, None
    brier = compute_ipcw_brier_at_horizon(
        times, events, predicted, horizon_time, cens_times, g_vals
    )
    mean_predicted_event = float(np.mean(1.0 - predicted))
    oe_ratio = compute_survival_oe_ratio(observed_probability, mean_predicted_event)
    return auroc, brier, oe_ratio, observed_probability, mean_predicted_event


def evaluate_site_survival(
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | Sequence[bool] | np.ndarray,
    risk_scores: Sequence[float] | np.ndarray,
    site_ids: Sequence[str] | np.ndarray,
    *,
    patient_ids: Sequence[str] | np.ndarray | None = None,
    allow_patient_overlap: bool = False,
    predicted_survival: Sequence[float] | np.ndarray | None = None,
    horizon_time: float | None = None,
    n_bootstrap: int = 200,
    ci_level: float = 0.95,
    seed: int = 0,
    simpson_gap_threshold: float = 0.05,
    event_rate_spread_threshold: float = 0.15,
    min_site_events: int = 5,
) -> SiteSurvivalResult:
    """Evaluate pooled versus per-site right-censored survival performance.

    Mirrors :func:`evaluate_site_classification` for time-to-event outcomes:
    reports pooled and per-site Harrell C-index with deterministic
    patient-clustered percentile bootstrap CIs, crude event rates, and optional
    horizon IPCW time-dependent AUROC, Graf IPCW Brier score, and O/E event-risk
    ratio. When ``patient_ids`` is omitted, each row is treated as its own
    independent cluster for bootstrap resampling; when supplied, all rows from
    the same patient are resampled together and cross-site overlap raises
    :class:`~pynumbra.errors.ContractViolationError` unless
    ``allow_patient_overlap=True``. When ``horizon_time`` is supplied,
    sites with zero known horizon outcomes report ``None`` for horizon AUROC,
    Brier, and O/E; any site whose maximum follow-up is below ``horizon_time``
    emits a ``site_insufficient_horizon_followup`` warning.

    Parameters
    ----------
    times : array_like
        1D finite non-negative follow-up times aligned across all inputs.
    events : array_like
        1D binary event indicators (``1`` event, ``0`` right-censored).
    risk_scores : array_like
        1D finite continuous risk scores where higher means higher hazard.
    site_ids : sequence of str
        1D non-empty site identifiers containing at least two distinct sites.
    patient_ids : sequence of str | None, optional
        Optional 1D non-empty pseudonymous patient identifiers used to cluster
        bootstrap resamples; non-empty strings aligned with rows.
    allow_patient_overlap : bool, optional
        When ``False`` (default), cross-site ``patient_id`` overlap raises
        :class:`~pynumbra.errors.ContractViolationError`. When ``True``, permits
        execution and emits a ``cross_site_patient_overlap`` error finding with
        aggregate counts only (no raw patient IDs).
    predicted_survival : array_like | None, optional
        1D predicted survival probabilities at ``horizon_time`` in ``[0, 1]``.
        Requires ``horizon_time``.
    horizon_time : float | None, optional
        Positive finite horizon for IPCW AUROC/Brier/O-E evaluation.
    n_bootstrap : int, optional
        Number of patient-clustered bootstrap replicates (``>= 10``, default ``200``).
    ci_level : float, optional
        Two-sided bootstrap confidence level strictly in ``(0, 1)`` (default ``0.95``).
    seed : int, optional
        Non-negative deterministic PRNG seed (default ``0``).
    simpson_gap_threshold : float, optional
        Minimum weighted-within minus pooled C-index gap triggering
        ``pooled_site_simpson_shift`` (default ``0.05``).
    event_rate_spread_threshold : float, optional
        Minimum cross-site event-rate spread triggering
        ``site_event_rate_heterogeneity`` (default ``0.15``).
    min_site_events : int, optional
        Sites with fewer observed events trigger ``sparse_event_site`` findings
        (default ``5``).

    Returns
    -------
    SiteSurvivalResult
        Pooled and per-site survival metrics, bootstrap CIs, and findings.
    """
    if isinstance(n_bootstrap, bool | np.bool_) or type(n_bootstrap) is not int or n_bootstrap < 10:
        raise ContractViolationError(f"n_bootstrap must be an integer >= 10, got {n_bootstrap!r}.")
    allow_overlap = _validate_allow_patient_overlap(allow_patient_overlap)
    if isinstance(seed, bool | np.bool_) or type(seed) is not int or seed < 0:
        raise ContractViolationError(f"seed must be a non-negative integer, got {seed!r}.")
    raw_ci: Any = ci_level
    if isinstance(raw_ci, bool | np.bool_) or not isinstance(
        raw_ci, int | float | np.integer | np.floating
    ):
        raise ContractViolationError(
            f"ci_level must be a finite real scalar in (0, 1), got {ci_level!r}."
        )
    ci_val = float(raw_ci.item() if isinstance(raw_ci, np.generic) else raw_ci)
    if not math.isfinite(ci_val) or not (0.0 < ci_val < 1.0):
        raise ContractViolationError(f"ci_level must lie strictly in (0, 1), got {ci_level!r}.")

    raw_gap: Any = simpson_gap_threshold
    if isinstance(raw_gap, bool | np.bool_) or not isinstance(
        raw_gap, int | float | np.integer | np.floating
    ):
        raise InputError(
            f"simpson_gap_threshold must be a finite scalar >= 0, got {simpson_gap_threshold!r}."
        )
    gap_threshold = float(raw_gap.item() if isinstance(raw_gap, np.generic) else raw_gap)
    if not math.isfinite(gap_threshold) or gap_threshold < 0.0:
        raise InputError(
            f"simpson_gap_threshold must be a finite scalar >= 0, got {simpson_gap_threshold!r}."
        )
    raw_spread: Any = event_rate_spread_threshold
    if isinstance(raw_spread, bool | np.bool_) or not isinstance(
        raw_spread, int | float | np.integer | np.floating
    ):
        raise InputError(
            "event_rate_spread_threshold must be a finite scalar >= 0, "
            f"got {event_rate_spread_threshold!r}."
        )
    spread_threshold = float(
        raw_spread.item() if isinstance(raw_spread, np.generic) else raw_spread
    )
    if not math.isfinite(spread_threshold) or spread_threshold < 0.0:
        raise InputError(
            "event_rate_spread_threshold must be a finite scalar >= 0, "
            f"got {event_rate_spread_threshold!r}."
        )
    raw_min_events: Any = min_site_events
    if isinstance(raw_min_events, bool | np.bool_) or not isinstance(
        raw_min_events, int | np.integer
    ):
        raise InputError(f"min_site_events must be an integer >= 0, got {min_site_events!r}.")
    min_events_int = int(
        raw_min_events.item() if isinstance(raw_min_events, np.generic) else raw_min_events
    )
    if min_events_int < 0:
        raise InputError(f"min_site_events must be an integer >= 0, got {min_site_events!r}.")

    times_arr, events_arr = validate_survival_time_events(times, events)
    n_samples = int(times_arr.size)
    risks = validate_survival_scores(risk_scores, name="risk_scores", expected_size=n_samples)
    site_raw = np.asarray(site_ids, dtype=object)
    if site_raw.ndim != 1 or site_raw.size != n_samples:
        raise InputError(
            f"site_ids must be a 1D sequence of length {n_samples}, got shape {site_raw.shape}."
        )
    site_strings: list[str] = []
    for entry in site_raw.tolist():
        if type(entry) is not str or not entry.strip():
            raise InputError("All entries in site_ids must be non-empty strings.")
        site_strings.append(entry.strip())
    unique_sites = sorted(set(site_strings))
    if len(unique_sites) < 2:
        raise InputError("evaluate_site_survival requires >= 2 distinct sites.")
    sites = np.asarray(site_strings, dtype=np.str_)

    cluster_ids: list[str]
    findings: list[Finding] = []
    if patient_ids is None:
        cluster_ids = [f"__row_{index}" for index in range(n_samples)]
    else:
        patient_raw = np.asarray(patient_ids, dtype=object)
        if patient_raw.ndim != 1 or patient_raw.size != n_samples:
            raise InputError(
                f"patient_ids must be a 1D sequence of length {n_samples}, "
                f"got shape {patient_raw.shape}."
            )
        cluster_ids = []
        for entry in patient_raw.tolist():
            if type(entry) is not str or not entry.strip():
                raise InputError("All entries in patient_ids must be non-empty strings.")
            cluster_ids.append(entry.strip())
        cluster_arr = np.asarray(cluster_ids, dtype=np.str_)
        site_patient_sets: list[tuple[str, set[str]]] = [
            (site, set(cluster_arr[sites == site].tolist())) for site in unique_sites
        ]
        findings.extend(
            _check_cross_site_patient_overlap(
                site_patient_sets,
                allow_patient_overlap=allow_overlap,
            )
        )

    tau: float | None = None
    predicted: np.ndarray | None = None
    if horizon_time is not None:
        tau = validate_survival_horizon_time(horizon_time)
    elif predicted_survival is not None:
        raise InputError("horizon_time is required when predicted_survival is provided.")
    if predicted_survival is not None and tau is not None:
        predicted = validate_survival_probabilities(predicted_survival, expected_size=n_samples)

    _pooled_comparable, pooled_c = compute_harrell_c_index(times_arr, events_arr, risks)
    if pooled_c is None:
        pooled_ci_low: float | None = None
        pooled_ci_high: float | None = None
    else:
        pooled_ci_low, pooled_ci_high = _bootstrap_c_index_ci(
            times_arr,
            events_arr,
            risks,
            cluster_ids,
            n_bootstrap=n_bootstrap,
            ci_level=ci_val,
            seed=seed,
        )
    pooled_auroc: float | None = None
    pooled_brier: float | None = None
    pooled_oe: float | None = None
    pooled_observed: float | None = None
    pooled_mean_predicted: float | None = None
    if tau is not None:
        (
            pooled_auroc,
            pooled_brier,
            pooled_oe,
            pooled_observed,
            pooled_mean_predicted,
        ) = _horizon_survival_metrics(times_arr, events_arr, risks, predicted, tau)

    summaries: list[SiteSurvivalSummary] = []
    for site_index, site in enumerate(unique_sites):
        mask = sites == site
        local_indices = np.nonzero(mask)[0].tolist()
        site_times = np.asarray(times_arr[mask], dtype=np.float64)
        site_events = np.asarray(events_arr[mask], dtype=np.bool_)
        site_risks = np.asarray(risks[mask], dtype=np.float64)
        site_n = int(site_times.size)
        site_n_events = int(np.count_nonzero(site_events))
        site_event_rate = float(site_n_events / site_n)
        site_max_followup = float(np.max(site_times))
        _site_comparable, site_c = compute_harrell_c_index(site_times, site_events, site_risks)
        if site_c is None:
            site_ci_low: float | None = None
            site_ci_high: float | None = None
        else:
            site_clusters = [cluster_ids[index] for index in local_indices]
            site_ci_low, site_ci_high = _bootstrap_c_index_ci(
                site_times,
                site_events,
                site_risks,
                site_clusters,
                n_bootstrap=n_bootstrap,
                ci_level=ci_val,
                seed=seed + 1000 * (site_index + 1),
            )
        site_auroc: float | None = None
        site_brier: float | None = None
        site_oe: float | None = None
        site_observed: float | None = None
        site_mean_predicted: float | None = None
        if tau is not None:
            site_pred = None
            if predicted is not None:
                site_pred = np.asarray(predicted[mask], dtype=np.float64)
            (
                site_auroc,
                site_brier,
                site_oe,
                site_observed,
                site_mean_predicted,
            ) = _horizon_survival_metrics(site_times, site_events, site_risks, site_pred, tau)
        summaries.append(
            SiteSurvivalSummary(
                site_id=site,
                n_samples=site_n,
                n_events=site_n_events,
                event_rate=site_event_rate,
                c_index=site_c,
                c_index_ci_low=site_ci_low,
                c_index_ci_high=site_ci_high,
                ipcw_auroc=site_auroc,
                ipcw_brier_score=site_brier,
                oe_ratio=site_oe,
                observed_event_probability=site_observed,
                mean_predicted_event_probability=site_mean_predicted,
            )
        )
        if site_n_events < min_events_int:
            findings.append(
                Finding(
                    code="sparse_event_site",
                    severity="warning",
                    message=(
                        f"Site {site!r} has {site_n_events} observed event(s), below "
                        f"the sparse-event threshold of {min_events_int}."
                    ),
                )
            )
        if tau is not None and site_max_followup < tau:
            findings.append(
                Finding(
                    code="site_insufficient_horizon_followup",
                    severity="warning",
                    message=(
                        f"Site {site!r} has maximum follow-up {site_max_followup:.3f}, "
                        f"below horizon_time {tau:.3f}; horizon survival estimates have "
                        "no at-risk support at horizon_time."
                    ),
                )
            )

    finite_sites = [(s.c_index, s.n_samples) for s in summaries if s.c_index is not None]
    if finite_sites:
        total_weight = sum(weight for _value, weight in finite_sites)
        weighted_within = float(
            sum(float(value) * weight for value, weight in finite_sites) / total_weight
        )
        worst_site = float(min(float(value) for value, _weight in finite_sites))
    else:
        weighted_within = None
        worst_site = None
    gap = (
        float(weighted_within - pooled_c)
        if weighted_within is not None and pooled_c is not None
        else None
    )
    event_rates = [summary.event_rate for summary in summaries]
    event_rate_spread = float(max(event_rates) - min(event_rates))
    if event_rate_spread >= spread_threshold:
        findings.append(
            Finding(
                code="site_event_rate_heterogeneity",
                severity="warning",
                message=(
                    f"Cross-site event-rate spread is {event_rate_spread:.3f}, "
                    f"reaching threshold {spread_threshold:.3f}."
                ),
            )
        )
    if gap is not None and gap >= gap_threshold:
        findings.append(
            Finding(
                code="pooled_site_simpson_shift",
                severity="warning",
                message=(
                    f"Pooled C-index ({pooled_c:.3f}) trails weighted within-site "
                    f"C-index ({weighted_within:.3f}, gap={gap:.3f}), indicating "
                    "cross-site survival shift."
                ),
            )
        )
    n_events = int(np.count_nonzero(events_arr))
    return SiteSurvivalResult(
        n_samples=n_samples,
        n_events=n_events,
        event_rate=float(n_events / n_samples),
        n_sites=len(unique_sites),
        horizon_time=tau,
        pooled_c_index=pooled_c,
        pooled_c_index_ci_low=pooled_ci_low,
        pooled_c_index_ci_high=pooled_ci_high,
        weighted_within_site_c_index=weighted_within,
        pooled_vs_within_site_gap=gap,
        worst_site_c_index=worst_site,
        event_rate_spread=event_rate_spread,
        pooled_ipcw_auroc=pooled_auroc,
        pooled_ipcw_brier_score=pooled_brier,
        pooled_oe_ratio=pooled_oe,
        pooled_observed_event_probability=pooled_observed,
        pooled_mean_predicted_event_probability=pooled_mean_predicted,
        site_summaries=tuple(summaries),
        findings=tuple(findings),
    )
