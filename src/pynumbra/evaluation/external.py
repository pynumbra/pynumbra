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
    fit_calibration_intercept,
    fit_logistic_recalibration_2d,
    logit,
    tie_aware_auroc,
)
from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.evaluation.cohort import (
    CaseMetricRecord,
    CohortResult,
    aggregate_cohort_metrics,
)

__all__ = [
    "ExternalValidationReport",
    "SiteClassificationSummary",
    "SiteGeneralizationReport",
    "SiteMetricComparison",
    "evaluate_external_validation",
    "evaluate_site_classification",
]


def _clean_json_float(value: float | None) -> float | None:
    if value is None:
        return None
    return float(value) if math.isfinite(value) else None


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

    def to_dict(self) -> dict[str, Any]:
        """Serialize the per-site summary to a strict RFC-8259 JSON-safe dictionary."""
        return {
            "site_id": self.site_id,
            "n_samples": self.n_samples,
            "n_positive": self.n_positive,
            "prevalence": _clean_json_float(self.prevalence),
            "auroc": _clean_json_float(self.auroc),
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

    def to_dict(self) -> dict[str, Any]:
        """Serialize the multi-site generalization report to a strict JSON-safe dictionary."""
        return {
            "n_samples": self.n_samples,
            "n_sites": self.n_sites,
            "pooled_auroc": _clean_json_float(self.pooled_auroc),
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
    probabilities_calibrated: bool = True,
    min_site_samples: int = 10,
    simpson_gap_threshold: float = 0.05,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> SiteGeneralizationReport:
    """Evaluate pooled versus per-site discrimination and calibration across sites.

    Uses the repository's canonical pure-NumPy primitives from
    :mod:`pynumbra.core._metrics` (``tie_aware_auroc``, ``compute_binned_calibration``,
    ``fit_calibration_intercept``, and ``fit_logistic_recalibration_2d``).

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
        Pooled metrics, per-site breakdowns, Simpson gap, and diagnostic findings.
    """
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

    pooled_auc = tie_aware_auroc(y, scores)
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
    findings: list[Finding] = []

    for site in unique_sites:
        mask = sites == site
        ys = y[mask]
        ss = scores[mask]
        n_s = int(ys.size)
        n_pos = int(np.count_nonzero(ys == 1))
        prev = float(n_pos / n_s)

        can_rank = n_s >= min_n and np.unique(ys).size == 2
        auc_s = tie_aware_auroc(ys, ss) if can_rank else None
        if auc_s is not None:
            ws_aucs.append(auc_s)
            ws_ns.append(n_s)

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
    )
