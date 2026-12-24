# SPDX-License-Identifier: Apache-2.0
"""Label-conditioned feature signal vs. site-shortcut and LSO transportability audits."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core._metrics import find_exact_duplicate_columns, tie_aware_auroc
from pynumbra.core.findings import Finding
from pynumbra.core.splits import CaseRecord, nested_splits
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import InputError

__all__ = [
    "FeatureSignalRecord",
    "FitPredictFn",
    "GroupSignalRecord",
    "LateFusionComparisonResult",
    "PairedDeltaAurocResult",
    "ShortcutTier",
    "SignalAuditResult",
    "audit_feature_signals",
    "compare_clinical_late_fusion",
    "compute_benjamini_hochberg_fdr",
    "default_balanced_ridge_scorer",
    "find_exact_duplicate_features",
    "paired_bootstrap_delta_auroc",
]

ShortcutTier = Literal[
    "clean_biological",
    "low_shift_non_significant",
    "moderate_site_shift",
    "scanner_shortcut_risk",
]
FitPredictFn = Callable[
    [NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]],
    NDArray[np.float64],
]


def _json_float(value: float) -> float | None:
    """Convert non-finite floats to ``None`` for strict RFC-8259 JSON serialization."""
    return float(value) if math.isfinite(value) else None


def _validate_finite_real(name: str, value: Any) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise InputError(f"{name} must be a finite real scalar, got {value!r}.")
    fval = float(value.item() if isinstance(value, np.generic) else value)
    if not math.isfinite(fval):
        raise InputError(f"{name} must be a finite real scalar, got {value!r}.")
    return fval


def _validate_positive_int(name: str, value: Any, *, minimum: int = 1) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise InputError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    ival = int(value.item() if isinstance(value, np.generic) else value)
    if ival < minimum:
        raise InputError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return ival


@dataclass(frozen=True, slots=True)
class FeatureSignalRecord:
    """Per-feature within-site signal versus label-conditioned site-shortcut audit.

    ``conditional_site_separability_auroc`` evaluates site separability within
    each target class (``y == 0`` and ``y == 1`` separately, weighted by stratum
    size) so cross-site prevalence differences do not misflag clean signal
    features as acquisition shortcuts.

    Parameters
    ----------
    feature_name : str
        Column identifier from the audited :class:`~pynumbra.core.tabular.FeatureTable`.
    within_site_auroc : float
        Symmetrized sample-weighted mean within-site binary AUROC in ``[0.5, 1.0]``.
    direction_in_positive : Literal["higher", "lower"]
        Dominant direction of the feature in ``y == 1`` relative to ``y == 0``.
    sites_evaluated : int
        Number of sites meeting ``min_site_samples`` with both target classes present.
    all_sites_agree : bool
        Whether all evaluated sites share the same direction of effect.
    conditional_site_separability_auroc : float
        Weighted label-conditioned one-vs-rest site separability AUROC in ``[0.5, 1.0]``.
    raw_site_separability_auroc : float
        Unconditioned one-vs-rest site separability AUROC in ``[0.5, 1.0]``.
    shortcut_tier : ShortcutTier
        Risk and signal tier decoupling ``conditional_site_separability_auroc`` from
        within-site biological signal evidence. ``"clean_biological"`` requires low
        site shift **and** significant within-site signal (``fdr_q_value < 0.05`` with
        ``delta_auroc_ci_low > 0`` when bootstrap CIs are computed, or
        ``within_site_auroc >= 0.60`` when ``n_bootstrap == 0``); null features with
        low site shift are labeled ``"low_shift_non_significant"``.
    perturbation_stability : float | None, optional
        Optional caller-supplied feature stability score (unitless).
    duplicate_of : str | None, optional
        Canonical column name when this feature is an exact duplicate of an earlier column.
    """

    feature_name: str
    within_site_auroc: float
    direction_in_positive: Literal["higher", "lower"]
    sites_evaluated: int
    all_sites_agree: bool
    conditional_site_separability_auroc: float
    raw_site_separability_auroc: float
    shortcut_tier: ShortcutTier
    perturbation_stability: float | None = None
    duplicate_of: str | None = None
    delta_auroc: float | None = None
    delta_auroc_ci_low: float | None = None
    delta_auroc_ci_high: float | None = None
    p_value: float | None = None
    fdr_q_value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the feature signal record to a strict JSON-safe dictionary."""
        return {
            "feature_name": self.feature_name,
            "within_site_auroc": _json_float(self.within_site_auroc),
            "direction_in_positive": self.direction_in_positive,
            "sites_evaluated": self.sites_evaluated,
            "all_sites_agree": self.all_sites_agree,
            "conditional_site_separability_auroc": _json_float(
                self.conditional_site_separability_auroc
            ),
            "raw_site_separability_auroc": _json_float(self.raw_site_separability_auroc),
            "shortcut_tier": self.shortcut_tier,
            "perturbation_stability": (
                _json_float(self.perturbation_stability)
                if self.perturbation_stability is not None
                else None
            ),
            "duplicate_of": self.duplicate_of,
            "delta_auroc": (
                _json_float(self.delta_auroc) if self.delta_auroc is not None else None
            ),
            "delta_auroc_ci_low": (
                _json_float(self.delta_auroc_ci_low)
                if self.delta_auroc_ci_low is not None
                else None
            ),
            "delta_auroc_ci_high": (
                _json_float(self.delta_auroc_ci_high)
                if self.delta_auroc_ci_high is not None
                else None
            ),
            "p_value": _json_float(self.p_value) if self.p_value is not None else None,
            "fdr_q_value": (
                _json_float(self.fdr_q_value) if self.fdr_q_value is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class GroupSignalRecord:
    """Leave-site-out (LSO) transportability summary for a feature group.

    Parameters
    ----------
    group_name : str
        Caller-provided group identifier.
    n_features : int
        Number of distinct matching feature names requested in this group.
    n_unique_features : int
        Number of features retained after optional exact-duplicate collapse.
    pooled_lso_auroc : float
        Binary AUROC across pooled out-of-site predictions (unitless, ``[0, 1]``).
    weighted_within_site_auroc : float
        Sample-weighted mean within-site binary AUROC of out-of-site predictions
        (``NaN`` if no single site meets floor; serialized as ``None`` in JSON).
    simpson_gap : float
        Difference ``weighted_within_site_auroc - pooled_lso_auroc`` (``0.0`` when
        within-site mean is undefined).
    """

    group_name: str
    n_features: int
    n_unique_features: int
    pooled_lso_auroc: float
    weighted_within_site_auroc: float
    simpson_gap: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize the group signal record to a strict JSON-safe dictionary."""
        return {
            "group_name": self.group_name,
            "n_features": self.n_features,
            "n_unique_features": self.n_unique_features,
            "pooled_lso_auroc": _json_float(self.pooled_lso_auroc),
            "weighted_within_site_auroc": _json_float(self.weighted_within_site_auroc),
            "simpson_gap": _json_float(self.simpson_gap),
        }


@dataclass(frozen=True, slots=True)
class SignalAuditResult:
    """Structured biology-vs-shortcut feature and group audit report.

    Parameters
    ----------
    n_samples : int
        Total number of audited sample rows.
    n_sites : int
        Number of distinct site identifiers present in ``site_ids``.
    feature_reports : tuple[FeatureSignalRecord, ...]
        Per-feature audit records sorted deterministically by descending
        ``within_site_auroc`` and ascending ``feature_name``.
    group_reports : tuple[GroupSignalRecord, ...]
        Leave-site-out transportability summaries for evaluated feature groups.
    duplicate_groups : tuple[tuple[str, ...], ...]
        Groups of exact duplicate columns detected in the input table.
    findings : tuple[Finding, ...]
        Structured non-fatal diagnostic findings.
    """

    n_samples: int
    n_sites: int
    feature_reports: tuple[FeatureSignalRecord, ...]
    group_reports: tuple[GroupSignalRecord, ...]
    duplicate_groups: tuple[tuple[str, ...], ...]
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full audit report to a strict JSON-safe dictionary."""
        return {
            "n_samples": self.n_samples,
            "n_sites": self.n_sites,
            "feature_reports": [record.to_dict() for record in self.feature_reports],
            "group_reports": [record.to_dict() for record in self.group_reports],
            "duplicate_groups": [list(group) for group in self.duplicate_groups],
            "findings": [finding.to_dict() for finding in self.findings],
        }


def find_exact_duplicate_features(
    values: NDArray[Any] | Sequence[Sequence[float]],
    feature_names: Sequence[str],
    *,
    atol: float = 1e-10,
) -> tuple[dict[str, str], tuple[tuple[str, ...], ...]]:
    """Detect exact duplicate columns while treating aligned ``NaN`` entries as equal.

    Parameters
    ----------
    values : array_like
        2D numeric matrix of shape ``(n_samples, n_features)``.
    feature_names : Sequence[str]
        Unique non-empty column names aligned with axis 1 of ``values``.
    atol : float, optional
        Non-negative absolute tolerance (with ``rtol=0.0``) for finite value equality.
        Defaults to ``1e-10``.

    Returns
    -------
    tuple[dict[str, str], tuple[tuple[str, ...], ...]]
        Pair ``(duplicate_of, duplicate_groups)`` mapping duplicate column names to
        their first-seen canonical name and grouping identical columns of length ``>= 2``.
    """
    names = tuple(feature_names)
    for name in names:
        if type(name) is not str or not name.strip():
            raise InputError("feature_names must contain only non-empty strings.")
    if len(set(names)) != len(names):
        raise InputError("feature_names must not contain duplicate entries.")
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"values must be numeric: {exc}") from exc
    if arr.ndim != 2 or arr.shape[1] != len(names):
        raise InputError(
            f"values must be 2D and match length of feature_names ({len(names)}), "
            f"got shape {arr.shape}."
        )
    return find_exact_duplicate_columns(arr, names, atol=atol)


def _ovr_site_separability(
    values: NDArray[np.float64],
    site_ids: NDArray[np.str_],
    min_site_samples: int,
) -> float | None:
    """Compute max symmetrized one-vs-rest site-separability AUROC in ``[0.5, 1.0]``."""
    valid = np.isfinite(values)
    v = values[valid]
    s = site_ids[valid]
    best: float | None = None
    for site in sorted(set(s.tolist())):
        y_site = (s == site).astype(np.int64)
        n_pos = int(np.count_nonzero(y_site))
        n_neg = int(y_site.size - n_pos)
        if n_pos < min_site_samples or n_neg < min_site_samples:
            continue
        auc = tie_aware_auroc(y_site, v)
        sym = max(auc, 1.0 - auc)
        best = sym if best is None else max(best, sym)
    return best


def _conditional_site_separability(
    values: NDArray[np.float64],
    y_true: NDArray[np.int64],
    site_ids: NDArray[np.str_],
    min_stratum_samples: int,
) -> float:
    """Compute label-conditioned site separability weighted across ``y=0`` and ``y=1``."""
    strata_aucs: list[float] = []
    strata_weights: list[int] = []
    for cls in (0, 1):
        mask = (y_true == cls) & np.isfinite(values)
        if int(np.count_nonzero(mask)) < 2 * min_stratum_samples:
            continue
        sep = _ovr_site_separability(values[mask], site_ids[mask], min_stratum_samples)
        if sep is not None:
            strata_aucs.append(sep)
            strata_weights.append(int(np.count_nonzero(mask)))
    if strata_aucs:
        return float(np.average(strata_aucs, weights=strata_weights))
    # Fallback to raw separability if no single class stratum meets the sample floor.
    raw = _ovr_site_separability(values, site_ids, min_stratum_samples)
    return float(raw) if raw is not None else 0.5


def default_balanced_ridge_scorer(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.int64],
    x_val: NDArray[np.float64],
    *,
    alpha: float = 20.0,
) -> NDArray[np.float64]:
    """Fit a leak-free median-imputed, standardized, class-balanced L2 linear scorer.

    All imputation medians, means, and standard deviations are estimated strictly
    on ``x_train`` and applied to ``x_val``. All-``NaN`` training columns impute
    to ``0.0`` without emitting NumPy empty-slice warnings and are dropped by the
    zero-variance filter.

    Parameters
    ----------
    x_train : numpy.ndarray
        2D training feature matrix of shape ``(n_train, n_features)``.
    y_train : numpy.ndarray
        1D binary training labels in ``{0, 1}`` of shape ``(n_train,)``.
    x_val : numpy.ndarray
        2D held-out feature matrix of shape ``(n_val, n_features)``.
    alpha : float, optional
        Positive L2 regularization weight on feature coefficients. Defaults to ``20.0``.

    Returns
    -------
    numpy.ndarray
        1D continuous linear prediction scores for ``x_val`` of shape ``(n_val,)``.
    """
    reg = _validate_finite_real("alpha", alpha)
    if reg < 0.0:
        raise InputError(f"alpha must be >= 0.0, got {alpha!r}.")

    xt_raw = np.asarray(x_train, dtype=np.float64)
    yt = np.asarray(y_train, dtype=np.int64)
    xv_raw = np.asarray(x_val, dtype=np.float64)

    n_cols = xt_raw.shape[1]
    medians = np.zeros(n_cols, dtype=np.float64)
    for j in range(n_cols):
        col = xt_raw[:, j]
        fin = np.isfinite(col)
        if np.any(fin):
            medians[j] = float(np.median(col[fin]))

    xt = np.where(np.isfinite(xt_raw), xt_raw, medians)
    xv = np.where(np.isfinite(xv_raw), xv_raw, medians)

    mu = xt.mean(axis=0)
    sd = xt.std(axis=0)
    keep = sd > 1e-8
    if not np.any(keep):
        zeros: NDArray[np.float64] = np.zeros(int(x_val.shape[0]), dtype=np.float64)
        return zeros

    xt_kept = (xt[:, keep] - mu[keep]) / sd[keep]
    xv_kept = (xv[:, keep] - mu[keep]) / sd[keep]

    n_samples = int(yt.size)
    n_pos = max(int(np.count_nonzero(yt == 1)), 1)
    n_neg = max(n_samples - n_pos, 1)
    weights = np.where(yt == 1, n_samples / (2.0 * n_pos), n_samples / (2.0 * n_neg))
    y_signed = np.where(yt == 1, 1.0, -1.0)

    xt_aug = np.column_stack([xt_kept, np.ones(n_samples, dtype=np.float64)])
    xv_aug = np.column_stack([xv_kept, np.ones(xv_kept.shape[0], dtype=np.float64)])
    penalty = np.eye(xt_aug.shape[1], dtype=np.float64) * reg
    penalty[-1, -1] = 1e-6

    xt_weighted = xt_aug * weights[:, None]
    coef = np.linalg.solve(xt_weighted.T @ xt_aug + penalty, xt_weighted.T @ y_signed)
    return np.asarray(xv_aug @ coef, dtype=np.float64)


def audit_feature_signals(
    table: FeatureTable,
    y_true: Sequence[int] | Sequence[bool] | NDArray[Any],
    site_ids: Sequence[str] | NDArray[Any],
    *,
    feature_groups: Mapping[str, Sequence[str]] | None = None,
    perturbation_stability: Mapping[str, float] | None = None,
    fit_predict_fn: FitPredictFn | None = None,
    min_site_samples: int = 15,
    min_stratum_samples: int = 10,
    moderate_shift_threshold: float = 0.65,
    shortcut_risk_threshold: float = 0.75,
    simpson_gap_threshold: float = 0.05,
    deduplicate_group_features: bool = True,
    n_bootstrap: int = 0,
    ci_level: float = 0.95,
    seed: int = 0,
) -> SignalAuditResult:
    """Audit within-site biological signal versus label-conditioned site-shortcut risk.

    Uses the repository's canonical tie-aware Mann-Whitney U AUROC implementation
    (:func:`pynumbra.core._metrics.tie_aware_auroc`, shared with
    :func:`pynumbra.evaluation.classification.evaluate_classification`).

    Parameters
    ----------
    table : FeatureTable
        Framework-independent feature matrix of shape ``(n_samples, n_features)``.
    y_true : array_like
        1D binary target labels in ``{0, 1}`` (or ``bool``) aligned with rows of ``table``.
        Both classes must be present.
    site_ids : Sequence[str] | numpy.ndarray
        1D non-empty site identifiers aligned with rows of ``table`` containing at least
        two distinct sites.
    feature_groups : Mapping[str, Sequence[str]] | None, optional
        Optional mapping from group name to feature names evaluated under strict
        leave-site-out cross-validation.
    perturbation_stability : Mapping[str, float] | None, optional
        Optional per-feature stability scores attached to feature records.
    fit_predict_fn : FitPredictFn | None, optional
        Optional custom ``(x_train, y_train, x_val) -> scores`` callable used for
        leave-site-out group evaluation. Defaults to
        :func:`default_balanced_ridge_scorer`.
    min_site_samples : int, optional
        Minimum finite samples per site for within-site AUROC and raw site
        separability. Defaults to ``15``.
    min_stratum_samples : int, optional
        Minimum finite samples per class-by-site stratum for conditional site
        separability. Defaults to ``10``.
    moderate_shift_threshold : float, optional
        Conditional site-separability AUROC threshold for ``"moderate_site_shift"``.
        Defaults to ``0.65``.
    shortcut_risk_threshold : float, optional
        Conditional site-separability AUROC threshold for ``"scanner_shortcut_risk"``.
        Defaults to ``0.75``.
    simpson_gap_threshold : float, optional
        Minimum ``weighted_within_site_auroc - pooled_lso_auroc`` gap triggering a
        ``pooled_lso_simpson_shift`` warning. Defaults to ``0.05``.
    deduplicate_group_features : bool, optional
        Whether to collapse exact duplicate columns inside each evaluated feature group
        to their canonical representative before fitting. Defaults to ``True``.

    Returns
    -------
    SignalAuditResult
        Structured per-feature records, leave-site-out group summaries, duplicate
        groups, and diagnostic :class:`~pynumbra.core.findings.Finding` entries.
    """
    if not isinstance(cast(Any, table), FeatureTable):
        raise InputError("audit_feature_signals requires a FeatureTable instance.")

    min_site = _validate_positive_int("min_site_samples", min_site_samples, minimum=2)
    min_strat = _validate_positive_int("min_stratum_samples", min_stratum_samples, minimum=2)
    mod_thr = _validate_finite_real("moderate_shift_threshold", moderate_shift_threshold)
    risk_thr = _validate_finite_real("shortcut_risk_threshold", shortcut_risk_threshold)
    simp_thr = _validate_finite_real("simpson_gap_threshold", simpson_gap_threshold)
    if not (0.5 <= mod_thr <= risk_thr <= 1.0):
        raise InputError(
            "Thresholds must satisfy 0.5 <= moderate_shift_threshold <= "
            f"shortcut_risk_threshold <= 1.0, got {mod_thr!r} and {risk_thr!r}."
        )
    if simp_thr < 0.0:
        raise InputError(f"simpson_gap_threshold must be >= 0.0, got {simp_thr!r}.")

    y_raw = np.asarray(y_true)
    if y_raw.ndim != 1 or y_raw.size != table.n_samples:
        raise InputError(
            f"y_true must be 1D with length matching table.n_samples ({table.n_samples}), "
            f"got shape {y_raw.shape}."
        )
    if np.issubdtype(y_raw.dtype, np.bool_):
        y = y_raw.astype(np.int64)
    else:
        try:
            y_float = np.asarray(y_raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise InputError(f"y_true must be binary numeric or bool: {exc}") from exc
        if not np.all(np.isfinite(y_float)) or not np.all((y_float == 0.0) | (y_float == 1.0)):
            raise InputError("y_true must be binary with values strictly in {0, 1}.")
        y = y_float.astype(np.int64)
    if np.unique(y).size < 2:
        raise InputError("y_true must contain both classes (0 and 1).")

    site_raw = np.asarray(site_ids, dtype=object)
    if site_raw.ndim != 1 or site_raw.size != table.n_samples:
        raise InputError(
            f"site_ids must be 1D with length matching table.n_samples ({table.n_samples}), "
            f"got shape {site_raw.shape}."
        )
    site_strings: list[str] = []
    for entry in site_raw.tolist():
        if type(entry) is not str or not entry.strip():
            raise InputError("All entries in site_ids must be non-empty strings.")
        site_strings.append(entry.strip())
    sites = np.asarray(site_strings, dtype=np.str_)

    unique_sites = sorted(set(site_strings))
    if len(unique_sites) < 2:
        raise InputError("audit_feature_signals requires at least 2 distinct sites.")

    raw_nb: Any = n_bootstrap
    if isinstance(raw_nb, bool | np.bool_) or not isinstance(raw_nb, int | np.integer):
        raise InputError(f"n_bootstrap must be an integer >= 0, got {n_bootstrap!r}.")
    n_boot = int(raw_nb.item() if isinstance(raw_nb, np.generic) else raw_nb)
    if n_boot < 0:
        raise InputError(f"n_bootstrap must be an integer >= 0, got {n_bootstrap!r}.")
    ci_lvl = _validate_finite_real("ci_level", ci_level)
    if not (0.0 < ci_lvl < 1.0):
        raise InputError(f"ci_level must lie strictly in (0, 1), got {ci_level!r}.")
    if perturbation_stability is not None:
        for fname in table.feature_names:
            if fname in perturbation_stability:
                _validate_finite_real(
                    f"perturbation_stability[{fname!r}]", perturbation_stability[fname]
                )

    x_mat = table.values
    names = table.feature_names
    dup_map, dup_groups = find_exact_duplicate_features(x_mat, names)

    findings: list[Finding] = []
    if dup_groups:
        findings.append(
            Finding(
                code="duplicate_features_detected",
                severity="warning",
                message=f"Detected {len(dup_groups)} exact duplicate feature group(s).",
            )
        )

    feat_records: list[FeatureSignalRecord] = []
    for j, fname in enumerate(names):
        col = x_mat[:, j]
        site_aucs: list[float] = []
        site_weights: list[int] = []
        site_dirs: list[int] = []

        for site in unique_sites:
            mask = (sites == site) & np.isfinite(col)
            n_site = int(np.count_nonzero(mask))
            if n_site < min_site:
                continue
            ys = y[mask]
            if np.unique(ys).size < 2:
                continue
            auc = tie_aware_auroc(ys, col[mask])
            site_aucs.append(auc)
            site_weights.append(n_site)
            site_dirs.append(1 if auc >= 0.5 else -1)

        if not site_aucs:
            continue

        w_auc = float(np.average(site_aucs, weights=site_weights))
        bio_auc = max(w_auc, 1.0 - w_auc)
        direction: Literal["higher", "lower"] = "higher" if w_auc >= 0.5 else "lower"
        all_agree = len(set(site_dirs)) == 1

        cond_sep = _conditional_site_separability(col, y, sites, min_strat)
        raw_sep_opt = _ovr_site_separability(col, sites, min_site)
        raw_sep = float(raw_sep_opt) if raw_sep_opt is not None else 0.5

        if cond_sep >= risk_thr:
            tier: ShortcutTier = "scanner_shortcut_risk"
        elif cond_sep >= mod_thr:
            tier = "moderate_site_shift"
        elif n_boot > 0:
            # Deferred until BH-FDR q-values are computed across unique features.
            tier = "low_shift_non_significant"
        else:
            tier = "clean_biological" if bio_auc >= 0.60 else "low_shift_non_significant"

        stab = (
            float(perturbation_stability[fname])
            if perturbation_stability is not None and fname in perturbation_stability
            else None
        )
        delta_auc: float | None = None
        d_ci_lo: float | None = None
        d_ci_hi: float | None = None
        p_val: float | None = None
        if n_boot > 0:
            delta_auc = bio_auc - 0.5
            rng = np.random.default_rng(seed + j * 131)
            boot_deltas = np.empty(n_boot, dtype=np.float64)
            valid_b = 0
            # Patient-clustered bootstrap within each site stratum (folded bio_auc >= 0.5)
            col_dir = col if w_auc >= 0.5 else -col
            pat_arr = np.asarray(table.patient_ids)
            site_clusters: dict[str, list[NDArray[np.int64]]] = {}
            for site in unique_sites:
                s_idx = np.flatnonzero((sites == site) & np.isfinite(col_dir))
                if s_idx.size < min_site:
                    continue
                by_pat: dict[str, list[int]] = {}
                for row_i in s_idx:
                    by_pat.setdefault(str(pat_arr[int(row_i)]), []).append(int(row_i))
                site_clusters[site] = [
                    np.array(by_pat[pid], dtype=np.int64) for pid in sorted(by_pat)
                ]
            for _ in range(n_boot):
                b_aucs: list[float] = []
                b_w: list[int] = []
                for _site, clusters in site_clusters.items():
                    n_cl = len(clusters)
                    if n_cl == 0:
                        continue
                    picked_cl = rng.integers(0, n_cl, size=n_cl)
                    pick = np.concatenate([clusters[int(ci)] for ci in picked_cl])
                    yp = y[pick]
                    if np.unique(yp).size < 2:
                        continue
                    b_aucs.append(tie_aware_auroc(yp, col_dir[pick]))
                    b_w.append(int(pick.size))
                if b_aucs:
                    boot_deltas[valid_b] = float(np.average(b_aucs, weights=b_w)) - 0.5
                    valid_b += 1
            if valid_b >= max(2, n_boot // 4):
                bd = boot_deltas[:valid_b]
                alpha = 1.0 - ci_lvl
                d_ci_lo = float(np.percentile(bd, 100.0 * (alpha / 2.0)))
                d_ci_hi = float(np.percentile(bd, 100.0 * (1.0 - alpha / 2.0)))
                # Two-sided bootstrap p-value with +1 continuity correction
                n_le0 = int(np.count_nonzero(bd <= 0.0))
                n_ge0 = int(np.count_nonzero(bd >= 0.0))
                p_val = float(min(1.0, 2.0 * (min(n_le0, n_ge0) + 1) / (valid_b + 1)))

        feat_records.append(
            FeatureSignalRecord(
                feature_name=fname,
                within_site_auroc=bio_auc,
                direction_in_positive=direction,
                sites_evaluated=len(site_aucs),
                all_sites_agree=all_agree,
                conditional_site_separability_auroc=cond_sep,
                raw_site_separability_auroc=raw_sep,
                shortcut_tier=tier,
                perturbation_stability=stab,
                duplicate_of=dup_map.get(fname),
                delta_auroc=delta_auc,
                delta_auroc_ci_low=d_ci_lo,
                delta_auroc_ci_high=d_ci_hi,
                p_value=p_val,
                fdr_q_value=None,
            )
        )

    # Benjamini-Hochberg FDR adjustment across unique non-duplicate tested features
    if n_bootstrap > 0 and feat_records:
        unique_idx = [
            i
            for i, rec in enumerate(feat_records)
            if rec.duplicate_of is None and rec.p_value is not None
        ]
        if unique_idx:
            raw_ps = [float(feat_records[i].p_value or 1.0) for i in unique_idx]
            qs = compute_benjamini_hochberg_fdr(raw_ps)
            q_by_name = {feat_records[i].feature_name: qs[k] for k, i in enumerate(unique_idx)}
            updated: list[FeatureSignalRecord] = []
            for rec in feat_records:
                key = rec.duplicate_of if rec.duplicate_of is not None else rec.feature_name
                q_val = q_by_name.get(key)
                if q_val is not None:
                    resolved_tier = rec.shortcut_tier
                    if rec.conditional_site_separability_auroc < mod_thr:
                        has_sig_signal = (
                            q_val < 0.05
                            and rec.delta_auroc_ci_low is not None
                            and rec.delta_auroc_ci_low > 0.0
                        )
                        resolved_tier = (
                            "clean_biological" if has_sig_signal else "low_shift_non_significant"
                        )
                    updated.append(
                        FeatureSignalRecord(
                            feature_name=rec.feature_name,
                            within_site_auroc=rec.within_site_auroc,
                            direction_in_positive=rec.direction_in_positive,
                            sites_evaluated=rec.sites_evaluated,
                            all_sites_agree=rec.all_sites_agree,
                            conditional_site_separability_auroc=(
                                rec.conditional_site_separability_auroc
                            ),
                            raw_site_separability_auroc=rec.raw_site_separability_auroc,
                            shortcut_tier=resolved_tier,
                            perturbation_stability=rec.perturbation_stability,
                            duplicate_of=rec.duplicate_of,
                            delta_auroc=rec.delta_auroc,
                            delta_auroc_ci_low=rec.delta_auroc_ci_low,
                            delta_auroc_ci_high=rec.delta_auroc_ci_high,
                            p_value=rec.p_value,
                            fdr_q_value=q_val,
                        )
                    )
                else:
                    updated.append(rec)
            feat_records = updated

    feat_records.sort(key=lambda rec: (-rec.within_site_auroc, rec.feature_name))

    unique_top = [rec for rec in feat_records if rec.duplicate_of is None][:10]
    flagged_shortcuts = [
        rec.feature_name for rec in unique_top if rec.shortcut_tier == "scanner_shortcut_risk"
    ]
    if flagged_shortcuts:
        findings.append(
            Finding(
                code="scanner_shortcut_risk",
                severity="warning",
                message=(
                    f"{len(flagged_shortcuts)} of top-{len(unique_top)} unique features exceed "
                    f"label-conditioned site separability >= {risk_thr:.2f}: "
                    f"{', '.join(flagged_shortcuts[:3])}."
                ),
            )
        )

    flipped_top = [rec.feature_name for rec in unique_top if not rec.all_sites_agree]
    if flipped_top:
        findings.append(
            Finding(
                code="site_direction_flip",
                severity="info",
                message=(
                    f"{len(flipped_top)} of top-{len(unique_top)} unique features reverse "
                    "direction across sites."
                ),
            )
        )

    scorer = fit_predict_fn or default_balanced_ridge_scorer
    name_to_idx = {name: idx for idx, name in enumerate(names)}
    group_records: list[GroupSignalRecord] = []

    if feature_groups:
        for group_name, group_cols in feature_groups.items():
            raw_cols = list(dict.fromkeys(c for c in group_cols if c in name_to_idx))
            if not raw_cols:
                continue
            if deduplicate_group_features:
                seen_canon: set[str] = set()
                eval_cols: list[str] = []
                for col_name in raw_cols:
                    canon = dup_map.get(col_name, col_name)
                    if canon not in seen_canon:
                        seen_canon.add(canon)
                        eval_cols.append(col_name)
            else:
                eval_cols = raw_cols

            col_idx = [name_to_idx[col_name] for col_name in eval_cols]
            x_group = x_mat[:, col_idx]
            oof = np.full(table.n_samples, np.nan, dtype=np.float64)

            for site in unique_sites:
                tr = sites != site
                va = sites == site
                if np.unique(y[tr]).size < 2 or np.unique(y[va]).size < 2:
                    continue
                preds = np.asarray(scorer(x_group[tr], y[tr], x_group[va]), dtype=np.float64)
                expected_n = int(np.count_nonzero(va))
                if preds.ndim != 1 or preds.shape[0] != expected_n:
                    raise InputError(
                        f"fit_predict_fn for group {group_name!r} returned shape {preds.shape}; "
                        f"expected ({expected_n},)."
                    )
                oof[va] = preds

            ok = np.isfinite(oof)
            if int(np.count_nonzero(ok)) < 2 or np.unique(y[ok]).size < 2:
                continue

            pooled_auc = tie_aware_auroc(y[ok], oof[ok])
            ws_aucs: list[float] = []
            ws_ns: list[int] = []
            for site in unique_sites:
                ms = ok & (sites == site)
                n_ms = int(np.count_nonzero(ms))
                if n_ms >= min_site and np.unique(y[ms]).size == 2:
                    ws_aucs.append(tie_aware_auroc(y[ms], oof[ms]))
                    ws_ns.append(n_ms)
            w_within = float(np.average(ws_aucs, weights=ws_ns)) if ws_aucs else float("nan")
            gap = (w_within - pooled_auc) if math.isfinite(w_within) else 0.0

            if gap >= simp_thr:
                findings.append(
                    Finding(
                        code="pooled_lso_simpson_shift",
                        severity="warning",
                        message=(
                            f"Group '{group_name}' pooled LSO AUROC ({pooled_auc:.3f}) trails "
                            f"within-site mean ({w_within:.3f}, gap={gap:.3f})."
                        ),
                    )
                )

            group_records.append(
                GroupSignalRecord(
                    group_name=group_name,
                    n_features=len(raw_cols),
                    n_unique_features=len(eval_cols),
                    pooled_lso_auroc=pooled_auc,
                    weighted_within_site_auroc=w_within,
                    simpson_gap=gap,
                )
            )

    return SignalAuditResult(
        n_samples=table.n_samples,
        n_sites=len(unique_sites),
        feature_reports=tuple(feat_records),
        group_reports=tuple(group_records),
        duplicate_groups=dup_groups,
        findings=tuple(findings),
    )


def compute_benjamini_hochberg_fdr(p_values: Sequence[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values (monotone in ``[0, 1]``).

    Parameters
    ----------
    p_values : Sequence[float]
        Non-empty sequence of finite raw p-values within ``[0.0, 1.0]``.
    """
    m = len(p_values)
    if m == 0:
        raise InputError("p_values must be non-empty.")
    vals = [float(p) for p in p_values]
    for p in vals:
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise InputError(f"Each p-value must be finite and in [0, 1], got {p!r}.")

    order = sorted(range(m), key=lambda idx: vals[idx])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rev_pos in range(m - 1, -1, -1):
        rank = rev_pos + 1
        raw_q = vals[order[rev_pos]] * (float(m) / float(rank))
        running_min = min(running_min, raw_q)
        q_sorted[rev_pos] = max(0.0, min(1.0, running_min))

    q_out = [0.0] * m
    for pos, orig_idx in enumerate(order):
        q_out[orig_idx] = q_sorted[pos]
    return q_out


@dataclass(frozen=True, slots=True)
class PairedDeltaAurocResult:
    """Paired bootstrap confidence interval and p-value comparing two binary scorers."""

    n_samples: int
    n_clusters: int
    auroc_a: float
    auroc_b: float
    delta_auroc: float
    ci_low: float
    ci_high: float
    p_value: float
    ci_level: float
    n_bootstrap: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize paired bootstrap delta-AUROC summary to strict JSON."""
        return {
            "n_samples": self.n_samples,
            "n_clusters": self.n_clusters,
            "auroc_a": _json_float(self.auroc_a),
            "auroc_b": _json_float(self.auroc_b),
            "delta_auroc": _json_float(self.delta_auroc),
            "ci_low": _json_float(self.ci_low),
            "ci_high": _json_float(self.ci_high),
            "p_value": _json_float(self.p_value),
            "ci_level": self.ci_level,
            "n_bootstrap": self.n_bootstrap,
        }


def paired_bootstrap_delta_auroc(
    y_true: Sequence[int] | Sequence[bool] | NDArray[Any],
    scores_a: Sequence[float] | NDArray[Any],
    scores_b: Sequence[float] | NDArray[Any],
    *,
    patient_ids: Sequence[str] | None = None,
    n_bootstrap: int = 500,
    ci_level: float = 0.95,
    seed: int = 0,
) -> PairedDeltaAurocResult:
    """Compute paired (optionally patient-clustered) bootstrap CI for ``AUROC(B) - AUROC(A)``."""
    yt = np.asarray(y_true, dtype=np.int64)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    if yt.ndim != 1 or sa.ndim != 1 or sb.ndim != 1 or not (yt.size == sa.size == sb.size):
        raise InputError("y_true, scores_a, and scores_b must be 1D arrays of equal length.")
    if yt.size < 4 or np.unique(yt).size < 2:
        raise InputError("y_true must contain at least 4 samples and both binary classes.")
    if not np.all(np.isfinite(sa)) or not np.all(np.isfinite(sb)):
        raise InputError("scores_a and scores_b must be finite.")
    n_boot = _validate_positive_int("n_bootstrap", n_bootstrap, minimum=20)
    if not (0.0 < ci_level < 1.0):
        raise InputError("ci_level must lie in (0, 1).")

    auc_a = tie_aware_auroc(yt, sa)
    auc_b = tie_aware_auroc(yt, sb)
    delta = auc_b - auc_a

    if patient_ids is not None:
        if len(patient_ids) != int(yt.size):
            raise InputError("patient_ids length must match y_true length.")
        grouped: dict[str, list[int]] = {}
        for idx, pid in enumerate(patient_ids):
            grouped.setdefault(str(pid), []).append(idx)
        clusters = [np.array(grouped[k], dtype=np.int64) for k in sorted(grouped)]
    else:
        clusters = [np.array([i], dtype=np.int64) for i in range(int(yt.size))]

    rng = np.random.default_rng(seed)
    n_cl = len(clusters)
    deltas = np.empty(n_boot, dtype=np.float64)
    valid = 0
    for _ in range(n_boot * 2):
        if valid >= n_boot:
            break
        picked = rng.integers(0, n_cl, size=n_cl)
        sel = np.concatenate([clusters[int(ci)] for ci in picked])
        yb = yt[sel]
        if np.unique(yb).size < 2:
            continue
        deltas[valid] = tie_aware_auroc(yb, sb[sel]) - tie_aware_auroc(yb, sa[sel])
        valid += 1
    if valid < 10:
        raise InputError("Insufficient valid bootstrap resamples containing both classes.")
    bd = deltas[:valid]
    alpha = 1.0 - ci_level
    ci_lo = float(np.percentile(bd, 100.0 * (alpha / 2.0)))
    ci_hi = float(np.percentile(bd, 100.0 * (1.0 - alpha / 2.0)))
    n_le0 = int(np.count_nonzero(bd <= 0.0))
    n_ge0 = int(np.count_nonzero(bd >= 0.0))
    p_val = float(min(1.0, 2.0 * (min(n_le0, n_ge0) + 1) / (valid + 1)))
    return PairedDeltaAurocResult(
        n_samples=int(yt.size),
        n_clusters=n_cl,
        auroc_a=auc_a,
        auroc_b=auc_b,
        delta_auroc=delta,
        ci_low=ci_lo,
        ci_high=ci_hi,
        p_value=p_val,
        ci_level=ci_level,
        n_bootstrap=valid,
    )


@dataclass(frozen=True, slots=True)
class LateFusionComparisonResult:
    """Nested-CV comparison of clinical-only baseline versus clinical+auxiliary late fusion."""

    n_samples: int
    n_outer_folds: int
    outer_strategy: str
    clinical_only_auroc: float
    auxiliary_only_auroc: float
    late_fusion_auroc: float
    delta_auroc_vs_clinical: PairedDeltaAurocResult
    selected_alpha_by_fold: tuple[float, ...]
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize nested-CV late-fusion comparison to strict JSON."""
        return {
            "n_samples": self.n_samples,
            "n_outer_folds": self.n_outer_folds,
            "outer_strategy": self.outer_strategy,
            "clinical_only_auroc": _json_float(self.clinical_only_auroc),
            "auxiliary_only_auroc": _json_float(self.auxiliary_only_auroc),
            "late_fusion_auroc": _json_float(self.late_fusion_auroc),
            "delta_auroc_vs_clinical": self.delta_auroc_vs_clinical.to_dict(),
            "selected_alpha_by_fold": list(self.selected_alpha_by_fold),
            "findings": [f.to_dict() for f in self.findings],
        }


def compare_clinical_late_fusion(
    clinical_table: FeatureTable,
    auxiliary_table: FeatureTable,
    y_true: Sequence[int] | Sequence[bool] | NDArray[Any],
    records: Sequence[CaseRecord],
    *,
    outer_strategy: Literal["group_kfold", "leave_site_out"] = "group_kfold",
    outer_folds: int = 4,
    inner_folds: int = 3,
    fusion_weights: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    reg: float = 1.0,
    n_bootstrap: int = 400,
    seed: int = 0,
) -> LateFusionComparisonResult:
    """Compare clinical baseline vs. leak-free nested-CV late fusion with an auxiliary table.

    In each outer fold, linear risk models for clinical-only and auxiliary-only
    features are fit strictly inside inner folds to select the convex blend weight
    ``alpha in [0, 1]`` maximizing inner-CV out-of-fold AUROC. The selected
    ``alpha`` is then applied strictly out-of-fold to the outer test set.
    """
    n = len(records)
    if clinical_table.n_samples != n or auxiliary_table.n_samples != n:
        raise InputError("clinical_table, auxiliary_table, and records must have equal length.")
    yt = np.asarray(y_true, dtype=np.int64)
    if yt.ndim != 1 or yt.size != n or np.unique(yt).size < 2:
        raise InputError("y_true must be a 1D binary array with both classes aligned to records.")
    case_to_idx = {rec.case_id: i for i, rec in enumerate(records)}
    xc = np.asarray(clinical_table.values, dtype=np.float64)
    xa = np.asarray(auxiliary_table.values, dtype=np.float64)

    plan = nested_splits(
        records,
        outer_strategy=outer_strategy,
        inner_strategy="group_kfold",
        outer_folds=outer_folds,
        inner_folds=inner_folds,
        stratify=False,
        seed=seed,
    )
    oof_clin = np.full(n, np.nan, dtype=np.float64)
    oof_aux = np.full(n, np.nan, dtype=np.float64)
    oof_fuse = np.full(n, np.nan, dtype=np.float64)
    chosen_alphas: list[float] = []

    def _zscore_pair(
        tr_scores: NDArray[np.float64], te_scores: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        mu = float(np.mean(tr_scores))
        sd = float(np.std(tr_scores))
        if sd <= 1e-12:
            return tr_scores - mu, te_scores - mu
        return (tr_scores - mu) / sd, (te_scores - mu) / sd

    for nf in plan.folds:
        # Inner CV to select blend weight alpha strictly inside outer training fold
        tr_outer_idx = np.array(
            [case_to_idx[r.case_id] for r in nf.outer_fold.train], dtype=np.int64
        )
        te_outer_idx = np.array(
            [case_to_idx[r.case_id] for r in nf.outer_fold.test], dtype=np.int64
        )
        inner_c = np.full(n, np.nan, dtype=np.float64)
        inner_a = np.full(n, np.nan, dtype=np.float64)
        for inf in nf.inner_plan.folds:
            itr = np.array([case_to_idx[r.case_id] for r in inf.train], dtype=np.int64)
            iva = np.array([case_to_idx[r.case_id] for r in inf.test], dtype=np.int64)
            if np.unique(yt[itr]).size < 2:
                continue
            sc_tr = default_balanced_ridge_scorer(xc[itr], yt[itr], xc[itr], alpha=reg)
            sc_va = default_balanced_ridge_scorer(xc[itr], yt[itr], xc[iva], alpha=reg)
            sa_tr = default_balanced_ridge_scorer(xa[itr], yt[itr], xa[itr], alpha=reg)
            sa_va = default_balanced_ridge_scorer(xa[itr], yt[itr], xa[iva], alpha=reg)
            _, inner_c[iva] = _zscore_pair(sc_tr, sc_va)
            _, inner_a[iva] = _zscore_pair(sa_tr, sa_va)

        ok_in = np.isfinite(inner_c[tr_outer_idx]) & np.isfinite(inner_a[tr_outer_idx])
        best_alpha = 0.0
        best_auc = -1.0
        if int(np.count_nonzero(ok_in)) >= 2 and np.unique(yt[tr_outer_idx[ok_in]]).size == 2:
            yi = yt[tr_outer_idx[ok_in]]
            ci = inner_c[tr_outer_idx[ok_in]]
            ai = inner_a[tr_outer_idx[ok_in]]
            for a_cand in fusion_weights:
                auc_val = tie_aware_auroc(yi, (1.0 - a_cand) * ci + a_cand * ai)
                if auc_val > best_auc:
                    best_auc = auc_val
                    best_alpha = float(a_cand)
        chosen_alphas.append(best_alpha)

        if np.unique(yt[tr_outer_idx]).size < 2:
            continue
        sc_otr = default_balanced_ridge_scorer(
            xc[tr_outer_idx], yt[tr_outer_idx], xc[tr_outer_idx], alpha=reg
        )
        sc_ote = default_balanced_ridge_scorer(
            xc[tr_outer_idx], yt[tr_outer_idx], xc[te_outer_idx], alpha=reg
        )
        sa_otr = default_balanced_ridge_scorer(
            xa[tr_outer_idx], yt[tr_outer_idx], xa[tr_outer_idx], alpha=reg
        )
        sa_ote = default_balanced_ridge_scorer(
            xa[tr_outer_idx], yt[tr_outer_idx], xa[te_outer_idx], alpha=reg
        )
        _, zc_te = _zscore_pair(sc_otr, sc_ote)
        _, za_te = _zscore_pair(sa_otr, sa_ote)
        oof_clin[te_outer_idx] = zc_te
        oof_aux[te_outer_idx] = za_te
        oof_fuse[te_outer_idx] = (1.0 - best_alpha) * zc_te + best_alpha * za_te

    valid = np.isfinite(oof_clin) & np.isfinite(oof_aux) & np.isfinite(oof_fuse)
    if int(np.count_nonzero(valid)) < 4 or np.unique(yt[valid]).size < 2:
        raise InputError("Insufficient valid outer-fold predictions for late-fusion comparison.")
    p_valid = [records[int(i)].patient_id for i in np.flatnonzero(valid)]
    delta_res = paired_bootstrap_delta_auroc(
        yt[valid],
        oof_clin[valid],
        oof_fuse[valid],
        patient_ids=p_valid,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    findings: list[Finding] = []
    if delta_res.ci_low <= 0.0 <= delta_res.ci_high:
        findings.append(
            Finding(
                code="late_fusion_increment_inconclusive",
                severity="info",
                message=(
                    f"Nested-CV late-fusion delta AUROC vs clinical baseline is "
                    f"{delta_res.delta_auroc:+.3f} (95% CI [{delta_res.ci_low:+.3f}, "
                    f"{delta_res.ci_high:+.3f}], spans 0)."
                ),
            )
        )
    return LateFusionComparisonResult(
        n_samples=int(np.count_nonzero(valid)),
        n_outer_folds=len(plan.folds),
        outer_strategy=outer_strategy,
        clinical_only_auroc=delta_res.auroc_a,
        auxiliary_only_auroc=tie_aware_auroc(yt[valid], oof_aux[valid]),
        late_fusion_auroc=delta_res.auroc_b,
        delta_auroc_vs_clinical=delta_res,
        selected_alpha_by_fold=tuple(chosen_alphas),
        findings=tuple(findings),
    )
