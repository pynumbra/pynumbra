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
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import InputError

__all__ = [
    "FeatureSignalRecord",
    "FitPredictFn",
    "GroupSignalRecord",
    "ShortcutTier",
    "SignalAuditResult",
    "audit_feature_signals",
    "default_balanced_ridge_scorer",
    "find_exact_duplicate_features",
]

ShortcutTier = Literal["clean_biological", "moderate_site_shift", "scanner_shortcut_risk"]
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
    shortcut_tier : Literal["clean_biological", "moderate_site_shift", "scanner_shortcut_risk"]
        Risk tier assigned from ``conditional_site_separability_auroc``.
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
        else:
            tier = "clean_biological"

        stab = (
            float(perturbation_stability[fname])
            if perturbation_stability is not None and fname in perturbation_stability
            else None
        )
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
            )
        )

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
