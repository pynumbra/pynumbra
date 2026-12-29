# SPDX-License-Identifier: Apache-2.0
"""Leak-free nested-CV stacked late-fusion comparator in pure NumPy."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.analysis.signal_audit import FitPredictFn, default_balanced_ridge_scorer
from pynumbra.core._metrics import (
    PairedAurocDiffResult,
    PairedBrierDiffResult,
    brier_score,
    clip_probabilities,
    fit_calibration_intercept,
    fit_logistic_recalibration_2d,
    logit,
    paired_bootstrap_auroc_diff,
    paired_bootstrap_brier_diff,
    sigmoid,
    step_auprc,
    tie_aware_auroc,
)
from pynumbra.core.findings import Finding
from pynumbra.core.splits import CaseRecord, NestedSplitPlan, nested_splits
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "FusionComparisonRecord",
    "FusionFoldSummary",
    "FusionModelMetrics",
    "StackedFusionResult",
    "evaluate_stacked_late_fusion",
]

FusionRole = Literal["baseline_only", "candidate_only", "stacked_fusion"]
MetaLearner = Literal["logistic", "ridge"]
FoldStatus = Literal["evaluated", "skipped"]
ComparisonMetric = Literal["auroc", "brier_score"]

_OE_LOW_BOUND = 0.80
_OE_HIGH_BOUND = 1.25
_SLOPE_LOW_BOUND = 0.70
_SLOPE_HIGH_BOUND = 1.30
_MIN_STD_TOL = 1e-8


def _opt_json_float(value: float | None) -> float | None:
    """Return a finite float or ``None`` for strict RFC-8259 JSON serialization."""
    if value is None:
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _validate_int_scalar(name: str, value: Any, *, minimum: int | None = None) -> int:
    """Validate an integer scalar, rejecting booleans and optional lower-bound violations."""
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise InputError(f"{name} must be an integer, got {value!r}.")
    ival = int(value.item() if isinstance(value, np.generic) else value)
    if minimum is not None and ival < minimum:
        raise InputError(f"{name} must be an integer >= {minimum}, got {ival}.")
    return ival


def _validate_binary_labels(y_true: Any) -> NDArray[np.int64]:
    """Validate a 1D binary label array in ``{0, 1}`` (or ``bool``) with both classes."""
    raw = np.asarray(y_true)
    if raw.ndim != 1 or raw.size == 0:
        raise InputError(f"y_true must be a non-empty 1D array, got shape {raw.shape}.")
    if np.issubdtype(raw.dtype, np.bool_):
        y = raw.astype(np.int64)
    else:
        try:
            y_float = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise InputError(f"y_true must contain binary labels in {{0, 1}}: {exc}") from exc
        if not np.all(np.isfinite(y_float)) or not np.all((y_float == 0.0) | (y_float == 1.0)):
            raise InputError("y_true must contain only binary values in {0, 1}.")
        y = y_float.astype(np.int64)
    if np.unique(y).size < 2:
        raise InputError("y_true must contain both classes (0 and 1).")
    return y


def _validate_positive_real(name: str, value: Any) -> float:
    """Validate a finite strictly positive real scalar, rejecting booleans."""
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise InputError(f"{name} must be a finite positive real scalar, got {value!r}.")
    fval = float(value.item() if isinstance(value, np.generic) else value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise InputError(f"{name} must be a finite positive real scalar, got {value!r}.")
    return fval


def _validate_nonempty_str_seq(values: Any, expected_len: int, name: str) -> list[str]:
    """Validate a 1D sequence of non-empty strings matching ``expected_len``."""
    raw = np.asarray(values, dtype=object)
    if raw.ndim != 1 or raw.size != expected_len:
        raise InputError(f"{name} must be 1D with length {expected_len}, got shape {raw.shape}.")
    out: list[str] = []
    for entry in raw.tolist():
        if type(entry) is not str or not entry.strip():
            raise InputError(f"All entries in {name} must be non-empty strings.")
        out.append(entry.strip())
    return out


def _freeze_optional_float_map(mapping: Mapping[str, float | None]) -> Mapping[str, float | None]:
    """Copy a string-to-optional-float mapping into an immutable ``MappingProxyType``."""
    frozen: dict[str, float | None] = {}
    for key, val in mapping.items():
        if val is None:
            frozen[str(key)] = None
        else:
            fval = float(val)
            frozen[str(key)] = fval if math.isfinite(fval) else None
    return MappingProxyType(frozen)


@dataclass(frozen=True, slots=True)
class FusionModelMetrics:
    """Pooled outer-test evaluation metrics for a single fusion arm.

    All arms (``baseline_only``, each ``candidate_only:<block>``, and
    ``stacked_fusion``) are evaluated on the identical shared finite outer-test
    mask. Non-finite floats serialize as ``None`` under strict RFC-8259 JSON.

    Parameters
    ----------
    model_name : str
        Arm identifier (``"baseline_only"``, ``"candidate_only:<block>"``, or
        ``"stacked_fusion"``).
    role : Literal["baseline_only", "candidate_only", "stacked_fusion"]
        Semantic role of the evaluated model arm.
    block_names : tuple[str, ...]
        Feature-block names consumed by this arm.
    n_samples : int
        Number of pooled outer-test rows in the shared finite mask.
    n_positive : int
        Count of positive (``y == 1``) rows in the shared finite mask.
    n_negative : int
        Count of negative (``y == 0``) rows in the shared finite mask.
    auroc : float | None
        Tie-aware pooled outer-test AUROC in ``[0.0, 1.0]`` (unitless).
    auprc : float | None
        Step-function pooled outer-test Average Precision in ``[0.0, 1.0]`` (unitless).
    brier_score : float | None
        Pooled outer-test Brier score (mean squared error) in ``[0.0, 1.0]``.
    observed_rate : float | None
        Mean observed outcome rate on the shared outer-test mask.
    expected_rate : float | None
        Mean predicted probability on the shared outer-test mask.
    oe_ratio : float | None
        Observed-to-expected ratio ``observed_rate / max(expected_rate, 1e-12)``.
    calibration_intercept : float | None
        Calibration-in-the-large (CITL) intercept on clipped model log-odds.
    calibration_slope : float | None
        Logistic recalibration slope on clipped model log-odds.
    calibration_converged : bool
        Whether 2D logistic recalibration converged.
    fold_aurocs : Mapping[str, float | None]
        Mapping from evaluated outer ``fold_id`` to within-fold AUROC (or ``None``
        when that outer-test fold contains only one class).
    """

    model_name: str
    role: FusionRole
    block_names: tuple[str, ...]
    n_samples: int
    n_positive: int
    n_negative: int
    auroc: float | None
    auprc: float | None
    brier_score: float | None
    observed_rate: float | None
    expected_rate: float | None
    oe_ratio: float | None
    calibration_intercept: float | None
    calibration_slope: float | None
    calibration_converged: bool
    fold_aurocs: Mapping[str, float | None]

    def __post_init__(self) -> None:
        """Freeze tuple and mapping fields for immutability."""
        object.__setattr__(self, "block_names", tuple(self.block_names))
        object.__setattr__(self, "fold_aurocs", _freeze_optional_float_map(self.fold_aurocs))

    def to_dict(self) -> dict[str, Any]:
        """Serialize model metrics strictly to RFC-8259 JSON without patient IDs."""
        return {
            "model_name": self.model_name,
            "role": self.role,
            "block_names": list(self.block_names),
            "n_samples": self.n_samples,
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "auroc": _opt_json_float(self.auroc),
            "auprc": _opt_json_float(self.auprc),
            "brier_score": _opt_json_float(self.brier_score),
            "observed_rate": _opt_json_float(self.observed_rate),
            "expected_rate": _opt_json_float(self.expected_rate),
            "oe_ratio": _opt_json_float(self.oe_ratio),
            "calibration_intercept": _opt_json_float(self.calibration_intercept),
            "calibration_slope": _opt_json_float(self.calibration_slope),
            "calibration_converged": self.calibration_converged,
            "fold_aurocs": {k: _opt_json_float(v) for k, v in self.fold_aurocs.items()},
        }


@dataclass(frozen=True, slots=True)
class FusionFoldSummary:
    """Per-outer-fold status and fitted meta-learner weights without patient IDs.

    Parameters
    ----------
    fold_id : str
        Outer fold identifier.
    held_out_site : str | None
        Held-out site identifier under ``leave_site_out``, or ``None``.
    n_outer_train : int
        Number of cases in the outer training split.
    n_outer_test : int
        Number of cases in the outer held-out test split.
    n_inner_folds_used : int
        Number of non-degenerate inner CV folds used to construct inner OOF scores.
    status : Literal["evaluated", "skipped"]
        Whether this outer fold produced evaluated outer-test predictions.
    skip_reason : str | None
        Machine-readable reason when ``status == "skipped"``, otherwise ``None``.
    meta_coefficients : Mapping[str, float | None]
        Mapping from feature-block name to fitted standardized meta-learner weight
        (``None`` when skipped or dropped as zero-variance).
    """

    fold_id: str
    held_out_site: str | None
    n_outer_train: int
    n_outer_test: int
    n_inner_folds_used: int
    status: FoldStatus
    skip_reason: str | None
    meta_coefficients: Mapping[str, float | None]

    def __post_init__(self) -> None:
        """Freeze ``meta_coefficients`` as an immutable ``MappingProxyType``."""
        object.__setattr__(
            self, "meta_coefficients", _freeze_optional_float_map(self.meta_coefficients)
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize fold summary strictly to RFC-8259 JSON without patient IDs."""
        return {
            "fold_id": self.fold_id,
            "held_out_site": self.held_out_site,
            "n_outer_train": self.n_outer_train,
            "n_outer_test": self.n_outer_test,
            "n_inner_folds_used": self.n_inner_folds_used,
            "status": self.status,
            "skip_reason": self.skip_reason,
            "meta_coefficients": {k: _opt_json_float(v) for k, v in self.meta_coefficients.items()},
        }


@dataclass(frozen=True, slots=True)
class FusionComparisonRecord:
    """Paired patient-clustered bootstrap difference record for AUROC or Brier score.

    Contains zero raw ``patient_id`` strings. Sign convention matches the underlying
    bootstrap primitives: ``delta = estimate_a - estimate_b`` (positive AUROC delta
    favors ``model_a``; negative Brier-score delta favors ``model_a``).

    Parameters
    ----------
    model_a, model_b : str
        Compared model arm identifiers (``delta = model_a - model_b``).
    metric_name : Literal["auroc", "brier_score"]
        Evaluated metric identifier.
    estimate_a, estimate_b : float | None
        Observed pooled outer-test metric estimates for ``model_a`` and ``model_b``.
    delta : float | None
        Observed difference ``estimate_a - estimate_b``.
    ci_low, ci_high : float | None
        Percentile bootstrap confidence bounds.
    two_sided_p_value : float | None
        Phipson-Smyth smoothed two-sided bootstrap p-value in ``(0.0, 1.0]``.
    n_bootstrap, n_valid_draws : int
        Total replicates attempted and valid non-degenerate replicates used.
    n_samples, n_clusters : int
        Shared evaluated sample count and unique patient cluster count.
    clustered : bool
        Whether patient-clustered bootstrap resampling was performed.
    ci_level : float
        Nominal confidence level strictly in ``(0.0, 1.0)``.
    seed : int
        Deterministic integer random seed.
    """

    model_a: str
    model_b: str
    metric_name: ComparisonMetric
    estimate_a: float | None
    estimate_b: float | None
    delta: float | None
    ci_low: float | None
    ci_high: float | None
    two_sided_p_value: float | None
    n_bootstrap: int
    n_valid_draws: int
    n_samples: int
    n_clusters: int
    clustered: bool
    ci_level: float
    seed: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize comparison record strictly to RFC-8259 JSON without patient IDs."""
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "metric_name": self.metric_name,
            "estimate_a": _opt_json_float(self.estimate_a),
            "estimate_b": _opt_json_float(self.estimate_b),
            "delta": _opt_json_float(self.delta),
            "ci_low": _opt_json_float(self.ci_low),
            "ci_high": _opt_json_float(self.ci_high),
            "two_sided_p_value": _opt_json_float(self.two_sided_p_value),
            "n_bootstrap": self.n_bootstrap,
            "n_valid_draws": self.n_valid_draws,
            "n_samples": self.n_samples,
            "n_clusters": self.n_clusters,
            "clustered": self.clustered,
            "ci_level": self.ci_level,
            "seed": self.seed,
        }


@dataclass(frozen=True, slots=True)
class StackedFusionResult:
    """Complete leak-free nested-CV stacked late-fusion comparison report.

    Contains zero raw ``patient_id`` strings in serialized JSON or diagnostic
    messages.

    Parameters
    ----------
    baseline_block : str
        Name of the baseline feature block.
    candidate_blocks : tuple[str, ...]
        Names of candidate feature blocks combined with ``baseline_block``.
    outer_strategy : str
        Outer cross-validation strategy name (``"leave_site_out"`` or ``"group_kfold"``).
    n_outer_splits : int
        Total number of outer folds in the nested CV plan.
    n_outer_folds_evaluated : int
        Number of outer folds that yielded evaluated outer-test predictions.
    n_outer_folds_skipped : int
        Number of outer folds skipped due to degenerate training/inner splits.
    n_samples : int
        Number of rows in the shared finite outer-test evaluation mask.
    n_clusters : int
        Number of unique patient clusters in the shared finite outer-test mask.
    meta_learner : Literal["logistic", "ridge"]
        Regularized meta-learner family used for calibration and stacking.
    meta_alpha : float
        Positive L2 regularization strength used in the meta-learner.
    split_digest : str
        Deterministic SHA-256 hex digest of the pseudonymous ``NestedSplitPlan``.
    model_metrics : tuple[FusionModelMetrics, ...]
        Metrics for ``baseline_only``, each ``candidate_only:<block>``, and
        ``stacked_fusion`` evaluated on identical shared outer-test rows.
    fold_reports : tuple[FusionFoldSummary, ...]
        Per-outer-fold summaries and fitted standardized meta-learner weights.
    auroc_comparisons : tuple[FusionComparisonRecord, ...]
        Paired patient-clustered bootstrap delta AUROC comparisons vs. baseline.
    brier_comparisons : tuple[FusionComparisonRecord, ...]
        Paired patient-clustered bootstrap delta Brier-score comparisons vs. baseline.
    findings : tuple[Finding, ...]
        Structured non-PHI diagnostic findings.
    """

    baseline_block: str
    candidate_blocks: tuple[str, ...]
    outer_strategy: str
    n_outer_splits: int
    n_outer_folds_evaluated: int
    n_outer_folds_skipped: int
    n_samples: int
    n_clusters: int
    meta_learner: MetaLearner
    meta_alpha: float
    split_digest: str
    model_metrics: tuple[FusionModelMetrics, ...]
    fold_reports: tuple[FusionFoldSummary, ...]
    auroc_comparisons: tuple[FusionComparisonRecord, ...]
    brier_comparisons: tuple[FusionComparisonRecord, ...]
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the stacked fusion report strictly to RFC-8259 JSON without patient IDs."""
        return {
            "baseline_block": self.baseline_block,
            "candidate_blocks": list(self.candidate_blocks),
            "outer_strategy": self.outer_strategy,
            "n_outer_splits": self.n_outer_splits,
            "n_outer_folds_evaluated": self.n_outer_folds_evaluated,
            "n_outer_folds_skipped": self.n_outer_folds_skipped,
            "n_samples": self.n_samples,
            "n_clusters": self.n_clusters,
            "meta_learner": self.meta_learner,
            "meta_alpha": self.meta_alpha,
            "split_digest": self.split_digest,
            "model_metrics": [m.to_dict() for m in self.model_metrics],
            "fold_reports": [f.to_dict() for f in self.fold_reports],
            "auroc_comparisons": [c.to_dict() for c in self.auroc_comparisons],
            "brier_comparisons": [c.to_dict() for c in self.brier_comparisons],
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True, slots=True)
class _FittedMetaModel:
    """Frozen outer-train-fitted imputer, standardizer, and L2 linear head."""

    kind: MetaLearner
    medians: NDArray[np.float64]
    means: NDArray[np.float64]
    stds: NDArray[np.float64]
    keep_mask: NDArray[np.bool_]
    weights: NDArray[np.float64]
    intercept: float

    def predict(self, raw_scores: NDArray[np.float64]) -> tuple[NDArray[np.float64], int]:
        """Transform held-out base scores into probabilities in ``[0.0, 1.0]``."""
        arr = np.asarray(raw_scores, dtype=np.float64)
        n_rows = int(arr.shape[0])
        if not np.any(self.keep_mask):
            if self.kind == "logistic":
                return np.asarray(
                    sigmoid(np.full(n_rows, self.intercept, dtype=np.float64)), dtype=np.float64
                ), 0
            raw_pred = np.full(n_rows, self.intercept, dtype=np.float64)
            n_clip = int(np.count_nonzero((raw_pred < 0.0) | (raw_pred > 1.0)))
            return np.asarray(np.clip(raw_pred, 0.0, 1.0), dtype=np.float64), n_clip

        imputed = np.where(np.isfinite(arr), arr, self.medians)
        standardized = (imputed[:, self.keep_mask] - self.means) / self.stds
        linear = standardized @ self.weights + self.intercept
        if self.kind == "logistic":
            return np.asarray(sigmoid(linear), dtype=np.float64), 0
        n_clip = int(np.count_nonzero((linear < 0.0) | (linear > 1.0)))
        return np.asarray(np.clip(linear, 0.0, 1.0), dtype=np.float64), n_clip


def _fit_l2_logistic(
    x_std: NDArray[np.float64],
    y: NDArray[np.float64],
    alpha: float,
    *,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> tuple[NDArray[np.float64], float]:
    """Fit L2-regularized binary logistic regression via damped Newton-Raphson."""
    n_samples, n_features = x_std.shape
    design = np.column_stack([x_std, np.ones(n_samples, dtype=np.float64)])
    p_bar = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
    theta = np.zeros(n_features + 1, dtype=np.float64)
    theta[-1] = math.log(p_bar / (1.0 - p_bar))

    reg_diag = np.full(n_features + 1, alpha, dtype=np.float64)
    reg_diag[-1] = 0.0
    reg = np.diag(reg_diag)

    def _objective(params: NDArray[np.float64]) -> float:
        z = design @ params
        nll = np.sum(np.logaddexp(0.0, z) - y * z)
        return float(nll + 0.5 * alpha * np.dot(params[:-1], params[:-1]))

    for _ in range(max_iter):
        z = design @ theta
        p = sigmoid(z)
        w = np.clip(p * (1.0 - p), 1e-12, None)
        grad = design.T @ (p - y) + reg @ theta
        if float(np.max(np.abs(grad))) < tol:
            break
        hess = (design.T * w) @ design + reg + np.eye(n_features + 1, dtype=np.float64) * 1e-12
        try:
            delta = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        cur_loss = _objective(theta)
        step = 1.0
        while step >= 1e-6:
            cand = theta - step * delta
            if _objective(cand) <= cur_loss + 1e-12:
                theta = cand
                break
            step *= 0.5
        else:
            break
        if float(np.max(np.abs(step * delta))) < tol:
            break

    return theta[:-1].copy(), float(theta[-1])


def _fit_l2_ridge(
    x_std: NDArray[np.float64],
    y: NDArray[np.float64],
    alpha: float,
) -> tuple[NDArray[np.float64], float]:
    """Fit L2-regularized linear probability ridge model with unpenalized intercept."""
    n_samples, n_features = x_std.shape
    design = np.column_stack([x_std, np.ones(n_samples, dtype=np.float64)])
    reg_diag = np.full(n_features + 1, alpha, dtype=np.float64)
    reg_diag[-1] = 1e-8
    theta = np.linalg.solve(design.T @ design + np.diag(reg_diag), design.T @ y)
    return np.asarray(theta[:-1], dtype=np.float64).copy(), float(theta[-1])


def _fit_meta_model(
    oof_scores: NDArray[np.float64],
    y_train: NDArray[np.int64],
    *,
    kind: MetaLearner,
    alpha: float,
) -> _FittedMetaModel:
    """Fit training-fold-only median imputer, standardizer, and meta-learner."""
    raw = np.asarray(oof_scores, dtype=np.float64)
    yf = np.asarray(y_train, dtype=np.float64)
    n_cols = int(raw.shape[1])

    medians = np.zeros(n_cols, dtype=np.float64)
    for j in range(n_cols):
        col = raw[:, j]
        fin = np.isfinite(col)
        if np.any(fin):
            medians[j] = float(np.median(col[fin]))

    imputed = np.where(np.isfinite(raw), raw, medians)
    mu = np.mean(imputed, axis=0)
    sd = np.std(imputed, axis=0)
    keep = sd > _MIN_STD_TOL
    if not np.any(keep):
        p_bar = float(np.clip(np.mean(yf), 1e-6, 1.0 - 1e-6))
        intercept = math.log(p_bar / (1.0 - p_bar)) if kind == "logistic" else float(np.mean(yf))
        return _FittedMetaModel(
            kind=kind,
            medians=medians,
            means=np.empty(0, dtype=np.float64),
            stds=np.empty(0, dtype=np.float64),
            keep_mask=keep,
            weights=np.empty(0, dtype=np.float64),
            intercept=intercept,
        )

    mu_kept = mu[keep]
    sd_kept = sd[keep]
    x_std = (imputed[:, keep] - mu_kept) / sd_kept
    if kind == "logistic":
        weights, intercept = _fit_l2_logistic(x_std, yf, alpha)
    else:
        weights, intercept = _fit_l2_ridge(x_std, yf, alpha)

    return _FittedMetaModel(
        kind=kind,
        medians=medians,
        means=mu_kept,
        stds=sd_kept,
        keep_mask=keep,
        weights=weights,
        intercept=intercept,
    )


def _validate_feature_blocks(
    feature_blocks: Mapping[str, FeatureTable],
    baseline_block: str,
) -> tuple[tuple[str, ...], tuple[str, ...], list[str], list[str], dict[str, NDArray[np.float64]]]:
    """Validate aligned multi-block ``FeatureTable`` inputs preserving ``NaN`` missingness."""
    if not isinstance(cast(Any, feature_blocks), Mapping):
        raise InputError("feature_blocks must be a mapping from block name to FeatureTable.")
    if len(feature_blocks) < 2:
        raise InputError(
            "feature_blocks must contain at least 2 blocks (baseline plus >= 1 candidate)."
        )
    if type(baseline_block) is not str or not baseline_block.strip():
        raise InputError("baseline_block must be a non-empty string.")
    if baseline_block not in feature_blocks:
        raise InputError(f"baseline_block {baseline_block!r} must be present in feature_blocks.")

    ref_sample_ids: list[str] | None = None
    ref_patient_ids: list[str] | None = None
    block_values: dict[str, NDArray[np.float64]] = {}
    for name, table in feature_blocks.items():
        if type(name) is not str or not name.strip():
            raise InputError("All feature_blocks keys must be non-empty strings.")
        if not isinstance(cast(Any, table), FeatureTable):
            raise InputError(f"feature_blocks[{name!r}] must be a FeatureTable instance.")
        if table.n_samples < 1 or table.n_features < 1:
            raise InputError(f"feature_blocks[{name!r}] must be non-empty in samples and features.")
        s_ids = [s.strip() for s in table.sample_ids]
        p_ids = [p.strip() for p in table.patient_ids]
        if ref_sample_ids is None or ref_patient_ids is None:
            ref_sample_ids = s_ids
            ref_patient_ids = p_ids
        else:
            if s_ids != ref_sample_ids:
                raise ContractViolationError(
                    f"feature_blocks[{name!r}] sample_ids do not match aligned order."
                )
            if p_ids != ref_patient_ids:
                raise ContractViolationError(
                    f"feature_blocks[{name!r}] patient_ids do not match aligned order."
                )
        block_values[name] = np.asarray(table.values, dtype=np.float64)

    assert ref_sample_ids is not None
    assert ref_patient_ids is not None
    candidate_blocks = tuple(name for name in feature_blocks if name != baseline_block)
    all_blocks = (baseline_block, *candidate_blocks)
    return all_blocks, candidate_blocks, ref_sample_ids, ref_patient_ids, block_values


def _resolve_split_plan(
    split_plan: NestedSplitPlan | None,
    sample_ids: list[str],
    patient_ids: list[str],
    y: NDArray[np.int64],
    *,
    site_ids: Sequence[str] | NDArray[Any] | None,
    outer_strategy: Literal["leave_site_out", "group_kfold"],
    n_outer_splits: int,
    n_inner_splits: int,
    stratify: bool,
    seed: int,
) -> tuple[NestedSplitPlan, dict[str, int], dict[str, str]]:
    """Validate a caller ``NestedSplitPlan`` or build a deterministic pseudonymous one."""
    n_samples = len(sample_ids)
    sample_to_idx = {sid: idx for idx, sid in enumerate(sample_ids)}
    sample_to_pid = {sid: pid for sid, pid in zip(sample_ids, patient_ids, strict=True)}

    if split_plan is not None:
        if not isinstance(cast(Any, split_plan), NestedSplitPlan):
            raise ContractViolationError("split_plan must be a NestedSplitPlan instance.")
        seen_outer_test_cases: set[str] = set()
        seen_outer_test_patients: dict[str, str] = {}
        site_map: dict[str, str] = {}
        for fold in split_plan.folds:
            if not fold.outer_train or not fold.outer_test or not fold.inner_plan.folds:
                raise ContractViolationError(
                    f"NestedSplitFold {fold.fold_id!r} must have non-empty outer and inner splits."
                )
            for rec in (*fold.outer_train, *fold.outer_test):
                if rec.case_id not in sample_to_idx:
                    raise ContractViolationError(
                        f"split_plan references unknown case_id {rec.case_id!r}."
                    )
                if rec.patient_id.strip() != sample_to_pid[rec.case_id]:
                    raise ContractViolationError(
                        f"split_plan patient_id mismatch for case_id {rec.case_id!r}."
                    )
            for rec in fold.outer_test:
                if rec.case_id in seen_outer_test_cases:
                    raise ContractViolationError(
                        f"Duplicate outer_test case_id {rec.case_id!r} across outer folds."
                    )
                seen_outer_test_cases.add(rec.case_id)
                pid_norm = rec.patient_id.strip()
                prev_fold = seen_outer_test_patients.get(pid_norm)
                if prev_fold is not None and prev_fold != fold.fold_id:
                    raise ContractViolationError(
                        "split_plan assigns the same patient to outer_test of multiple outer folds."
                    )
                seen_outer_test_patients[pid_norm] = fold.fold_id
            if fold.held_out_site is not None:
                site_map[fold.held_out_site] = fold.held_out_site
        return split_plan, sample_to_idx, site_map

    if outer_strategy == "leave_site_out":
        if site_ids is None:
            raise InputError("site_ids is required when outer_strategy='leave_site_out'.")
        sites = _validate_nonempty_str_seq(site_ids, n_samples, "site_ids")
    elif site_ids is not None:
        sites = _validate_nonempty_str_seq(site_ids, n_samples, "site_ids")
    else:
        sites = None

    # Assign order-independent pseudonymous aliases so row permutations yield
    # identical digests and raw patient IDs never enter errors or plan JSON.
    sorted_sids = sorted(sample_ids)
    sid_to_alias = {sid: f"s{k}" for k, sid in enumerate(sorted_sids)}
    alias_to_idx = {sid_to_alias[sid]: sample_to_idx[sid] for sid in sorted_sids}
    sorted_pids = sorted(set(patient_ids))
    pid_to_alias = {pid: f"p{k}" for k, pid in enumerate(sorted_pids)}

    site_alias_to_name: dict[str, str] = {}
    site_to_alias: dict[str, str] = {}
    if sites is not None:
        for k, site_name in enumerate(sorted(set(sites))):
            alias = f"site{k}"
            site_to_alias[site_name] = alias
            site_alias_to_name[alias] = site_name

    records = [
        CaseRecord(
            case_id=sid_to_alias[sample_ids[i]],
            patient_id=pid_to_alias[patient_ids[i]],
            label=int(y[i]),
            site_id=site_to_alias[sites[i]] if sites is not None else None,
        )
        for i in range(n_samples)
    ]
    plan = nested_splits(
        records,
        outer_strategy=outer_strategy,
        n_outer_splits=n_outer_splits,
        n_inner_splits=n_inner_splits,
        stratify=stratify,
        seed=seed,
    )
    return plan, alias_to_idx, site_alias_to_name


def _wrap_auroc_comparison(
    model_a: str,
    model_b: str,
    diff: PairedAurocDiffResult,
) -> FusionComparisonRecord:
    """Convert :class:`PairedAurocDiffResult` to :class:`FusionComparisonRecord`."""
    return FusionComparisonRecord(
        model_a=model_a,
        model_b=model_b,
        metric_name="auroc",
        estimate_a=diff.auroc_a,
        estimate_b=diff.auroc_b,
        delta=diff.delta_auroc,
        ci_low=diff.ci_low,
        ci_high=diff.ci_high,
        two_sided_p_value=diff.two_sided_p_value,
        n_bootstrap=diff.n_bootstrap,
        n_valid_draws=diff.n_valid_draws,
        n_samples=diff.n_samples,
        n_clusters=diff.n_clusters,
        clustered=diff.clustered,
        ci_level=diff.ci_level,
        seed=diff.seed,
    )


def _wrap_brier_comparison(
    model_a: str,
    model_b: str,
    diff: PairedBrierDiffResult,
) -> FusionComparisonRecord:
    """Convert :class:`PairedBrierDiffResult` to :class:`FusionComparisonRecord`."""
    return FusionComparisonRecord(
        model_a=model_a,
        model_b=model_b,
        metric_name="brier_score",
        estimate_a=diff.brier_a,
        estimate_b=diff.brier_b,
        delta=diff.delta_brier,
        ci_low=diff.ci_low,
        ci_high=diff.ci_high,
        two_sided_p_value=diff.two_sided_p_value,
        n_bootstrap=diff.n_bootstrap,
        n_valid_draws=diff.n_valid_draws,
        n_samples=diff.n_samples,
        n_clusters=diff.n_clusters,
        clustered=diff.clustered,
        ci_level=diff.ci_level,
        seed=diff.seed,
    )


def _invoke_base_scorer(
    scorer: FitPredictFn,
    x_train: NDArray[np.float64],
    y_train: NDArray[np.int64],
    x_val: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Run base block scorer and return a sanitized 1D float64 vector (``NaN`` kept)."""
    raw = np.asarray(scorer(x_train, y_train, x_val), dtype=np.float64)
    if raw.ndim != 1 or raw.size != x_val.shape[0]:
        raise ContractViolationError(
            f"fit_predict_fn must return a 1D array of length {x_val.shape[0]}, "
            f"got shape {raw.shape}."
        )
    return np.where(np.isfinite(raw), raw, np.nan)


def _build_empty_model_metrics(
    arm_specs: list[tuple[str, FusionRole, tuple[str, ...]]],
) -> tuple[FusionModelMetrics, ...]:
    """Return all-``None`` model metrics when zero valid pooled evaluations exist."""
    return tuple(
        FusionModelMetrics(
            model_name=name,
            role=role,
            block_names=blocks,
            n_samples=0,
            n_positive=0,
            n_negative=0,
            auroc=None,
            auprc=None,
            brier_score=None,
            observed_rate=None,
            expected_rate=None,
            oe_ratio=None,
            calibration_intercept=None,
            calibration_slope=None,
            calibration_converged=False,
            fold_aurocs={},
        )
        for name, role, blocks in arm_specs
    )


def _compute_arm_metrics(
    model_name: str,
    role: FusionRole,
    blocks: tuple[str, ...],
    y_eval: NDArray[np.int64],
    p_eval: NDArray[np.float64],
    fold_row_indices: dict[str, NDArray[np.int64]],
    shared_mask: NDArray[np.bool_],
    y_all: NDArray[np.int64],
    oof_probs: NDArray[np.float64],
) -> FusionModelMetrics:
    """Compute pooled outer-test discrimination, Brier, calibration, and fold AUROCs."""
    n_samples = int(y_eval.size)
    n_pos = int(np.count_nonzero(y_eval == 1))
    n_neg = n_samples - n_pos
    obs_rate = float(np.mean(y_eval))
    exp_rate = float(np.mean(p_eval))
    oe_ratio = float(obs_rate / max(exp_rate, 1e-12))

    clipped = clip_probabilities(p_eval, eps=1e-6)
    logits = logit(clipped)
    citl = fit_calibration_intercept(y_eval, logits)
    _, slope, converged = fit_logistic_recalibration_2d(y_eval, logits)

    fold_aurocs: dict[str, float | None] = {}
    for fid, rows in fold_row_indices.items():
        keep = rows[shared_mask[rows]]
        if keep.size >= 2 and np.unique(y_all[keep]).size == 2:
            fold_aurocs[fid] = tie_aware_auroc(y_all[keep], oof_probs[keep])
        else:
            fold_aurocs[fid] = None

    return FusionModelMetrics(
        model_name=model_name,
        role=role,
        block_names=blocks,
        n_samples=n_samples,
        n_positive=n_pos,
        n_negative=n_neg,
        auroc=tie_aware_auroc(y_eval, p_eval),
        auprc=step_auprc(y_eval, p_eval),
        brier_score=brier_score(y_eval, p_eval),
        observed_rate=obs_rate,
        expected_rate=exp_rate,
        oe_ratio=oe_ratio,
        calibration_intercept=_opt_json_float(citl),
        calibration_slope=_opt_json_float(slope),
        calibration_converged=bool(converged),
        fold_aurocs=fold_aurocs,
    )


def evaluate_stacked_late_fusion(
    feature_blocks: Mapping[str, FeatureTable],
    y_true: Sequence[int] | Sequence[bool] | NDArray[Any],
    *,
    baseline_block: str,
    split_plan: NestedSplitPlan | None = None,
    site_ids: Sequence[str] | NDArray[Any] | None = None,
    outer_strategy: Literal["leave_site_out", "group_kfold"] = "leave_site_out",
    n_outer_splits: int = 5,
    n_inner_splits: int = 5,
    stratify: bool = False,
    fit_predict_fn: FitPredictFn | None = None,
    meta_learner: MetaLearner = "logistic",
    meta_alpha: float = 1.0,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> StackedFusionResult:
    """Evaluate leak-free stacked late fusion across aligned multi-block ``FeatureTable`` blocks.

    Inside each outer fold, every block's base scorer (defaulting to
    :func:`~pynumbra.analysis.signal_audit.default_balanced_ridge_scorer`) is
    trained strictly on inner-train splits to assemble out-of-fold (OOF) scores
    over ``outer_train``. Single-block calibrators and the multi-block
    regularized meta-learner (``"logistic"`` or ``"ridge"``) are fitted solely
    on those ``outer_train`` inner OOF scores using training-fold-only median
    imputation (all-``NaN`` -> ``0.0``) and z-score standardization (zero-variance
    columns with ``sd <= 1e-8`` dropped). Each base scorer is then refitted on
    full ``outer_train`` and applied to ``outer_test`` through the frozen
    calibrator/meta-learner.

    Pooled outer-test evaluation restricts ``baseline_only``, every
    ``candidate_only:<block>``, and ``stacked_fusion`` to the identical shared
    finite prediction mask, retaining single-class outer-test folds (e.g., small
    leave-site-out sites) for pooled metrics while reporting their per-fold
    AUROC as ``None``.

    Parameters
    ----------
    feature_blocks : Mapping[str, FeatureTable]
        At least two aligned non-empty :class:`~pynumbra.core.tabular.FeatureTable`
        blocks sharing identical ``sample_ids`` and ``patient_ids`` order.
        Explicit ``NaN`` entries are preserved; ``±inf`` values are rejected.
    y_true : array_like
        1D binary labels in ``{0, 1}`` (or ``bool``) aligned with table rows;
        both classes must be present.
    baseline_block : str
        Key in ``feature_blocks`` designating the reference baseline block.
    split_plan : NestedSplitPlan | None, optional
        Optional caller-supplied :class:`~pynumbra.core.splits.NestedSplitPlan`.
        Validated against ``sample_ids``, ``patient_ids``, and unique
        ``outer_test`` case/patient assignment. When ``None``, built
        deterministically via :func:`~pynumbra.core.splits.nested_splits` using
        pseudonymous aliases.
    site_ids : Sequence[str] | numpy.ndarray | None, optional
        1D non-empty site identifiers aligned with rows; required when
        ``split_plan is None`` and ``outer_strategy == "leave_site_out"``.
    outer_strategy : Literal["leave_site_out", "group_kfold"], optional
        Outer splitting strategy used when ``split_plan is None``.
        Defaults to ``"leave_site_out"``.
    n_outer_splits : int, optional
        Outer fold count (``>= 2``) for auto-built ``"group_kfold"`` plans.
        Defaults to ``5``.
    n_inner_splits : int, optional
        Inner patient-grouped fold count (``>= 2``) for auto-built plans.
        Defaults to ``5``.
    stratify : bool, optional
        Whether to stratify auto-built nested splits by label. Defaults to ``False``.
    fit_predict_fn : FitPredictFn | None, optional
        Optional ``(x_train, y_train, x_val) -> scores`` callable used to fit
        each block's base scorer. Defaults to
        :func:`~pynumbra.analysis.signal_audit.default_balanced_ridge_scorer`.
    meta_learner : Literal["logistic", "ridge"], optional
        Regularized meta-learner family: ``"logistic"`` (damped Newton-Raphson
        L2 logistic regression) or ``"ridge"`` (L2 ridge clipped to ``[0, 1]``).
        Defaults to ``"logistic"``.
    meta_alpha : float, optional
        Strictly positive L2 regularization weight for meta-learner and
        single-block calibrators. Defaults to ``1.0``.
    n_bootstrap : int, optional
        Number of paired patient-clustered bootstrap replicates (``>= 10``).
        Defaults to ``1000``.
    ci_level : float, optional
        Confidence interval level strictly in ``(0.0, 1.0)``. Defaults to ``0.95``.
    seed : int, optional
        Deterministic integer random seed for nested splits and bootstrap.
        Defaults to ``0``.

    Returns
    -------
    StackedFusionResult
        Pooled metrics, per-fold summaries, paired patient-clustered bootstrap
        ``delta_auroc`` and ``delta_brier`` comparisons, and non-PHI
        :class:`~pynumbra.core.findings.Finding` diagnostics.
    """
    all_blocks, candidate_blocks, sample_ids, patient_ids, block_values = _validate_feature_blocks(
        feature_blocks, baseline_block
    )
    n_total = len(sample_ids)
    y = _validate_binary_labels(y_true)
    if y.size != n_total:
        raise InputError(f"y_true length ({y.size}) must match table row count ({n_total}).")

    if type(meta_learner) is not str or meta_learner not in ("logistic", "ridge"):
        raise InputError(f"meta_learner must be 'logistic' or 'ridge', got {meta_learner!r}.")
    alpha_val = _validate_positive_real("meta_alpha", meta_alpha)
    n_boot = _validate_int_scalar("n_bootstrap", n_bootstrap, minimum=10)
    seed_int = _validate_int_scalar("seed", seed)
    if isinstance(ci_level, bool | np.bool_) or not isinstance(
        cast(Any, ci_level), int | float | np.integer | np.floating
    ):
        raise InputError(f"ci_level must be a finite scalar in (0.0, 1.0), got {ci_level!r}.")
    ci_val = float(ci_level)
    if not math.isfinite(ci_val) or not (0.0 < ci_val < 1.0):
        raise InputError(f"ci_level must be strictly in (0.0, 1.0), got {ci_level!r}.")
    if type(stratify) is not bool:
        raise InputError("stratify must be a boolean.")
    if outer_strategy not in ("leave_site_out", "group_kfold"):
        raise InputError(
            f"outer_strategy must be 'leave_site_out' or 'group_kfold', got {outer_strategy!r}."
        )
    if fit_predict_fn is None:
        scorer: FitPredictFn = default_balanced_ridge_scorer
    elif callable(fit_predict_fn):
        scorer = fit_predict_fn
    else:
        raise InputError("fit_predict_fn must be callable when provided.")

    plan, case_to_idx, site_alias_to_name = _resolve_split_plan(
        split_plan,
        sample_ids,
        patient_ids,
        y,
        site_ids=site_ids,
        outer_strategy=outer_strategy,
        n_outer_splits=n_outer_splits,
        n_inner_splits=n_inner_splits,
        stratify=stratify,
        seed=seed_int,
    )
    split_digest = plan.digest()

    baseline_arm = "baseline_only"
    stacked_arm = "stacked_fusion"
    arm_specs: list[tuple[str, FusionRole, tuple[str, ...]]] = [
        (baseline_arm, "baseline_only", (baseline_block,)),
        *((f"candidate_only:{cand}", "candidate_only", (cand,)) for cand in candidate_blocks),
        (stacked_arm, "stacked_fusion", all_blocks),
    ]
    block_to_arm: dict[str, str] = {baseline_block: baseline_arm}
    for cand in candidate_blocks:
        block_to_arm[cand] = f"candidate_only:{cand}"

    oof_probs: dict[str, NDArray[np.float64]] = {
        name: np.full(n_total, np.nan, dtype=np.float64) for name, _, _ in arm_specs
    }
    evaluated_mask = np.zeros(n_total, dtype=np.bool_)
    fold_row_indices: dict[str, NDArray[np.int64]] = {}
    fold_reports: list[FusionFoldSummary] = []
    findings: list[Finding] = []
    total_ridge_clipped = 0
    n_evaluated_folds = 0
    n_skipped_folds = 0

    for fold in plan.folds:
        site_label = (
            site_alias_to_name.get(fold.held_out_site, fold.held_out_site)
            if fold.held_out_site is not None
            else None
        )
        outer_train_idx = np.array(
            [case_to_idx[r.case_id] for r in fold.outer_train], dtype=np.int64
        )
        outer_test_idx = np.array([case_to_idx[r.case_id] for r in fold.outer_test], dtype=np.int64)
        y_outer_train = y[outer_train_idx]

        if np.unique(y_outer_train).size < 2:
            n_skipped_folds += 1
            findings.append(
                Finding(
                    code="fusion_degenerate_outer_fold",
                    severity="warning",
                    message=(
                        f"Outer fold {fold.fold_id!r} skipped: outer training split "
                        "contains fewer than 2 binary classes."
                    ),
                )
            )
            fold_reports.append(
                FusionFoldSummary(
                    fold_id=fold.fold_id,
                    held_out_site=site_label,
                    n_outer_train=int(outer_train_idx.size),
                    n_outer_test=int(outer_test_idx.size),
                    n_inner_folds_used=0,
                    status="skipped",
                    skip_reason="outer_train_single_class",
                    meta_coefficients={b: None for b in all_blocks},
                )
            )
            continue

        local_pos = {int(gidx): pos for pos, gidx in enumerate(outer_train_idx.tolist())}
        inner_oof: dict[str, NDArray[np.float64]] = {
            b: np.full(outer_train_idx.size, np.nan, dtype=np.float64) for b in all_blocks
        }
        inner_folds_used = 0
        for inner_fold in fold.inner_plan.folds:
            in_tr_idx = np.array([case_to_idx[r.case_id] for r in inner_fold.train], dtype=np.int64)
            in_va_idx = np.array([case_to_idx[r.case_id] for r in inner_fold.test], dtype=np.int64)
            y_in_tr = y[in_tr_idx]
            y_in_va = y[in_va_idx]
            if np.unique(y_in_tr).size < 2 or np.unique(y_in_va).size < 2:
                findings.append(
                    Finding(
                        code="fusion_degenerate_inner_fold",
                        severity="warning",
                        message=(
                            f"Inner fold {inner_fold.fold_id!r} in outer fold {fold.fold_id!r} "
                            "skipped: inner train or validation split has fewer than 2 classes."
                        ),
                    )
                )
                continue
            inner_folds_used += 1
            va_local = np.array(
                [local_pos[int(gidx)] for gidx in in_va_idx.tolist()], dtype=np.int64
            )
            for block in all_blocks:
                xb = block_values[block]
                inner_oof[block][va_local] = _invoke_base_scorer(
                    scorer, xb[in_tr_idx], y_in_tr, xb[in_va_idx]
                )

        oof_matrix = np.column_stack([inner_oof[b] for b in all_blocks])
        any_finite_row = np.any(np.isfinite(oof_matrix), axis=1)
        block_classes_ok = all(
            np.unique(y_outer_train[np.isfinite(inner_oof[b])]).size >= 2 for b in all_blocks
        )
        if (
            inner_folds_used == 0
            or not block_classes_ok
            or np.unique(y_outer_train[any_finite_row]).size < 2
        ):
            n_skipped_folds += 1
            findings.append(
                Finding(
                    code="fusion_degenerate_outer_fold",
                    severity="warning",
                    message=(
                        f"Outer fold {fold.fold_id!r} skipped: insufficient two-class "
                        "finite inner OOF scores to fit calibrators and meta-learner."
                    ),
                )
            )
            fold_reports.append(
                FusionFoldSummary(
                    fold_id=fold.fold_id,
                    held_out_site=site_label,
                    n_outer_train=int(outer_train_idx.size),
                    n_outer_test=int(outer_test_idx.size),
                    n_inner_folds_used=inner_folds_used,
                    status="skipped",
                    skip_reason="insufficient_inner_oof_classes",
                    meta_coefficients={b: None for b in all_blocks},
                )
            )
            continue

        # Fit single-block calibrators strictly on each block's finite inner OOF scores.
        calibrators: dict[str, _FittedMetaModel] = {}
        for block in all_blocks:
            fin_b = np.isfinite(inner_oof[block])
            calibrators[block] = _fit_meta_model(
                inner_oof[block][fin_b][:, None],
                y_outer_train[fin_b],
                kind=meta_learner,
                alpha=alpha_val,
            )

        # Fit multi-block meta-learner strictly on outer_train inner OOF scores.
        meta_model = _fit_meta_model(
            oof_matrix[any_finite_row],
            y_outer_train[any_finite_row],
            kind=meta_learner,
            alpha=alpha_val,
        )
        meta_coefs: dict[str, float | None] = {}
        kept_cursor = 0
        for col_idx, block in enumerate(all_blocks):
            if bool(meta_model.keep_mask[col_idx]):
                meta_coefs[block] = float(meta_model.weights[kept_cursor])
                kept_cursor += 1
            else:
                meta_coefs[block] = None

        # Refit base scorers on full outer_train and transform outer_test via frozen heads.
        raw_test: dict[str, NDArray[np.float64]] = {}
        for block in all_blocks:
            xb = block_values[block]
            raw_b = _invoke_base_scorer(
                scorer, xb[outer_train_idx], y_outer_train, xb[outer_test_idx]
            )
            raw_test[block] = raw_b
            fin_t = np.isfinite(raw_b)
            preds_b = np.full(outer_test_idx.size, np.nan, dtype=np.float64)
            if np.any(fin_t):
                cal_preds, n_clip = calibrators[block].predict(raw_b[fin_t][:, None])
                preds_b[fin_t] = cal_preds
                total_ridge_clipped += n_clip
            oof_probs[block_to_arm[block]][outer_test_idx] = preds_b

        test_matrix = np.column_stack([raw_test[b] for b in all_blocks])
        any_fin_test = np.any(np.isfinite(test_matrix), axis=1)
        stacked_preds = np.full(outer_test_idx.size, np.nan, dtype=np.float64)
        if np.any(any_fin_test):
            s_preds, n_clip = meta_model.predict(test_matrix[any_fin_test])
            stacked_preds[any_fin_test] = s_preds
            total_ridge_clipped += n_clip
        oof_probs[stacked_arm][outer_test_idx] = stacked_preds

        evaluated_mask[outer_test_idx] = True
        fold_row_indices[fold.fold_id] = outer_test_idx
        n_evaluated_folds += 1
        fold_reports.append(
            FusionFoldSummary(
                fold_id=fold.fold_id,
                held_out_site=site_label,
                n_outer_train=int(outer_train_idx.size),
                n_outer_test=int(outer_test_idx.size),
                n_inner_folds_used=inner_folds_used,
                status="evaluated",
                skip_reason=None,
                meta_coefficients=meta_coefs,
            )
        )

    if meta_learner == "ridge" and total_ridge_clipped > 0:
        findings.append(
            Finding(
                code="fusion_ridge_predictions_clipped",
                severity="info",
                message=(
                    f"Ridge meta-learner produced {total_ridge_clipped} outer-test prediction(s) "
                    "outside [0.0, 1.0] that were clipped to unit interval bounds."
                ),
            )
        )

    shared_mask = evaluated_mask.copy()
    for name, _, _ in arm_specs:
        shared_mask &= np.isfinite(oof_probs[name])

    y_eval = y[shared_mask]
    if n_evaluated_folds == 0 or y_eval.size < 2 or np.unique(y_eval).size < 2:
        findings.append(
            Finding(
                code="fusion_all_outer_folds_skipped",
                severity="warning",
                message=(
                    "No evaluable two-class pooled outer-test set remained across all arms; "
                    "pooled metrics and bootstrap comparisons are reported as null."
                ),
            )
        )
        return StackedFusionResult(
            baseline_block=baseline_block,
            candidate_blocks=candidate_blocks,
            outer_strategy=plan.outer_strategy,
            n_outer_splits=len(plan.folds),
            n_outer_folds_evaluated=n_evaluated_folds,
            n_outer_folds_skipped=n_skipped_folds,
            n_samples=int(y_eval.size),
            n_clusters=len({patient_ids[int(i)] for i in np.flatnonzero(shared_mask).tolist()}),
            meta_learner=meta_learner,
            meta_alpha=alpha_val,
            split_digest=split_digest,
            model_metrics=_build_empty_model_metrics(arm_specs),
            fold_reports=tuple(fold_reports),
            auroc_comparisons=(),
            brier_comparisons=(),
            findings=tuple(findings),
        )

    pids_eval = [patient_ids[int(i)] for i in np.flatnonzero(shared_mask).tolist()]
    n_clusters = len(set(pids_eval))
    model_metrics = tuple(
        _compute_arm_metrics(
            name,
            role,
            blocks,
            y_eval,
            oof_probs[name][shared_mask],
            fold_row_indices,
            shared_mask,
            y,
            oof_probs[name],
        )
        for name, role, blocks in arm_specs
    )

    p_base = oof_probs[baseline_arm][shared_mask]
    comparison_arms = [stacked_arm, *(f"candidate_only:{cand}" for cand in candidate_blocks)]
    auroc_comparisons: list[FusionComparisonRecord] = []
    brier_comparisons: list[FusionComparisonRecord] = []
    for arm_name in comparison_arms:
        p_arm = oof_probs[arm_name][shared_mask]
        a_diff = paired_bootstrap_auroc_diff(
            y_eval,
            p_arm,
            p_base,
            patient_ids=pids_eval,
            n_bootstrap=n_boot,
            ci_level=ci_val,
            seed=seed_int,
        )
        b_diff = paired_bootstrap_brier_diff(
            y_eval,
            p_arm,
            p_base,
            patient_ids=pids_eval,
            n_bootstrap=n_boot,
            ci_level=ci_val,
            seed=seed_int,
        )
        auroc_comparisons.append(_wrap_auroc_comparison(arm_name, baseline_arm, a_diff))
        brier_comparisons.append(_wrap_brier_comparison(arm_name, baseline_arm, b_diff))

    stacked_auroc_cmp = auroc_comparisons[0]
    if (
        stacked_auroc_cmp.ci_low is not None
        and stacked_auroc_cmp.ci_high is not None
        and math.isfinite(stacked_auroc_cmp.ci_low)
        and math.isfinite(stacked_auroc_cmp.ci_high)
    ):
        if stacked_auroc_cmp.ci_high < 0.0:
            findings.append(
                Finding(
                    code="fusion_auroc_degradation",
                    severity="warning",
                    message=(
                        "Stacked fusion degraded AUROC relative to baseline "
                        f"(delta={stacked_auroc_cmp.delta:+.3f}, "
                        f"CI=[{stacked_auroc_cmp.ci_low:+.3f}, {stacked_auroc_cmp.ci_high:+.3f}])."
                    ),
                )
            )
        elif stacked_auroc_cmp.ci_low <= 0.0 <= stacked_auroc_cmp.ci_high:
            findings.append(
                Finding(
                    code="fusion_no_significant_auroc_gain",
                    severity="info",
                    message=(
                        "Stacked fusion showed no statistically significant AUROC gain over "
                        f"baseline (delta={stacked_auroc_cmp.delta:+.3f}, "
                        f"CI=[{stacked_auroc_cmp.ci_low:+.3f}, {stacked_auroc_cmp.ci_high:+.3f}])."
                    ),
                )
            )

    stacked_brier_cmp = brier_comparisons[0]
    if stacked_brier_cmp.delta is not None and stacked_brier_cmp.delta > 0.0:
        excludes_zero = stacked_brier_cmp.ci_low is not None and stacked_brier_cmp.ci_low > 0.0
        ci_note = "CI excludes 0.0" if excludes_zero else "CI spans 0.0"
        findings.append(
            Finding(
                code="fusion_brier_degradation",
                severity="warning",
                message=(
                    "Stacked fusion increased Brier score relative to baseline "
                    f"(delta={stacked_brier_cmp.delta:+.4f}, {ci_note})."
                ),
            )
        )

    stacked_metrics = model_metrics[-1]
    drift_reasons: list[str] = []
    if stacked_metrics.oe_ratio is not None and not (
        _OE_LOW_BOUND <= stacked_metrics.oe_ratio <= _OE_HIGH_BOUND
    ):
        drift_reasons.append(
            f"O:E={stacked_metrics.oe_ratio:.3f} outside "
            f"[{_OE_LOW_BOUND:.2f}, {_OE_HIGH_BOUND:.2f}]"
        )
    if stacked_metrics.calibration_slope is not None and not (
        _SLOPE_LOW_BOUND <= stacked_metrics.calibration_slope <= _SLOPE_HIGH_BOUND
    ):
        drift_reasons.append(
            f"slope={stacked_metrics.calibration_slope:.3f} outside "
            f"[{_SLOPE_LOW_BOUND:.2f}, {_SLOPE_HIGH_BOUND:.2f}]"
        )
    if drift_reasons:
        findings.append(
            Finding(
                code="fusion_calibration_drift",
                severity="warning",
                message=(
                    "Stacked fusion exhibited outer-test calibration drift: "
                    + "; ".join(drift_reasons)
                    + "."
                ),
            )
        )

    return StackedFusionResult(
        baseline_block=baseline_block,
        candidate_blocks=candidate_blocks,
        outer_strategy=plan.outer_strategy,
        n_outer_splits=len(plan.folds),
        n_outer_folds_evaluated=n_evaluated_folds,
        n_outer_folds_skipped=n_skipped_folds,
        n_samples=int(y_eval.size),
        n_clusters=n_clusters,
        meta_learner=meta_learner,
        meta_alpha=alpha_val,
        split_digest=split_digest,
        model_metrics=model_metrics,
        fold_reports=tuple(fold_reports),
        auroc_comparisons=tuple(auroc_comparisons),
        brier_comparisons=tuple(brier_comparisons),
        findings=tuple(findings),
    )
