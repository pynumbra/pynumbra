# SPDX-License-Identifier: Apache-2.0
"""Analytical binary classification metrics, ROC/PR curves, and bootstrap CIs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pynumbra.core._metrics import draw_bootstrap_indices, prepare_bootstrap_clusters
from pynumbra.core._metrics import step_auprc as _step_auprc
from pynumbra.core._metrics import tie_aware_auroc as _tie_aware_auroc
from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "ClassificationCI",
    "ClassificationCurves",
    "ClassificationMetrics",
    "bootstrap_classification_ci",
    "compute_classification_curves",
    "evaluate_classification",
]


@dataclass(frozen=True)
class ClassificationMetrics:
    """Binary classification metrics computed at an explicit operating threshold.

    Parameters
    ----------
    n_samples : int
        Total number of evaluated cases.
    n_positive : int
        Count of reference positive cases (``y_true == 1``).
    n_negative : int
        Count of reference negative cases (``y_true == 0``).
    prevalence : float
        Fraction of positive cases (``n_positive / n_samples``).
    threshold : float
        Decision threshold applied to ``y_score >= threshold``.
    probabilities_calibrated : bool
        Whether the caller attested that ``y_score`` represents calibrated
        probabilities rather than uncalibrated scores or logits.
    tp, fp, tn, fn : int
        Confusion matrix counts at ``threshold``.
    auroc : float | None
        Tie-aware Area Under the ROC Curve, or ``None`` if only one class is present.
    auprc : float | None
        Step-function Average Precision (Area Under Precision-Recall Curve), or
        ``None`` if only one class is present.
    sensitivity, specificity, ppv, npv, f1, balanced_accuracy : float | None
        Thresholded operating-point metrics, or ``None`` when the relevant
        denominator is zero.
    findings : tuple[Finding, ...]
        Diagnostic findings (e.g., single-class warning or uncalibrated-score notice).
    """

    n_samples: int
    n_positive: int
    n_negative: int
    prevalence: float
    threshold: float
    probabilities_calibrated: bool
    tp: int
    fp: int
    tn: int
    fn: int
    auroc: float | None
    auprc: float | None
    sensitivity: float | None
    specificity: float | None
    ppv: float | None
    npv: float | None
    f1: float | None
    balanced_accuracy: float | None
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-compatible dictionary."""
        return {
            "n_samples": self.n_samples,
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "prevalence": self.prevalence,
            "threshold": self.threshold,
            "probabilities_calibrated": self.probabilities_calibrated,
            "confusion_matrix": {
                "tp": self.tp,
                "fp": self.fp,
                "tn": self.tn,
                "fn": self.fn,
            },
            "auroc": self.auroc,
            "auprc": self.auprc,
            "sensitivity": self.sensitivity,
            "specificity": self.specificity,
            "ppv": self.ppv,
            "npv": self.npv,
            "f1": self.f1,
            "balanced_accuracy": self.balanced_accuracy,
            "findings": [f.to_dict() for f in self.findings],
        }


def _safe_ratio(num: int, den: int) -> float | None:
    return None if den == 0 else float(num / den)


def _validate_real_scalar(name: str, value: Any) -> float:
    """Validate that ``value`` is a finite real numeric scalar (rejecting bools/complex)."""
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise ContractViolationError(f"{name} must be a finite real scalar, got {value!r}.")
    fval = float(value.item() if isinstance(value, np.generic) else value)
    if not math.isfinite(fval):
        raise ContractViolationError(f"{name} must be a finite real scalar, got {value!r}.")
    return fval


def _validate_binary_inputs(
    y_true: Sequence[int] | Sequence[bool] | NDArray[Any],
    y_score: Sequence[float] | NDArray[Any],
    *,
    threshold: float | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Validate 1D binary reference labels, finite numeric scores, and optional threshold."""
    y_raw = np.asarray(y_true)
    s_raw = np.asarray(y_score)
    if y_raw.ndim != 1 or s_raw.ndim != 1:
        raise ContractViolationError("y_true and y_score must both be 1D arrays.")
    if y_raw.size == 0 or y_raw.size != s_raw.size:
        raise InputError(
            f"y_true and y_score must be non-empty and equal length; "
            f"got {y_raw.size} and {s_raw.size}."
        )
    if np.issubdtype(s_raw.dtype, np.bool_):
        raise ContractViolationError("y_score must contain numeric scores, not booleans.")
    try:
        scores = np.asarray(s_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(f"y_score must be numeric: {exc}") from exc

    if not np.all(np.isfinite(scores)):
        raise InputError("y_score must contain only finite numbers.")
    if threshold is not None:
        _validate_real_scalar("threshold", threshold)

    if np.issubdtype(y_raw.dtype, np.bool_):
        y = y_raw.astype(np.int64)
    else:
        try:
            y_float = np.asarray(y_raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ContractViolationError(f"y_true must be binary numeric or bool: {exc}") from exc
        if not np.all(np.isfinite(y_float)) or not np.all((y_float == 0.0) | (y_float == 1.0)):
            raise InputError("y_true must contain only binary values {0, 1}.")
        y = y_float.astype(np.int64)
    return y, scores


@dataclass(frozen=True)
class ClassificationCurves:
    """Tie-aware ROC and Precision-Recall curves with operating-threshold coordinates.

    Parameters
    ----------
    n_samples : int
        Total number of evaluated samples.
    n_positive : int
        Count of positive reference samples (``y_true == 1``).
    n_negative : int
        Count of negative reference samples (``y_true == 0``).
    prevalence : float
        Positive class prevalence (``n_positive / n_samples``).
    threshold : float
        Operating threshold applied to ``y_score >= threshold``.
    auroc : float | None
        Tie-aware Area Under the ROC Curve, or ``None`` for single-class cohorts.
    auprc : float | None
        Step-function Average Precision (Area Under PR Curve), or ``None`` for
        single-class cohorts.
    fpr : numpy.ndarray
        1D array of false positive rates (unitless, ``[0, 1]``) ordered from
        ``(0, 0)`` to ``(1, 1)``. Empty for single-class cohorts.
    tpr : numpy.ndarray
        1D array of true positive rates (unitless, ``[0, 1]``) aligned with ``fpr``.
        Empty for single-class cohorts.
    roc_thresholds : numpy.ndarray
        1D array of descending decision thresholds aligned with ``fpr`` and ``tpr``.
        Entry ``0`` is ``np.inf`` representing predicting zero positives (serialized
        as ``None`` in ``to_dict()`` to preserve strict RFC 8259 JSON).
    precision : numpy.ndarray
        1D array of precision values (unitless, ``[0, 1]``) anchored with ``1.0``
        at ``recall = 0.0``. Empty for single-class cohorts.
    recall : numpy.ndarray
        1D array of recall values (unitless, ``[0, 1]``) monotonically
        non-decreasing from ``0.0`` to ``1.0``. Empty for single-class cohorts.
    pr_thresholds : numpy.ndarray
        1D array of descending distinct score thresholds corresponding to
        ``precision[1:]`` and ``recall[1:]``. Empty for single-class cohorts.
    operating_fpr : float | None
        False positive rate at ``threshold`` (``FP / (FP + TN)``), or ``None`` when undefined.
    operating_tpr : float | None
        True positive rate (sensitivity) at ``threshold`` (``TP / (TP + FN)``).
    operating_precision : float | None
        Precision (PPV) at ``threshold`` (``TP / (TP + FP)``).
    operating_recall : float | None
        Recall (sensitivity) at ``threshold`` (``TP / (TP + FN)``).
    findings : tuple[Finding, ...]
        Diagnostic findings (e.g., ``single_class_cohort`` when only one class exists).
    """

    n_samples: int
    n_positive: int
    n_negative: int
    prevalence: float
    threshold: float
    auroc: float | None
    auprc: float | None
    fpr: NDArray[np.float64]
    tpr: NDArray[np.float64]
    roc_thresholds: NDArray[np.float64]
    precision: NDArray[np.float64]
    recall: NDArray[np.float64]
    pr_thresholds: NDArray[np.float64]
    operating_fpr: float | None
    operating_tpr: float | None
    operating_precision: float | None
    operating_recall: float | None
    findings: tuple[Finding, ...] = ()

    def __post_init__(self) -> None:
        """Copy and freeze all internal NumPy curve arrays."""
        for attr in ("fpr", "tpr", "roc_thresholds", "precision", "recall", "pr_thresholds"):
            arr = np.array(getattr(self, attr), dtype=np.float64, copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, attr, arr)

    def to_dict(self) -> dict[str, Any]:
        """Serialize ROC/PR curves to a strict JSON-compatible dictionary."""
        return {
            "n_samples": self.n_samples,
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "prevalence": self.prevalence,
            "threshold": self.threshold,
            "auroc": self.auroc,
            "auprc": self.auprc,
            "fpr": self.fpr.tolist(),
            "tpr": self.tpr.tolist(),
            "roc_thresholds": [
                None if not np.isfinite(val) else float(val) for val in self.roc_thresholds
            ],
            "precision": self.precision.tolist(),
            "recall": self.recall.tolist(),
            "pr_thresholds": self.pr_thresholds.tolist(),
            "operating_fpr": self.operating_fpr,
            "operating_tpr": self.operating_tpr,
            "operating_precision": self.operating_precision,
            "operating_recall": self.operating_recall,
            "findings": [f.to_dict() for f in self.findings],
        }


def compute_classification_curves(
    y_true: Sequence[int] | Sequence[bool] | NDArray[Any],
    y_score: Sequence[float] | NDArray[Any],
    *,
    threshold: float = 0.5,
) -> ClassificationCurves:
    """Compute exact tie-aware ROC and Precision-Recall curves in pure NumPy.

    Parameters
    ----------
    y_true : array_like
        1D binary reference labels (``0``/``1`` or ``False``/``True``).
    y_score : array_like
        1D finite scalar scores or probabilities aligned with ``y_true``.
    threshold : float, optional
        Fixed operating threshold predicting positive when ``y_score >= threshold``.

    Returns
    -------
    ClassificationCurves
        Tie-aware ROC/PR curve coordinates, summary areas, operating-point
        markers, and diagnostic findings. Single-class cohorts return empty
        curve arrays and an explicit ``single_class_cohort`` finding rather
        than fabricated curves.
    """
    y, scores = _validate_binary_inputs(y_true, y_score, threshold=threshold)
    n_samples = int(y.size)
    n_pos = int(np.count_nonzero(y == 1))
    n_neg = n_samples - n_pos
    prevalence = float(n_pos / n_samples)
    thr = float(threshold)

    y_pred = scores >= thr
    y_pos = y == 1
    tp = int(np.count_nonzero(y_pred & y_pos))
    fp = int(np.count_nonzero(y_pred & ~y_pos))
    tn = int(np.count_nonzero(~y_pred & ~y_pos))
    fn = int(np.count_nonzero(~y_pred & y_pos))

    op_fpr = _safe_ratio(fp, fp + tn)
    op_tpr = _safe_ratio(tp, tp + fn)
    op_prec = _safe_ratio(tp, tp + fp)
    op_rec = op_tpr

    if n_pos == 0 or n_neg == 0:
        empty = np.empty(0, dtype=np.float64)
        return ClassificationCurves(
            n_samples=n_samples,
            n_positive=n_pos,
            n_negative=n_neg,
            prevalence=prevalence,
            threshold=thr,
            auroc=None,
            auprc=None,
            fpr=empty,
            tpr=empty,
            roc_thresholds=empty,
            precision=empty,
            recall=empty,
            pr_thresholds=empty,
            operating_fpr=op_fpr,
            operating_tpr=op_tpr,
            operating_precision=op_prec,
            operating_recall=op_rec,
            findings=(
                Finding(
                    code="single_class_cohort",
                    message=(
                        "Only one reference class is present; ROC and PR curves are undefined."
                    ),
                    severity="warning",
                ),
            ),
        )

    desc = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[desc]
    sorted_y = y[desc]
    tp_cum = np.cumsum(sorted_y == 1, dtype=np.float64)
    distinct_mask = np.r_[np.diff(sorted_scores) != 0.0, True]
    threshold_idx = np.nonzero(distinct_mask)[0]

    tps = tp_cum[threshold_idx]
    fps = (threshold_idx + 1).astype(np.float64) - tps
    step_thresholds = sorted_scores[threshold_idx]

    fpr = np.r_[0.0, fps / float(n_neg)]
    tpr = np.r_[0.0, tps / float(n_pos)]
    roc_thresholds = np.r_[np.inf, step_thresholds]

    prec_step = tps / (tps + fps)
    rec_step = tps / float(n_pos)
    precision = np.r_[1.0, prec_step]
    recall = np.r_[0.0, rec_step]

    auroc = _tie_aware_auroc(y, scores)
    auprc = _step_auprc(y, scores)

    return ClassificationCurves(
        n_samples=n_samples,
        n_positive=n_pos,
        n_negative=n_neg,
        prevalence=prevalence,
        threshold=thr,
        auroc=auroc,
        auprc=auprc,
        fpr=fpr,
        tpr=tpr,
        roc_thresholds=roc_thresholds,
        precision=precision,
        recall=recall,
        pr_thresholds=step_thresholds,
        operating_fpr=op_fpr,
        operating_tpr=op_tpr,
        operating_precision=op_prec,
        operating_recall=op_rec,
    )


@dataclass(frozen=True)
class ClassificationCI:
    """Deterministic stratified bootstrap confidence intervals for AUROC and AUPRC."""

    n_samples: int
    n_positive: int
    n_negative: int
    n_bootstrap: int
    ci_level: float
    seed: int
    auroc: float | None
    auroc_ci_low: float | None
    auroc_ci_high: float | None
    auprc: float | None
    auprc_ci_low: float | None
    auprc_ci_high: float | None
    findings: tuple[Finding, ...] = ()
    n_clusters: int | None = None
    clustered: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize bootstrap confidence intervals to a strict JSON dictionary."""
        return {
            "n_samples": self.n_samples,
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "n_bootstrap": self.n_bootstrap,
            "ci_level": self.ci_level,
            "seed": self.seed,
            "auroc": self.auroc,
            "auroc_ci_low": self.auroc_ci_low,
            "auroc_ci_high": self.auroc_ci_high,
            "auprc": self.auprc,
            "auprc_ci_low": self.auprc_ci_low,
            "auprc_ci_high": self.auprc_ci_high,
            "findings": [f.to_dict() for f in self.findings],
            "n_clusters": self.n_clusters,
            "clustered": self.clustered,
        }


def bootstrap_classification_ci(
    y_true: Sequence[int] | Sequence[bool] | NDArray[Any],
    y_score: Sequence[float] | NDArray[Any],
    *,
    patient_ids: Sequence[str] | NDArray[Any] | None = None,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> ClassificationCI:
    """Compute deterministic bootstrap percentile CIs for AUROC and AUPRC.

    When ``patient_ids`` is ``None`` (default), uses stratified row-level
    resampling that preserves exact positive/negative class counts in every
    replicate. When ``patient_ids`` is supplied, resamples at the patient
    cluster level using :func:`pynumbra.core._metrics._prepare_bootstrap_clusters`
    and :func:`pynumbra.core._metrics._draw_bootstrap_indices` so repeated
    scans/lesions per patient are resampled together; single-class draws are
    skipped.

    Parameters
    ----------
    y_true : array_like
        1D binary reference labels (``0``/``1`` or ``False``/``True``).
    y_score : array_like
        1D finite scalar scores or probabilities aligned with ``y_true``.
    patient_ids : Sequence[str] | numpy.ndarray | None, optional
        Optional 1D non-empty pseudonymous patient identifiers aligned with
        ``y_true`` for patient-clustered bootstrap resampling. When ``None``,
        falls back to stratified row-level resampling (backward-compatible).
    n_bootstrap : int, optional
        Number of bootstrap replicates (``>= 10``, default ``1000``).
    ci_level : float, optional
        Two-sided confidence level strictly in ``(0, 1)`` (default ``0.95``).
    seed : int, optional
        Deterministic PRNG seed (default ``0``).

    Returns
    -------
    ClassificationCI
        Point estimates and percentile bootstrap interval bounds for AUROC and AUPRC.
    """
    y, scores = _validate_binary_inputs(y_true, y_score)
    if type(n_bootstrap) is not int or n_bootstrap < 10:
        raise ContractViolationError(f"n_bootstrap must be an integer >= 10, got {n_bootstrap!r}.")
    ci_val = _validate_real_scalar("ci_level", ci_level)
    if not (0.0 < ci_val < 1.0):
        raise ContractViolationError(f"ci_level must lie strictly in (0, 1), got {ci_level!r}.")
    if type(seed) is not int:
        raise ContractViolationError(f"seed must be an integer, got {seed!r}.")

    n_samples = int(y.size)
    cluster_indices, n_clusters, clustered = prepare_bootstrap_clusters(n_samples, patient_ids)
    pos_idx = np.nonzero(y == 1)[0]
    neg_idx = np.nonzero(y == 0)[0]
    n_pos = int(pos_idx.size)
    n_neg = int(neg_idx.size)

    if n_pos == 0 or n_neg == 0:
        return ClassificationCI(
            n_samples=n_samples,
            n_positive=n_pos,
            n_negative=n_neg,
            n_bootstrap=n_bootstrap,
            ci_level=float(ci_level),
            seed=seed,
            auroc=None,
            auroc_ci_low=None,
            auroc_ci_high=None,
            auprc=None,
            auprc_ci_low=None,
            auprc_ci_high=None,
            findings=(
                Finding(
                    code="single_class_cohort",
                    message=(
                        "Only one reference class is present; bootstrap AUROC/AUPRC CIs "
                        "are undefined."
                    ),
                    severity="warning",
                ),
            ),
            n_clusters=n_clusters if clustered else None,
            clustered=clustered,
        )

    point_auroc = _tie_aware_auroc(y, scores)
    point_auprc = _step_auprc(y, scores)
    alpha = 1.0 - ci_val
    low_pct = 100.0 * (alpha / 2.0)
    high_pct = 100.0 * (1.0 - alpha / 2.0)
    rng = np.random.default_rng(seed)

    if clustered:
        auroc_draws: list[float] = []
        auprc_draws: list[float] = []
        for _ in range(n_bootstrap):
            idx = draw_bootstrap_indices(rng, cluster_indices, n_clusters, True)
            yb = y[idx]
            n_p = int(np.count_nonzero(yb == 1))
            if n_p == 0 or n_p == yb.size:
                continue
            sb = scores[idx]
            auroc_draws.append(_tie_aware_auroc(yb, sb))
            auprc_draws.append(_step_auprc(yb, sb))
        if not auroc_draws:
            return ClassificationCI(
                n_samples=n_samples,
                n_positive=n_pos,
                n_negative=n_neg,
                n_bootstrap=n_bootstrap,
                ci_level=ci_val,
                seed=seed,
                auroc=point_auroc,
                auroc_ci_low=None,
                auroc_ci_high=None,
                auprc=point_auprc,
                auprc_ci_low=None,
                auprc_ci_high=None,
                findings=(
                    Finding(
                        code="degenerate_bootstrap_draws",
                        message=(
                            "No patient-clustered bootstrap replicate contained both classes; "
                            "confidence intervals are undefined."
                        ),
                        severity="warning",
                    ),
                ),
                n_clusters=n_clusters,
                clustered=True,
            )
        return ClassificationCI(
            n_samples=n_samples,
            n_positive=n_pos,
            n_negative=n_neg,
            n_bootstrap=n_bootstrap,
            ci_level=ci_val,
            seed=seed,
            auroc=point_auroc,
            auroc_ci_low=float(np.percentile(auroc_draws, low_pct)),
            auroc_ci_high=float(np.percentile(auroc_draws, high_pct)),
            auprc=point_auprc,
            auprc_ci_low=float(np.percentile(auprc_draws, low_pct)),
            auprc_ci_high=float(np.percentile(auprc_draws, high_pct)),
            n_clusters=n_clusters,
            clustered=True,
        )

    pos_scores = scores[pos_idx]
    neg_scores = scores[neg_idx]
    boot_y = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])

    boot_aurocs = np.empty(n_bootstrap, dtype=np.float64)
    boot_auprcs = np.empty(n_bootstrap, dtype=np.float64)
    for b_idx in range(n_bootstrap):
        p_draw = pos_scores[rng.integers(0, n_pos, size=n_pos)]
        n_draw = neg_scores[rng.integers(0, n_neg, size=n_neg)]
        boot_scores = np.concatenate([p_draw, n_draw])
        boot_aurocs[b_idx] = _tie_aware_auroc(boot_y, boot_scores)
        boot_auprcs[b_idx] = _step_auprc(boot_y, boot_scores)

    return ClassificationCI(
        n_samples=n_samples,
        n_positive=n_pos,
        n_negative=n_neg,
        n_bootstrap=n_bootstrap,
        ci_level=ci_val,
        seed=seed,
        auroc=point_auroc,
        auroc_ci_low=float(np.percentile(boot_aurocs, low_pct)),
        auroc_ci_high=float(np.percentile(boot_aurocs, high_pct)),
        auprc=point_auprc,
        auprc_ci_low=float(np.percentile(boot_auprcs, low_pct)),
        auprc_ci_high=float(np.percentile(boot_auprcs, high_pct)),
        n_clusters=None,
        clustered=False,
    )


def evaluate_classification(
    y_true: Sequence[int] | Sequence[bool] | NDArray[Any],
    y_score: Sequence[float] | NDArray[Any],
    *,
    threshold: float = 0.5,
    probabilities_calibrated: bool = False,
) -> ClassificationMetrics:
    """Compute binary classification discrimination and operating-point metrics.

    Parameters
    ----------
    y_true : array_like
        1D binary reference labels (``0``/``1`` or ``False``/``True``).
    y_score : array_like
        1D finite scalar scores or calibrated probabilities aligned with ``y_true``.
    threshold : float, optional
        Fixed operating threshold predicting positive when ``y_score >= threshold``.
    probabilities_calibrated : bool, optional
        Explicit flag recording whether ``y_score`` values are calibrated
        probabilities rather than logits or uncalibrated risk scores.

    Returns
    -------
    ClassificationMetrics
        AUROC, AUPRC, confusion matrix, sensitivity, specificity, PPV, NPV,
        F1, balanced accuracy, and diagnostic findings.
    """
    y, scores = _validate_binary_inputs(y_true, y_score, threshold=threshold)

    n_samples = int(y.size)
    n_pos = int(np.count_nonzero(y == 1))
    n_neg = n_samples - n_pos
    prevalence = float(n_pos / n_samples)

    y_pred = scores >= float(threshold)
    y_pos = y == 1
    tp = int(np.count_nonzero(y_pred & y_pos))
    fp = int(np.count_nonzero(y_pred & ~y_pos))
    tn = int(np.count_nonzero(~y_pred & ~y_pos))
    fn = int(np.count_nonzero(~y_pred & y_pos))

    findings: list[Finding] = []
    if n_pos == 0 or n_neg == 0:
        auroc: float | None = None
        auprc: float | None = None
        findings.append(
            Finding(
                code="single_class_cohort",
                message=("Only one reference class is present; AUROC and AUPRC are undefined."),
                severity="warning",
            )
        )
    else:
        auroc = _tie_aware_auroc(y, scores)
        auprc = _step_auprc(y, scores)

    if not probabilities_calibrated:
        findings.append(
            Finding(
                code="uncalibrated_scores",
                message=(
                    "Scores were not marked as calibrated probabilities; verify calibration "
                    "separately before interpreting threshold probabilities clinically."
                ),
                severity="info",
            )
        )

    sensitivity = _safe_ratio(tp, tp + fn)
    specificity = _safe_ratio(tn, tn + fp)
    ppv = _safe_ratio(tp, tp + fp)
    npv = _safe_ratio(tn, tn + fn)
    f1 = _safe_ratio(2 * tp, 2 * tp + fp + fn)
    balanced_acc = (
        0.5 * (sensitivity + specificity)
        if sensitivity is not None and specificity is not None
        else None
    )

    return ClassificationMetrics(
        n_samples=n_samples,
        n_positive=n_pos,
        n_negative=n_neg,
        prevalence=prevalence,
        threshold=float(threshold),
        probabilities_calibrated=bool(probabilities_calibrated),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        auroc=auroc,
        auprc=auprc,
        sensitivity=sensitivity,
        specificity=specificity,
        ppv=ppv,
        npv=npv,
        f1=f1,
        balanced_accuracy=balanced_acc,
        findings=tuple(findings),
    )
