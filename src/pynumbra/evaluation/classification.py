# SPDX-License-Identifier: Apache-2.0
"""Analytical binary classification metrics with score-vs-probability separation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError, InputError

__all__ = ["ClassificationMetrics", "evaluate_classification"]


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


def _tie_aware_auroc(y: NDArray[np.int64], scores: NDArray[np.float64]) -> float:
    n_pos = int(np.count_nonzero(y == 1))
    n_neg = int(np.count_nonzero(y == 0))
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_y = y[order]

    ranks = np.empty(len(scores), dtype=np.float64)
    idx = 0
    n = len(sorted_scores)
    while idx < n:
        end = idx + 1
        while end < n and sorted_scores[end] == sorted_scores[idx]:
            end += 1
        avg_rank = 0.5 * ((idx + 1) + end)
        ranks[idx:end] = avg_rank
        idx = end

    pos_rank_sum = float(np.sum(ranks[sorted_y == 1]))
    mann_whitney_u = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return float(mann_whitney_u / (n_pos * n_neg))


def _step_auprc(y: NDArray[np.int64], scores: NDArray[np.float64]) -> float:
    n_pos = int(np.count_nonzero(y == 1))
    desc = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[desc]
    sorted_y = y[desc]

    tp_cum = np.cumsum(sorted_y == 1, dtype=np.float64)
    distinct_mask = np.r_[np.diff(sorted_scores) != 0.0, True]
    threshold_idx = np.nonzero(distinct_mask)[0]

    tps = tp_cum[threshold_idx]
    fps = (threshold_idx + 1).astype(np.float64) - tps
    precisions = tps / (tps + fps)
    recalls = tps / float(n_pos)

    recall_prev = np.r_[0.0, recalls[:-1]]
    return float(np.sum((recalls - recall_prev) * precisions))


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
    if type(threshold) is bool or not np.isfinite(threshold):
        raise ContractViolationError("threshold must be a finite scalar float.")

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
