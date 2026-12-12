# SPDX-License-Identifier: Apache-2.0
"""Predictive uncertainty decomposition, probability calibration, and risk-coverage metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "CalibrationResult",
    "EnsembleUncertainty",
    "RiskCoverageResult",
    "calibration_metrics",
    "ensemble_uncertainty",
    "predictive_entropy",
    "risk_coverage_curve",
]


def _validate_probabilities(probabilities: Any, name: str = "probabilities") -> NDArray[np.float64]:
    arr = np.asarray(probabilities, dtype=np.float64)
    if arr.size == 0:
        raise ContractViolationError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ContractViolationError(f"{name} must contain only finite values.")
    if float(np.min(arr)) < -1e-6 or float(np.max(arr)) > 1.0 + 1e-6:
        raise ContractViolationError(
            f"{name} values must lie in [0, 1]; got [{float(np.min(arr))}, {float(np.max(arr))}]."
        )
    return arr


@dataclass(frozen=True, eq=False)
class EnsembleUncertainty:
    """Total predictive, aleatoric, and epistemic (mutual-information) uncertainty maps."""

    mean_probabilities: NDArray[np.float32]
    predictive_entropy: NDArray[np.float32]
    expected_entropy: NDArray[np.float32]
    mutual_information: NDArray[np.float32]
    probability_variance: NDArray[np.float32]
    n_members: int

    def __post_init__(self) -> None:
        """Freeze output uncertainty arrays as read-only float32 views."""
        for attr in (
            "mean_probabilities",
            "predictive_entropy",
            "expected_entropy",
            "mutual_information",
            "probability_variance",
        ):
            view = np.array(getattr(self, attr), dtype=np.float32, copy=True)
            view.flags.writeable = False
            object.__setattr__(self, attr, view)


@dataclass(frozen=True)
class CalibrationResult:
    """Binary probability calibration metrics (Brier score, ECE, MCE)."""

    brier_score: float
    expected_calibration_error: float
    max_calibration_error: float
    prevalence: float
    n_samples: int
    n_bins: int
    bin_counts: tuple[int, ...]
    bin_confidences: tuple[float | None, ...]
    bin_accuracies: tuple[float | None, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration summary to a JSON-compatible dictionary."""
        return {
            "brier_score": self.brier_score,
            "expected_calibration_error": self.expected_calibration_error,
            "max_calibration_error": self.max_calibration_error,
            "prevalence": self.prevalence,
            "n_samples": self.n_samples,
            "n_bins": self.n_bins,
            "bin_counts": list(self.bin_counts),
            "bin_confidences": list(self.bin_confidences),
            "bin_accuracies": list(self.bin_accuracies),
        }


@dataclass(frozen=True)
class RiskCoverageResult:
    """Selective prediction risk-coverage curve and summary AURC."""

    coverages: tuple[float, ...]
    risks: tuple[float, ...]
    aurc: float
    n_samples: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize risk-coverage curve cleanly."""
        return {
            "coverages": list(self.coverages),
            "risks": list(self.risks),
            "aurc": self.aurc,
            "n_samples": self.n_samples,
        }


def predictive_entropy(
    probabilities: Any,
    *,
    class_axis: int | None = 1,
    eps: float = 1e-12,
) -> NDArray[np.float32]:
    """Compute Shannon predictive entropy in nats.

    Parameters
    ----------
    probabilities : array_like
        Probability array bounded in ``[0, 1]``.
    class_axis : int | None, optional
        Axis indexing classes for categorical entropy. When ``None``, computes binary
        entropy ``-p*log(p) - (1-p)*log(1-p)``. Defaults to ``1``.
    eps : float, optional
        Numerical stability clamp inside logarithms. Defaults to ``1e-12``.
    """
    arr = _validate_probabilities(probabilities)
    p = np.clip(arr, eps, 1.0 - eps)
    if class_axis is None:
        entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
        return np.asarray(entropy, dtype=np.float32)

    entropy = -np.sum(p * np.log(p), axis=class_axis)
    return np.asarray(entropy, dtype=np.float32)


def ensemble_uncertainty(
    member_probabilities: Sequence[Any],
    *,
    class_axis: int | None = 1,
) -> EnsembleUncertainty:
    """Decompose ensemble predictive uncertainty into aleatoric and epistemic components.

    Uses the standard information-theoretic identity (BALD):
    ``mutual_information = H(E[p]) - E[H(p)]``.
    """
    if len(member_probabilities) < 2:
        raise ContractViolationError(
            f"ensemble_uncertainty requires >= 2 ensemble members, got {len(member_probabilities)}."
        )

    members = [
        _validate_probabilities(m, name=f"member_probabilities[{i}]")
        for i, m in enumerate(member_probabilities)
    ]
    first_shape = members[0].shape
    for idx, m in enumerate(members[1:], start=1):
        if m.shape != first_shape:
            raise InputError(
                f"Ensemble member {idx} shape {m.shape} does not match "
                f"member 0 shape {first_shape}."
            )

    stack = np.stack(members, axis=0)
    mean_probs = np.mean(stack, axis=0)
    total_ent = predictive_entropy(mean_probs, class_axis=class_axis).astype(np.float64)
    member_ents = np.stack(
        [predictive_entropy(m, class_axis=class_axis).astype(np.float64) for m in members],
        axis=0,
    )
    expected_ent = np.mean(member_ents, axis=0)
    mutual_info = np.maximum(0.0, total_ent - expected_ent)
    variance = np.var(stack, axis=0)

    return EnsembleUncertainty(
        mean_probabilities=np.asarray(mean_probs, dtype=np.float32),
        predictive_entropy=np.asarray(total_ent, dtype=np.float32),
        expected_entropy=np.asarray(expected_ent, dtype=np.float32),
        mutual_information=np.asarray(mutual_info, dtype=np.float32),
        probability_variance=np.asarray(variance, dtype=np.float32),
        n_members=len(members),
    )


def calibration_metrics(
    probabilities: Any,
    labels: Any,
    *,
    n_bins: int = 10,
) -> CalibrationResult:
    """Compute Brier score, Expected Calibration Error (ECE), and Max Calibration Error (MCE)."""
    if isinstance(n_bins, bool) or type(n_bins) is not int or n_bins < 1:
        raise ContractViolationError(f"n_bins must be a positive integer, got {n_bins!r}.")

    probs = _validate_probabilities(probabilities)
    lbls = np.asarray(labels, dtype=np.float64)
    if probs.ndim != 1 or lbls.ndim != 1 or probs.shape != lbls.shape:
        raise InputError(
            f"probabilities and labels must be 1D arrays of equal length; "
            f"got {probs.shape} and {lbls.shape}."
        )
    if not np.all((lbls == 0.0) | (lbls == 1.0)):
        raise ContractViolationError("calibration_metrics requires binary {0, 1} labels.")

    n_samples = int(probs.size)
    brier = float(np.mean((probs - lbls) ** 2))
    prevalence = float(np.mean(lbls))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_counts: list[int] = []
    bin_confs: list[float | None] = []
    bin_accs: list[float | None] = []
    ece = 0.0
    mce = 0.0

    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        in_bin = (probs >= lo) & (probs <= hi) if idx == 0 else (probs > lo) & (probs <= hi)
        cnt = int(np.count_nonzero(in_bin))
        bin_counts.append(cnt)
        if cnt == 0:
            bin_confs.append(None)
            bin_accs.append(None)
            continue
        conf = float(np.mean(probs[in_bin]))
        acc = float(np.mean(lbls[in_bin]))
        gap = abs(acc - conf)
        ece += (cnt / float(n_samples)) * gap
        mce = max(mce, gap)
        bin_confs.append(conf)
        bin_accs.append(acc)

    return CalibrationResult(
        brier_score=brier,
        expected_calibration_error=ece,
        max_calibration_error=mce,
        prevalence=prevalence,
        n_samples=n_samples,
        n_bins=n_bins,
        bin_counts=tuple(bin_counts),
        bin_confidences=tuple(bin_confs),
        bin_accuracies=tuple(bin_accs),
    )


def risk_coverage_curve(
    uncertainties: Any,
    errors: Any,
    *,
    coverages: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 1.0),
) -> RiskCoverageResult:
    """Compute selective risk across uncertainty-ordered coverage operating points and AURC."""
    unc = np.asarray(uncertainties, dtype=np.float64)
    err = np.asarray(errors, dtype=np.float64)
    if unc.ndim != 1 or err.ndim != 1 or unc.shape != err.shape or unc.size == 0:
        raise InputError(
            f"uncertainties and errors must be non-empty 1D arrays of equal length; "
            f"got {unc.shape} and {err.shape}."
        )
    if not np.all(np.isfinite(unc)) or not np.all(np.isfinite(err)):
        raise ContractViolationError("uncertainties and errors must be finite.")

    cov_list = tuple(float(c) for c in coverages)
    if not cov_list or any(not math.isfinite(c) or c <= 0.0 or c > 1.0 for c in cov_list):
        raise ContractViolationError("coverages must be non-empty floats in (0.0, 1.0].")

    order = np.argsort(unc, kind="mergesort")
    sorted_err = err[order]
    n_samples = int(sorted_err.size)
    cum_mean_err = np.cumsum(sorted_err) / np.arange(1, n_samples + 1, dtype=np.float64)
    full_cov = np.arange(1, n_samples + 1, dtype=np.float64) / float(n_samples)
    aurc = float(np.trapezoid(cum_mean_err, full_cov)) if n_samples > 1 else float(cum_mean_err[0])

    risks: list[float] = []
    for cov in cov_list:
        keep = max(1, min(n_samples, math.ceil(cov * n_samples)))
        risks.append(float(cum_mean_err[keep - 1]))

    return RiskCoverageResult(
        coverages=cov_list,
        risks=tuple(risks),
        aurc=aurc,
        n_samples=n_samples,
    )
