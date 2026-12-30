# SPDX-License-Identifier: Apache-2.0
"""Predictive uncertainty decomposition, probability calibration, and risk-coverage metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from pynumbra.core._metrics import (
    binary_predictive_entropy,
    clip_probabilities,
    compute_binned_calibration,
    fit_calibration_intercept,
    fit_logistic_recalibration_2d,
    fit_temperature_scaling,
    logit,
    sigmoid,
)
from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "CalibrationResult",
    "EnsembleUncertainty",
    "ProbabilityRecalibrator",
    "RecalibrationMethod",
    "RiskCoverageResult",
    "SelectiveClassificationPoint",
    "SelectiveClassificationResult",
    "calibration_metrics",
    "ensemble_uncertainty",
    "fit_probability_recalibrator",
    "predictive_entropy",
    "risk_coverage_curve",
    "selective_classification_curve",
]

RecalibrationMethod = Literal["intercept", "platt", "temperature"]


def _clean_json_float(value: float) -> float | None:
    """Convert non-finite floats to ``None`` for strict RFC-8259 JSON serialization."""
    return float(value) if math.isfinite(value) else None


def _validate_binary_labels_for_prob(
    labels: Any,
    expected_size: int,
    *,
    name: str = "labels",
) -> NDArray[np.int64]:
    raw = np.asarray(labels)
    if raw.ndim != 1 or raw.size != expected_size:
        raise InputError(
            f"{name} must be a 1D array of length {expected_size}; got shape {raw.shape}."
        )
    if np.issubdtype(raw.dtype, np.bool_):
        return raw.astype(np.int64)
    try:
        lbl_float = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{name} must be binary numeric or bool: {exc}") from exc
    if not np.all(np.isfinite(lbl_float)) or not np.all((lbl_float == 0.0) | (lbl_float == 1.0)):
        raise ContractViolationError(f"{name} must contain only binary {{0, 1}} values.")
    return lbl_float.astype(np.int64)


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
            arr = np.asarray(getattr(self, attr))
            if arr.dtype == np.dtype(np.float32):
                view = arr.view()
            else:
                view = np.array(arr, dtype=np.float32, copy=True)
            view.flags.writeable = False
            object.__setattr__(self, attr, view)


@dataclass(frozen=True)
class CalibrationResult:
    """TRIPOD+AI binary probability calibration metrics and reliability bins.

    Parameters
    ----------
    brier_score : float
        Mean squared error between predicted probabilities and binary outcomes.
    expected_calibration_error : float
        Sample-weighted mean absolute gap between bin confidence and accuracy.
    max_calibration_error : float
        Maximum absolute gap between bin confidence and accuracy across bins.
    prevalence : float
        Observed positive-class fraction (identical to ``observed_rate``).
    n_samples : int
        Number of evaluated cases.
    n_bins : int
        Number of equal-width probability bins used for ECE/MCE.
    bin_counts, bin_confidences, bin_accuracies : tuple
        Per-bin sample counts and mean predicted/observed values (``None`` for empty bins).
    observed_rate : float, optional
        Mean observed outcome rate ``mean(y)``. Defaults to ``0.0``.
    expected_rate : float, optional
        Mean predicted probability ``mean(p)``. Defaults to ``0.0``.
    oe_ratio : float, optional
        Observed-to-expected event ratio ``observed_rate / max(expected_rate, 1e-12)``.
        Defaults to ``1.0``.
    calibration_intercept : float, optional
        Calibration-in-the-large (CITL) intercept with fixed slope ``1.0``
        (``NaN`` for single-class cohorts; serialized as ``None`` in JSON).
    calibration_slope : float, optional
        Logistic recalibration slope on clipped model logits (``NaN`` for
        single-class or constant-logit cohorts; serialized as ``None`` in JSON).
    converged : bool, optional
        Whether 2D damped Newton-Raphson recalibration converged. Defaults to ``False``.
    findings : tuple[Finding, ...], optional
        Structured diagnostic warnings (``calibration_mean_drift``,
        ``calibration_slope_misaligned``). Defaults to ``()``.
    """

    brier_score: float
    expected_calibration_error: float
    max_calibration_error: float
    prevalence: float
    n_samples: int
    n_bins: int
    bin_counts: tuple[int, ...]
    bin_confidences: tuple[float | None, ...]
    bin_accuracies: tuple[float | None, ...]
    observed_rate: float = 0.0
    expected_rate: float = 0.0
    oe_ratio: float = 1.0
    calibration_intercept: float = float("nan")
    calibration_slope: float = float("nan")
    converged: bool = False
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration summary to a strict RFC-8259 JSON-safe dictionary."""
        return {
            "brier_score": _clean_json_float(self.brier_score),
            "expected_calibration_error": _clean_json_float(self.expected_calibration_error),
            "max_calibration_error": _clean_json_float(self.max_calibration_error),
            "prevalence": _clean_json_float(self.prevalence),
            "n_samples": self.n_samples,
            "n_bins": self.n_bins,
            "bin_counts": list(self.bin_counts),
            "bin_confidences": [
                _clean_json_float(v) if v is not None else None for v in self.bin_confidences
            ],
            "bin_accuracies": [
                _clean_json_float(v) if v is not None else None for v in self.bin_accuracies
            ],
            "observed_rate": _clean_json_float(self.observed_rate),
            "expected_rate": _clean_json_float(self.expected_rate),
            "oe_ratio": _clean_json_float(self.oe_ratio),
            "calibration_intercept": _clean_json_float(self.calibration_intercept),
            "calibration_slope": _clean_json_float(self.calibration_slope),
            "converged": self.converged,
            "findings": [finding.to_dict() for finding in self.findings],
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


def _chunk_entropy_float64(
    probs: NDArray[np.float64],
    *,
    class_axis: int | None,
    eps: float = 1e-12,
) -> NDArray[np.float64]:
    p = np.clip(probs, eps, 1.0 - eps)
    if class_axis is None:
        return np.asarray(-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)), dtype=np.float64)
    return np.asarray(-np.sum(p * np.log(p), axis=class_axis), dtype=np.float64)


def ensemble_uncertainty(
    member_probabilities: Sequence[Any],
    *,
    class_axis: int | None = 1,
) -> EnsembleUncertainty:
    """Decompose ensemble predictive uncertainty into aleatoric and epistemic components.

    Streams members using Welford's online mean/M2 variance accumulator and a
    running entropy sum over bounded spatial chunks so peak memory stays
    ``O(V)`` and independent of ensemble size ``M``.

    Uses the standard information-theoretic identity (BALD):
    ``mutual_information = H(E[p]) - E[H(p)]``.
    """
    n_members = len(member_probabilities)
    if n_members < 2:
        raise ContractViolationError(
            f"ensemble_uncertainty requires >= 2 ensemble members, got {n_members}."
        )

    members = [np.asarray(m) for m in member_probabilities]
    first_shape = members[0].shape
    if members[0].size == 0:
        raise ContractViolationError("member_probabilities[0] must not be empty.")
    for idx, m in enumerate(members[1:], start=1):
        if m.size == 0:
            raise ContractViolationError(f"member_probabilities[{idx}] must not be empty.")
        if m.shape != first_shape:
            raise InputError(
                f"Ensemble member {idx} shape {m.shape} does not match "
                f"member 0 shape {first_shape}."
            )

    ndim = len(first_shape)
    norm_axis: int | None = None
    if class_axis is not None:
        norm_axis = class_axis if class_axis >= 0 else ndim + class_axis
        if norm_axis < 0 or norm_axis >= ndim:
            raise InputError(
                f"class_axis={class_axis} is out of bounds for array with {ndim} dimensions."
            )
        ent_shape = first_shape[:norm_axis] + first_shape[norm_axis + 1 :]
    else:
        ent_shape = first_shape

    chunk_axis: int | None = None
    max_dim = 1
    for ax in range(ndim):
        if ax != norm_axis and first_shape[ax] > max_dim:
            max_dim = first_shape[ax]
            chunk_axis = ax

    mean_out = np.empty(first_shape, dtype=np.float32)
    var_out = np.empty(first_shape, dtype=np.float32)
    total_ent_out = np.empty(ent_shape, dtype=np.float32)
    expected_ent_out = np.empty(ent_shape, dtype=np.float32)
    mutual_info_out = np.empty(ent_shape, dtype=np.float32)

    target_chunk_elems = 262_144
    if chunk_axis is None:
        ranges = [(0, 1)]
        ent_chunk_axis: int | None = None
    else:
        slice_elems = max(1, int(members[0].size) // first_shape[chunk_axis])
        chunk_len = max(1, target_chunk_elems // slice_elems)
        dim_size = first_shape[chunk_axis]
        ranges = [(s, min(s + chunk_len, dim_size)) for s in range(0, dim_size, chunk_len)]
        if norm_axis is None:
            ent_chunk_axis = chunk_axis
        else:
            ent_chunk_axis = chunk_axis if chunk_axis < norm_axis else chunk_axis - 1

    for start, stop in ranges:
        if chunk_axis is None:
            sl: tuple[slice, ...] = ()
            esl: tuple[slice, ...] = ()
        else:
            sl_list = [slice(None)] * ndim
            sl_list[chunk_axis] = slice(start, stop)
            sl = tuple(sl_list)
            assert ent_chunk_axis is not None
            esl_list = [slice(None)] * len(ent_shape)
            esl_list[ent_chunk_axis] = slice(start, stop)
            esl = tuple(esl_list)

        mean_acc: NDArray[np.float64] | None = None
        m2_acc: NDArray[np.float64] | None = None
        ent_sum: NDArray[np.float64] | None = None

        for m_idx, member in enumerate(members, start=1):
            raw_chunk = member[sl] if sl else member
            chunk_val = _validate_probabilities(
                raw_chunk, name=f"member_probabilities[{m_idx - 1}]"
            )
            if mean_acc is None or m2_acc is None or ent_sum is None:
                mean_acc = chunk_val.copy()
                m2_acc = np.zeros_like(mean_acc)
                ent_sum = _chunk_entropy_float64(chunk_val, class_axis=norm_axis)
            else:
                delta = chunk_val - mean_acc
                mean_acc += delta / float(m_idx)
                m2_acc += delta * (chunk_val - mean_acc)
                ent_sum += _chunk_entropy_float64(chunk_val, class_axis=norm_axis)

        assert mean_acc is not None
        assert m2_acc is not None
        assert ent_sum is not None
        total_ent = _chunk_entropy_float64(mean_acc, class_axis=norm_axis)
        expected_ent = ent_sum / float(n_members)
        mutual_info = np.maximum(0.0, total_ent - expected_ent)
        variance = m2_acc / float(n_members)

        if sl:
            mean_out[sl] = mean_acc.astype(np.float32)
            var_out[sl] = variance.astype(np.float32)
        else:
            mean_out[...] = mean_acc.astype(np.float32)
            var_out[...] = variance.astype(np.float32)
        if esl:
            total_ent_out[esl] = total_ent.astype(np.float32)
            expected_ent_out[esl] = expected_ent.astype(np.float32)
            mutual_info_out[esl] = mutual_info.astype(np.float32)
        else:
            total_ent_out[...] = total_ent.astype(np.float32)
            expected_ent_out[...] = expected_ent.astype(np.float32)
            mutual_info_out[...] = mutual_info.astype(np.float32)

    return EnsembleUncertainty(
        mean_probabilities=mean_out,
        predictive_entropy=total_ent_out,
        expected_entropy=expected_ent_out,
        mutual_information=mutual_info_out,
        probability_variance=var_out,
        n_members=n_members,
    )


def calibration_metrics(
    probabilities: Any,
    labels: Any,
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> CalibrationResult:
    """Compute Brier score, ECE, MCE, and TRIPOD+AI O/E, intercept, and slope.

    Parameters
    ----------
    probabilities : array_like
        1D finite predicted probabilities in ``[0.0, 1.0]``.
    labels : array_like
        1D binary outcomes in ``{0, 1}`` aligned with ``probabilities``.
    n_bins : int, optional
        Number of equal-width probability bins (``>= 1``). Defaults to ``10``.
    eps : float, optional
        Symmetrical clipping bound in ``(0.0, 0.5)`` used before logit transformation.
        Defaults to ``1e-6``.

    Returns
    -------
    CalibrationResult
        Brier score, ECE, MCE, reliability bins, O/E ratio, CITL intercept,
        logistic calibration slope, convergence flag, and diagnostic findings.
    """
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

    clipped = clip_probabilities(probs, eps=eps)
    n_samples = int(probs.size)
    brier = float(np.mean((probs - lbls) ** 2))
    observed_rate = float(np.mean(lbls))
    expected_rate = float(np.mean(probs))
    oe_ratio = float(observed_rate / max(expected_rate, 1e-12))

    ece, mce, bin_counts, bin_confs, bin_accs = compute_binned_calibration(
        probs, lbls, n_bins=n_bins
    )

    y_int = lbls.astype(np.int64)
    eta = logit(clipped)
    citl = fit_calibration_intercept(y_int, eta)
    _intercept_2d, slope, converged = fit_logistic_recalibration_2d(y_int, eta)

    findings: list[Finding] = []
    if math.isfinite(oe_ratio) and (oe_ratio < 0.80 or oe_ratio > 1.25):
        findings.append(
            Finding(
                code="calibration_mean_drift",
                severity="warning",
                message=f"Observed/Expected ratio ({oe_ratio:.2f}) falls outside [0.80, 1.25].",
            )
        )
    if math.isfinite(slope) and (slope < 0.70 or slope > 1.30):
        findings.append(
            Finding(
                code="calibration_slope_misaligned",
                severity="warning",
                message=f"Calibration slope ({slope:.2f}) falls outside [0.70, 1.30].",
            )
        )

    return CalibrationResult(
        brier_score=brier,
        expected_calibration_error=ece,
        max_calibration_error=mce,
        prevalence=observed_rate,
        n_samples=n_samples,
        n_bins=n_bins,
        bin_counts=bin_counts,
        bin_confidences=bin_confs,
        bin_accuracies=bin_accs,
        observed_rate=observed_rate,
        expected_rate=expected_rate,
        oe_ratio=oe_ratio,
        calibration_intercept=citl,
        calibration_slope=slope,
        converged=converged,
        findings=tuple(findings),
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
    aurc = (
        float(np.sum(0.5 * (cum_mean_err[:-1] + cum_mean_err[1:]) * np.diff(full_cov)))
        if n_samples > 1
        else float(cum_mean_err[0])
    )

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


@dataclass(frozen=True, slots=True)
class ProbabilityRecalibrator:
    """Frozen post-hoc probability recalibrator fit strictly on a calibration split.

    Parameters
    ----------
    method : Literal["intercept", "platt", "temperature"]
        Recalibration parameterization.
    intercept : float
        Additive logit intercept (``0.0`` for temperature scaling).
    slope : float
        Multiplicative logit slope (``1.0`` for intercept-only; ``1 / T`` for temperature).
    temperature : float
        Positive temperature divisor (``1.0`` for intercept and Platt methods).
    n_fit_samples : int
        Number of calibration samples used during fitting.
    n_fit_positive : int
        Number of positive calibration samples used during fitting.
    eps : float, optional
        Symmetrical probability clipping bound strictly in ``(0.0, 0.5)``.
        Defaults to ``1e-6``.
    """

    method: RecalibrationMethod
    intercept: float
    slope: float
    temperature: float
    n_fit_samples: int
    n_fit_positive: int
    eps: float = 1e-6

    def __post_init__(self) -> None:
        """Validate recalibrator method and numerical invariants."""
        if self.method not in ("intercept", "platt", "temperature"):
            raise InputError(f"Unsupported recalibration method: {self.method!r}.")
        for attr in ("intercept", "slope", "temperature", "eps"):
            val = float(getattr(self, attr))
            if not math.isfinite(val):
                raise InputError(f"ProbabilityRecalibrator.{attr} must be finite, got {val!r}.")
        if self.temperature <= 0.0:
            raise InputError(f"temperature must be strictly positive, got {self.temperature!r}.")
        if not (0.0 < self.eps < 0.5):
            raise InputError(f"eps must lie strictly in (0.0, 0.5), got {self.eps!r}.")
        if self.n_fit_samples < 2:
            raise InputError(f"n_fit_samples must be >= 2, got {self.n_fit_samples!r}.")

    def transform(self, probabilities: Sequence[float] | NDArray[Any]) -> NDArray[np.float64]:
        """Apply frozen recalibration parameters to ``probabilities`` without refitting."""
        p = clip_probabilities(probabilities, eps=self.eps)
        eta = logit(p)
        if self.method == "intercept":
            return sigmoid(self.intercept + eta)
        if self.method == "platt":
            return sigmoid(self.intercept + self.slope * eta)
        return sigmoid(eta / self.temperature)

    def to_dict(self) -> dict[str, Any]:
        """Serialize recalibrator parameters to a strict JSON-safe dictionary."""
        return {
            "method": self.method,
            "intercept": self.intercept,
            "slope": self.slope,
            "temperature": self.temperature,
            "n_fit_samples": self.n_fit_samples,
            "n_fit_positive": self.n_fit_positive,
            "eps": self.eps,
        }


def fit_probability_recalibrator(
    probabilities: Sequence[float] | NDArray[Any],
    labels: Sequence[int] | Sequence[bool] | NDArray[Any],
    *,
    method: RecalibrationMethod = "intercept",
    eps: float = 1e-6,
) -> ProbabilityRecalibrator:
    """Fit a frozen post-hoc probability recalibrator on a calibration/validation split.

    Recalibrators **must** be fit strictly on a held-out calibration or validation
    subset and never on the final evaluation test set; fitting on evaluation labels
    leaks target prevalence and overstates post-recalibration reliability.

    Parameters
    ----------
    probabilities : array_like
        1D finite probabilities in ``[0.0, 1.0]`` from the calibration split.
    labels : array_like
        1D binary labels in ``{0, 1}`` with both classes present.
    method : Literal["intercept", "platt", "temperature"], optional
        Recalibration method. Defaults to ``"intercept"``.
    eps : float, optional
        Symmetrical probability clipping bound strictly in ``(0.0, 0.5)``.
        Defaults to ``1e-6``.

    Returns
    -------
    ProbabilityRecalibrator
        Frozen recalibrator ready to transform held-out evaluation probabilities.
    """
    if method not in ("intercept", "platt", "temperature"):
        raise InputError(f"Unsupported recalibration method: {method!r}.")

    p = clip_probabilities(probabilities, eps=eps)
    y = _validate_binary_labels_for_prob(labels, int(p.size))
    if np.unique(y).size < 2:
        raise InputError("Both classes (0 and 1) are required to fit recalibration.")

    eta = logit(p)
    n_fit = int(y.size)
    n_pos = int(np.count_nonzero(y == 1))

    if method == "intercept":
        intercept = fit_calibration_intercept(y, eta)
        return ProbabilityRecalibrator(
            method="intercept",
            intercept=intercept,
            slope=1.0,
            temperature=1.0,
            n_fit_samples=n_fit,
            n_fit_positive=n_pos,
            eps=eps,
        )
    if method == "platt":
        intercept, slope, _converged = fit_logistic_recalibration_2d(y, eta)
        return ProbabilityRecalibrator(
            method="platt",
            intercept=intercept,
            slope=slope,
            temperature=1.0,
            n_fit_samples=n_fit,
            n_fit_positive=n_pos,
            eps=eps,
        )
    temperature = fit_temperature_scaling(y, eta)
    return ProbabilityRecalibrator(
        method="temperature",
        intercept=0.0,
        slope=1.0 / temperature,
        temperature=temperature,
        n_fit_samples=n_fit,
        n_fit_positive=n_pos,
        eps=eps,
    )


@dataclass(frozen=True, slots=True)
class SelectiveClassificationPoint:
    """Clinical triage breakdown at a single coverage operating point."""

    coverage: float
    n_retained: int
    n_deferred: int
    selective_error: float
    accuracy: float
    sensitivity: float | None
    specificity: float | None
    ppv: float | None
    npv: float | None
    retained_positive_rate: float
    deferred_positive_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the operating point to a strict JSON-safe dictionary."""
        return {
            "coverage": self.coverage,
            "n_retained": self.n_retained,
            "n_deferred": self.n_deferred,
            "selective_error": self.selective_error,
            "accuracy": self.accuracy,
            "sensitivity": self.sensitivity,
            "specificity": self.specificity,
            "ppv": self.ppv,
            "npv": self.npv,
            "retained_positive_rate": self.retained_positive_rate,
            "deferred_positive_rate": self.deferred_positive_rate,
        }


@dataclass(frozen=True, slots=True)
class SelectiveClassificationResult:
    """Selective abstention risk-coverage curve with PPV, NPV, and deferral audit."""

    n_samples: int
    threshold: float
    points: tuple[SelectiveClassificationPoint, ...]
    aurc: float
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the selective classification curve to a strict JSON-safe dictionary."""
        return {
            "n_samples": self.n_samples,
            "threshold": self.threshold,
            "points": [pt.to_dict() for pt in self.points],
            "aurc": self.aurc,
            "findings": [finding.to_dict() for finding in self.findings],
        }


def selective_classification_curve(
    y_true: Sequence[int] | Sequence[bool] | NDArray[Any],
    probabilities: Sequence[float] | NDArray[Any],
    *,
    uncertainties: Sequence[float] | NDArray[Any] | None = None,
    threshold: float = 0.5,
    coverages: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 1.0),
) -> SelectiveClassificationResult:
    """Evaluate clinical selective abstention retaining lowest-uncertainty cases first.

    Parameters
    ----------
    y_true : array_like
        1D binary reference labels in ``{0, 1}``.
    probabilities : array_like
        1D finite predicted probabilities in ``[0.0, 1.0]``.
    uncertainties : array_like | None, optional
        Optional 1D finite uncertainty scores (lower = more certain). Defaults to
        binary Shannon predictive entropy when ``None``.
    threshold : float, optional
        Decision threshold strictly in ``(0.0, 1.0)``. Defaults to ``0.5``.
    coverages : Sequence[float], optional
        Non-empty coverage fractions in ``(0.0, 1.0]``.
        Defaults to ``(0.2, 0.4, 0.6, 0.8, 1.0)``.

    Returns
    -------
    SelectiveClassificationResult
        Per-coverage triage metrics, trapezoidal AURC, and diagnostic findings.
    """
    raw_thr: Any = threshold
    if isinstance(raw_thr, bool | np.bool_) or not isinstance(
        raw_thr, int | float | np.integer | np.floating
    ):
        raise InputError(f"threshold must lie strictly in (0, 1), got {threshold!r}.")
    thr = float(raw_thr.item() if isinstance(raw_thr, np.generic) else raw_thr)
    if not math.isfinite(thr) or not (0.0 < thr < 1.0):
        raise InputError(f"threshold must lie strictly in (0, 1), got {threshold!r}.")

    p = clip_probabilities(probabilities, eps=1e-12)
    y = _validate_binary_labels_for_prob(y_true, int(p.size), name="y_true")

    if uncertainties is None:
        unc = binary_predictive_entropy(p)
    else:
        try:
            unc = np.asarray(uncertainties, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise InputError(f"uncertainties must be numeric: {exc}") from exc
        if unc.ndim != 1 or unc.size != p.size or not np.all(np.isfinite(unc)):
            raise InputError("uncertainties must be a finite 1D array matching probabilities.")

    raw_covs = tuple(coverages)
    if not raw_covs:
        raise InputError("coverages must be non-empty values in (0, 1].")
    cov_vals: list[float] = []
    for cov in raw_covs:
        raw_c: Any = cov
        if isinstance(raw_c, bool | np.bool_) or not isinstance(
            raw_c, int | float | np.integer | np.floating
        ):
            raise InputError(f"coverages must be finite values in (0, 1], got {cov!r}.")
        c_val = float(raw_c.item() if isinstance(raw_c, np.generic) else raw_c)
        if not math.isfinite(c_val) or c_val <= 0.0 or c_val > 1.0:
            raise InputError(f"coverages must be finite values in (0, 1], got {cov!r}.")
        cov_vals.append(c_val)
    covs = sorted(cov_vals)

    order = np.argsort(unc, kind="mergesort")
    n_samples = int(y.size)
    points: list[SelectiveClassificationPoint] = []
    any_undefined_ppv = False

    for cov in covs:
        k = max(1, min(n_samples, round(cov * n_samples)))
        ret = order[:k]
        dfn = order[k:]
        y_ret = y[ret]
        pred_ret = (p[ret] >= thr).astype(np.int64)

        tp = int(np.count_nonzero((pred_ret == 1) & (y_ret == 1)))
        tn = int(np.count_nonzero((pred_ret == 0) & (y_ret == 0)))
        fp = int(np.count_nonzero((pred_ret == 1) & (y_ret == 0)))
        fn = int(np.count_nonzero((pred_ret == 0) & (y_ret == 1)))

        err = float((fp + fn) / k)
        acc = float((tp + tn) / k)
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else None
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else None
        ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else None
        npv = float(tn / (tn + fn)) if (tn + fn) > 0 else None
        if ppv is None and cov < 1.0:
            any_undefined_ppv = True

        ret_pos = float(np.mean(y_ret))
        def_pos = float(np.mean(y[dfn])) if dfn.size > 0 else None

        points.append(
            SelectiveClassificationPoint(
                coverage=cov,
                n_retained=k,
                n_deferred=n_samples - k,
                selective_error=err,
                accuracy=acc,
                sensitivity=sens,
                specificity=spec,
                ppv=ppv,
                npv=npv,
                retained_positive_rate=ret_pos,
                deferred_positive_rate=def_pos,
            )
        )

    xs = np.array([pt.coverage for pt in points], dtype=np.float64)
    ys = np.array([pt.selective_error for pt in points], dtype=np.float64)
    aurc = (
        float(np.sum(0.5 * (ys[:-1] + ys[1:]) * np.diff(xs)) / max(float(xs[-1] - xs[0]), 1e-12))
        if xs.size > 1
        else float(ys[0])
    )

    findings: list[Finding] = []
    if any_undefined_ppv:
        findings.append(
            Finding(
                code="selective_abstention_rule_out_only",
                severity="info",
                message=(
                    "At one or more partial coverages, zero positive predictions were retained "
                    "(PPV undefined); selective triage operates strictly as rule-out (NPV) while "
                    "deferring positive predictions."
                ),
            )
        )
    if len(points) >= 2 and points[0].selective_error >= points[-1].selective_error - 1e-6:
        findings.append(
            Finding(
                code="selective_abstention_uninformative",
                severity="warning",
                message=(
                    f"Lowest-coverage error ({points[0].selective_error:.3f}) did not improve "
                    f"over highest-coverage error ({points[-1].selective_error:.3f}); "
                    "uncertainty does not separate errors."
                ),
            )
        )

    return SelectiveClassificationResult(
        n_samples=n_samples,
        threshold=thr,
        points=tuple(points),
        aurc=aurc,
        findings=tuple(findings),
    )
