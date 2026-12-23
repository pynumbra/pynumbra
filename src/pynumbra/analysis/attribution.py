# SPDX-License-Identifier: Apache-2.0
"""Gradient-based Integrated Gradients attribution with convergence diagnostics."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pynumbra.analysis.contracts import AnalysisRequest, AnalysisResult
from pynumbra.core._metrics import spearman_rank_correlation
from pynumbra.core.findings import Finding
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import SpatialImage
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.models.contracts import ModelAdapter, ModelCapability, TargetSpec

__all__ = [
    "AttributionLocalizationResult",
    "AttributionSanityResult",
    "BaselineFaithfulnessComparison",
    "BaselineFaithfulnessSummary",
    "DeletionFaithfulnessPoint",
    "DeletionFaithfulnessResult",
    "IntegratedGradientsPlugin",
    "ROIAttributionSummary",
    "compare_attribution_randomization",
    "compare_faithfulness_baselines",
    "evaluate_deletion_faithfulness",
    "evaluate_insertion_faithfulness",
    "integrated_gradients",
    "summarize_attribution_by_roi",
]


def integrated_gradients(
    adapter: ModelAdapter,
    image: SpatialImage | NDArray[Any],
    target: TargetSpec,
    *,
    baseline: NDArray[Any] | None = None,
    steps: int = 32,
    convergence_warn_tol: float = 0.05,
    case_ref: CaseRef | None = None,
) -> AnalysisResult:
    """Compute Integrated Gradients along a straight path from ``baseline`` to ``image``.

    Requires ``ModelCapability.GRADIENTS`` and fails explicitly via
    :class:`~pynumbra.errors.CapabilityError` on prediction-only adapters.

    Parameters
    ----------
    adapter : ModelAdapter
        Model adapter supporting target-specific input gradients.
    image : SpatialImage | ndarray
        Input 3D volume or adapter-compatible array.
    target : TargetSpec
        Explicit differentiable scalar target specification.
    baseline : ndarray | None, optional
        Reference baseline array matching ``image`` shape. Defaults to all zeros.
    steps : int, optional
        Number of trapezoidal integration intervals (``>= 2``). Defaults to ``32``.
    convergence_warn_tol : float, optional
        Absolute completeness residual threshold ``|sum(IG) - (F(x) - F(baseline))|``
        above which a diagnostic warning finding is emitted. Defaults to ``0.05``.
    case_ref : CaseRef | None, optional
        Optional pseudonymous case reference.
    """
    adapter.spec.require(ModelCapability.GRADIENTS)

    if isinstance(steps, bool) or type(steps) is not int or steps < 2:
        raise ContractViolationError(f"steps must be an integer >= 2, got {steps!r}.")
    tol = float(convergence_warn_tol)
    if not math.isfinite(tol) or tol < 0.0:
        raise ContractViolationError(
            f"convergence_warn_tol must be finite and >= 0, got {convergence_warn_tol}."
        )

    is_spatial = isinstance(image, SpatialImage)
    x = np.asarray(image.array if is_spatial else image, dtype=np.float32)

    if baseline is None:
        base = np.zeros_like(x, dtype=np.float32)
        base_desc = "zeros"
    else:
        base = np.asarray(baseline, dtype=np.float32)
        if base.shape != x.shape:
            raise InputError(f"baseline shape {base.shape} does not match input shape {x.shape}.")
        base_desc = "custom_array"

    diff = x - base
    grad_accum = np.zeros(x.shape, dtype=np.float64)
    s_baseline = 0.0
    s_input = 0.0

    for idx in range(steps + 1):
        alpha = idx / float(steps)
        step_arr = (base + np.float32(alpha) * diff).astype(np.float32, copy=False)
        step_input: SpatialImage | NDArray[np.float32]
        if is_spatial:
            step_input = SpatialImage(
                array=step_arr,
                geometry=image.geometry,
                intensity_unit=image.intensity_unit,
                lineage=image.lineage,
            )
        else:
            step_input = step_arr

        grad_res = adapter.input_gradient(step_input, target, case_ref=case_ref)
        if idx == 0:
            s_baseline = float(grad_res.target_scalar)
        if idx == steps:
            s_input = float(grad_res.target_scalar)
        weight = 0.5 if idx in (0, steps) else 1.0
        grad_accum += weight * np.asarray(grad_res.input_gradient, dtype=np.float64)

    avg_grad = grad_accum / float(steps)
    ig_map = (diff.astype(np.float64) * avg_grad).astype(np.float32)

    ig_sum = float(np.sum(ig_map, dtype=np.float64))
    target_delta = s_input - s_baseline
    conv_delta = abs(ig_sum - target_delta)

    warnings: list[Finding] = []
    if conv_delta > tol:
        warnings.append(
            Finding(
                code="ig_convergence_delta_high",
                severity="warning",
                message=(
                    f"Integrated Gradients completeness residual ({conv_delta:.4g}) exceeded "
                    f"tolerance ({tol:.4g}); consider increasing steps."
                ),
            )
        )

    request = AnalysisRequest(
        method="attribution.integrated_gradients",
        target=target,
        parameters={"steps": steps, "convergence_warn_tol": tol},
        case_ref=case_ref,
        baseline_description=base_desc,
    )
    return AnalysisResult(
        request=request,
        metrics={
            "target_input": s_input,
            "target_baseline": s_baseline,
            "target_delta": target_delta,
            "attribution_sum": ig_sum,
            "convergence_delta": conv_delta,
            "max_abs_attribution": float(np.max(np.abs(ig_map))) if ig_map.size > 0 else 0.0,
        },
        spatial_map=ig_map,
        units=f"delta_{target.source}",
        assumptions=(
            "Integrates input gradients along the straight line baseline -> input.",
            "Attributions depend on baseline choice and are descriptive sensitivities, "
            "not causal proof.",
        ),
        warnings=tuple(warnings),
        metadata={"model_name": adapter.spec.name, "steps": steps},
    )


class IntegratedGradientsPlugin:
    """Plugin wrapper exposing :func:`integrated_gradients` via :class:`AnalysisPlugin`."""

    @property
    def name(self) -> str:
        """Canonical method identifier."""
        return "attribution.integrated_gradients"

    def required_capabilities(self) -> frozenset[ModelCapability]:
        """Require input-gradient support on the wrapped model adapter."""
        return frozenset({ModelCapability.PREDICT, ModelCapability.GRADIENTS})

    def run(
        self,
        adapter: ModelAdapter,
        image: SpatialImage | NDArray[Any],
        request: AnalysisRequest,
    ) -> AnalysisResult:
        """Execute Integrated Gradients configured from ``request.parameters``."""
        raw_steps = request.parameters.get("steps", 32)
        raw_tol = request.parameters.get("convergence_warn_tol", 0.05)
        steps = int(raw_steps) if isinstance(raw_steps, int | float) else 32
        tol = float(raw_tol) if isinstance(raw_tol, int | float) else 0.05
        return integrated_gradients(
            adapter,
            image,
            request.target,
            steps=steps,
            convergence_warn_tol=tol,
            case_ref=request.case_ref,
        )


@dataclass(frozen=True, slots=True)
class AttributionSanityResult:
    """Comparison of trained versus weight-randomized attributions (signed and unsigned).

    Parameters
    ----------
    control_name : str
        Identifier for the randomization control (e.g., ``"full_model_randomization"``).
    signed_spearman_rho : float
        Tie-aware Spearman rank correlation between signed trained and randomized maps.
    unsigned_spearman_rho : float
        Tie-aware Spearman rank correlation between ``|trained|`` and ``|randomized|``.
    unsigned_vs_input_delta_rho : float | None
        Optional Spearman correlation between ``|trained|`` and ``|input - baseline|``
        diagnosing zero-baseline input-contrast artifacts.
    passed_signed_check : bool
        Whether ``abs(signed_spearman_rho) < signed_pass_threshold``.
    unsigned_input_artifact_detected : bool
        Whether the signed check passed while unsigned ``|attribution|`` remained
        above ``unsigned_artifact_threshold``.
    findings : tuple[Finding, ...]
        Structured non-fatal diagnostic findings.
    """

    control_name: str
    signed_spearman_rho: float
    unsigned_spearman_rho: float
    unsigned_vs_input_delta_rho: float | None
    passed_signed_check: bool
    unsigned_input_artifact_detected: bool
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the attribution sanity result to a strict JSON-safe dictionary."""
        return {
            "control_name": self.control_name,
            "signed_spearman_rho": self.signed_spearman_rho,
            "unsigned_spearman_rho": self.unsigned_spearman_rho,
            "unsigned_vs_input_delta_rho": self.unsigned_vs_input_delta_rho,
            "passed_signed_check": self.passed_signed_check,
            "unsigned_input_artifact_detected": self.unsigned_input_artifact_detected,
            "findings": [finding.to_dict() for finding in self.findings],
        }


@dataclass(frozen=True, slots=True)
class DeletionFaithfulnessPoint:
    """Single deletion-fraction comparison against matched random-element controls.

    Parameters
    ----------
    fraction : float
        Fraction of elements masked to ``baseline`` in ``(0.0, 1.0)``.
    top_attribution_abs_drop : float
        Absolute prediction change after masking the top-``k`` attributed elements.
    random_control_abs_drop : float
        Mean absolute prediction change across ``n_random_trials`` random masks of size ``k``.
    faithfulness_ratio : float
        Ratio ``top_attribution_abs_drop / max(random_control_abs_drop, 1e-12)``.
    """

    fraction: float
    top_attribution_abs_drop: float
    random_control_abs_drop: float
    faithfulness_ratio: float

    def to_dict(self) -> dict[str, float]:
        """Serialize the deletion faithfulness point to a strict JSON-safe dictionary."""
        return {
            "fraction": self.fraction,
            "top_attribution_abs_drop": self.top_attribution_abs_drop,
            "random_control_abs_drop": self.random_control_abs_drop,
            "faithfulness_ratio": self.faithfulness_ratio,
        }


@dataclass(frozen=True, slots=True)
class DeletionFaithfulnessResult:
    """Deletion faithfulness curve comparing top-attributed elements to random controls.

    Parameters
    ----------
    baseline_score : float
        Unmasked scalar model output on ``input_array``.
    points : tuple[DeletionFaithfulnessPoint, ...]
        Per-fraction deletion results in caller-supplied order.
    n_random_trials : int
        Number of deterministic random control masks evaluated per fraction.
    seed : int
        Deterministic NumPy PRNG seed used for random control sampling.
    findings : tuple[Finding, ...]
        Structured non-fatal diagnostic findings.
    """

    baseline_score: float
    points: tuple[DeletionFaithfulnessPoint, ...]
    n_random_trials: int
    seed: int
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the deletion faithfulness curve to a strict JSON-safe dictionary."""
        return {
            "baseline_score": self.baseline_score,
            "points": [point.to_dict() for point in self.points],
            "n_random_trials": self.n_random_trials,
            "seed": self.seed,
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _spearman_corr(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Compute dependency-free tie-aware Spearman rank correlation."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.shape != y.shape or x.size < 3:
        raise InputError("Arrays must share identical shape with at least 3 elements.")
    return spearman_rank_correlation(x, y, constant_value=0.0)


def _validate_threshold(name: str, value: Any) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise InputError(f"{name} must be a finite scalar in (0.0, 1.0], got {value!r}.")
    fval = float(value.item() if isinstance(value, np.generic) else value)
    if not math.isfinite(fval) or not (0.0 < fval <= 1.0):
        raise InputError(f"{name} must be a finite scalar in (0.0, 1.0], got {value!r}.")
    return fval


def compare_attribution_randomization(
    trained_attribution: NDArray[Any],
    randomized_attribution: NDArray[Any],
    *,
    input_array: NDArray[Any] | None = None,
    baseline: NDArray[Any] | float = 0.0,
    control_name: str = "full_model_randomization",
    signed_pass_threshold: float = 0.30,
    unsigned_artifact_threshold: float = 0.60,
) -> AttributionSanityResult:
    """Audit parameter-randomization sensitivity for both signed and unsigned attributions.

    Explicitly detects the zero-baseline ``|x|`` contrast artifact in which signed
    attribution responds properly to randomized weights (``|rho|`` near ``0``)
    while unsigned ``|attribution|`` remains artificially high because it tracks
    ``|x - baseline|``.

    Parameters
    ----------
    trained_attribution : numpy.ndarray
        Attribution array from the trained model (any shape with ``size >= 3``).
    randomized_attribution : numpy.ndarray
        Attribution array from the weight-randomized control matching
        ``trained_attribution.shape``.
    input_array : numpy.ndarray | None, optional
        Optional model input matching ``trained_attribution.shape`` used to compute
        ``unsigned_vs_input_delta_rho`` against ``|input_array - baseline|``.
    baseline : numpy.ndarray | float, optional
        Reference baseline scalar or broadcastable array. Defaults to ``0.0``.
    control_name : str, optional
        Non-empty control identifier. Defaults to ``"full_model_randomization"``.
    signed_pass_threshold : float, optional
        Upper bound on ``abs(signed_spearman_rho)`` in ``(0.0, 1.0]``. Defaults to ``0.30``.
    unsigned_artifact_threshold : float, optional
        Lower bound on ``unsigned_spearman_rho`` in ``(0.0, 1.0]`` flagging an
        unsigned magnitude artifact when the signed check passes. Defaults to ``0.60``.

    Returns
    -------
    AttributionSanityResult
        Signed and unsigned Spearman correlations, pass/artifact flags, and findings.
    """
    if type(control_name) is not str or not control_name.strip():
        raise InputError("control_name must be a non-empty string.")
    signed_thr = _validate_threshold("signed_pass_threshold", signed_pass_threshold)
    unsigned_thr = _validate_threshold("unsigned_artifact_threshold", unsigned_artifact_threshold)

    try:
        a_tr = np.asarray(trained_attribution, dtype=np.float64)
        a_rd = np.asarray(randomized_attribution, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"Attribution arrays must be numeric: {exc}") from exc

    if a_tr.shape != a_rd.shape:
        raise InputError(
            "trained_attribution and randomized_attribution must share the same shape; "
            f"got {a_tr.shape} and {a_rd.shape}."
        )
    if a_tr.size < 3:
        raise InputError("Attribution arrays must contain at least 3 elements.")
    if not np.all(np.isfinite(a_tr)) or not np.all(np.isfinite(a_rd)):
        raise InputError("Attribution arrays must contain only finite values.")

    signed_rho = _spearman_corr(a_tr, a_rd)
    unsigned_rho = _spearman_corr(np.abs(a_tr), np.abs(a_rd))

    input_delta_rho: float | None = None
    if input_array is not None:
        try:
            x_arr = np.asarray(input_array, dtype=np.float64)
            base_raw = np.asarray(baseline, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise InputError(f"input_array and baseline must be numeric: {exc}") from exc
        if x_arr.shape != a_tr.shape:
            raise InputError(
                f"input_array shape {x_arr.shape} must match attribution shape {a_tr.shape}."
            )
        try:
            base_arr = np.broadcast_to(base_raw, x_arr.shape)
        except ValueError as exc:
            raise InputError(
                f"baseline shape {base_raw.shape} is not broadcastable to {x_arr.shape}."
            ) from exc
        if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(base_arr)):
            raise InputError("input_array and baseline must contain only finite values.")
        input_delta_rho = _spearman_corr(np.abs(a_tr), np.abs(x_arr - base_arr))

    passed_signed = abs(signed_rho) < signed_thr
    unsigned_artifact = passed_signed and (unsigned_rho >= unsigned_thr)

    findings: list[Finding] = []
    if not passed_signed:
        findings.append(
            Finding(
                code="signed_attribution_randomization_failure",
                severity="warning",
                message=(
                    f"Signed attribution remained correlated under {control_name} "
                    f"(rho={signed_rho:.3f}, threshold<{signed_thr:.2f})."
                ),
            )
        )
    if unsigned_artifact:
        extra = (
            f" and |attr| tracks |x - baseline| (rho={input_delta_rho:.3f})"
            if input_delta_rho is not None
            else ""
        )
        findings.append(
            Finding(
                code="unsigned_magnitude_input_artifact",
                severity="warning",
                message=(
                    f"Signed attribution passed {control_name} (rho={signed_rho:.3f}), "
                    f"but unsigned |attribution| remained high (rho={unsigned_rho:.3f}){extra}. "
                    "Prefer signed attribution overlays or non-zero reference baselines."
                ),
            )
        )

    return AttributionSanityResult(
        control_name=control_name,
        signed_spearman_rho=signed_rho,
        unsigned_spearman_rho=unsigned_rho,
        unsigned_vs_input_delta_rho=input_delta_rho,
        passed_signed_check=passed_signed,
        unsigned_input_artifact_detected=unsigned_artifact,
        findings=tuple(findings),
    )


def evaluate_deletion_faithfulness(
    predict_fn: Callable[[NDArray[np.float32]], float],
    input_array: NDArray[Any],
    attribution: NDArray[Any],
    *,
    fractions: Sequence[float] = (0.05, 0.10, 0.20),
    baseline: NDArray[Any] | float = 0.0,
    n_random_trials: int = 5,
    seed: int = 0,
) -> DeletionFaithfulnessResult:
    """Mask top-attributed elements to ``baseline`` versus matched random controls.

    Caller arrays are never mutated; every call to ``predict_fn`` receives a
    fresh ``float32`` copy of the masked or unmasked input.

    Parameters
    ----------
    predict_fn : Callable[[numpy.ndarray], float]
        Callable mapping a ``float32`` input array matching ``input_array.shape``
        to a finite scalar prediction.
    input_array : numpy.ndarray
        Model input array (any non-empty shape, finite numeric values).
    attribution : numpy.ndarray
        Attribution array matching ``input_array.shape`` (finite numeric values).
    fractions : Sequence[float], optional
        Non-empty deletion fractions strictly in ``(0.0, 1.0)``.
        Defaults to ``(0.05, 0.10, 0.20)``.
    baseline : numpy.ndarray | float, optional
        Reference fill value scalar or broadcastable array. Defaults to ``0.0``.
    n_random_trials : int, optional
        Number of random control masks per deletion fraction (``>= 1``). Defaults to ``5``.
    seed : int, optional
        Deterministic NumPy PRNG seed. Defaults to ``0``.

    Returns
    -------
    DeletionFaithfulnessResult
        Baseline scalar score, per-fraction deletion comparison points, and findings.
    """
    raw_trials: Any = n_random_trials
    if isinstance(raw_trials, bool | np.bool_) or not isinstance(raw_trials, int | np.integer):
        raise InputError(f"n_random_trials must be an integer >= 1, got {n_random_trials!r}.")
    n_trials = int(raw_trials.item() if isinstance(raw_trials, np.generic) else raw_trials)
    if n_trials < 1:
        raise InputError(f"n_random_trials must be an integer >= 1, got {n_random_trials!r}.")

    raw_seed: Any = seed
    if isinstance(raw_seed, bool | np.bool_) or not isinstance(raw_seed, int | np.integer):
        raise InputError(f"seed must be an integer, got {seed!r}.")
    seed_int = int(raw_seed.item() if isinstance(raw_seed, np.generic) else raw_seed)

    frac_list = tuple(fractions)
    if not frac_list:
        raise InputError("fractions must contain at least one value in (0.0, 1.0).")
    validated_fracs: list[float] = []
    for frac in frac_list:
        raw_frac: Any = frac
        if isinstance(raw_frac, bool | np.bool_) or not isinstance(
            raw_frac, int | float | np.integer | np.floating
        ):
            raise InputError(f"Each deletion fraction must satisfy 0 < fraction < 1, got {frac!r}.")
        fval = float(raw_frac.item() if isinstance(raw_frac, np.generic) else raw_frac)
        if not math.isfinite(fval) or not (0.0 < fval < 1.0):
            raise InputError(f"Each deletion fraction must satisfy 0 < fraction < 1, got {frac!r}.")
        validated_fracs.append(fval)

    try:
        x = np.array(input_array, dtype=np.float32, copy=True)
        attr = np.asarray(attribution, dtype=np.float64)
        base_raw = np.asarray(baseline, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise InputError(f"input_array, attribution, and baseline must be numeric: {exc}") from exc

    if x.size == 0:
        raise InputError("input_array must not be empty.")
    if x.shape != attr.shape:
        raise InputError(
            f"input_array and attribution must share the same shape; "
            f"got {x.shape} and {attr.shape}."
        )
    try:
        base = np.broadcast_to(base_raw, x.shape)
    except ValueError as exc:
        raise InputError(
            f"baseline shape {base_raw.shape} is not broadcastable to {x.shape}."
        ) from exc
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(attr)) or not np.all(np.isfinite(base)):
        raise InputError("input_array, attribution, and baseline must contain only finite values.")

    baseline_score = float(predict_fn(x.copy()))
    if not math.isfinite(baseline_score):
        raise InputError("predict_fn returned a non-finite baseline score.")

    abs_flat = np.abs(attr).ravel()
    base_flat = base.ravel()
    n_elem = int(abs_flat.size)
    sorted_desc_idx = np.argsort(-abs_flat, kind="mergesort")
    rng = np.random.default_rng(seed_int)

    points: list[DeletionFaithfulnessPoint] = []
    findings: list[Finding] = []
    for frac in validated_fracs:
        k = max(1, round(frac * n_elem))
        top_idx = sorted_desc_idx[:k]

        x_top = x.copy().ravel()
        x_top[top_idx] = base_flat[top_idx]
        top_score = float(predict_fn(x_top.reshape(x.shape)))
        if not math.isfinite(top_score):
            raise InputError("predict_fn returned a non-finite score during top-k deletion.")
        top_drop = abs(baseline_score - top_score)

        rand_drops: list[float] = []
        for _ in range(n_trials):
            r_idx = rng.choice(n_elem, size=k, replace=False)
            x_rand = x.copy().ravel()
            x_rand[r_idx] = base_flat[r_idx]
            rand_score = float(predict_fn(x_rand.reshape(x.shape)))
            if not math.isfinite(rand_score):
                raise InputError(
                    "predict_fn returned a non-finite score during random-control deletion."
                )
            rand_drops.append(abs(baseline_score - rand_score))

        mean_rand = float(np.mean(rand_drops))
        ratio = float(top_drop / max(mean_rand, 1e-12))
        points.append(
            DeletionFaithfulnessPoint(
                fraction=frac,
                top_attribution_abs_drop=float(top_drop),
                random_control_abs_drop=mean_rand,
                faithfulness_ratio=ratio,
            )
        )
        if top_drop <= mean_rand:
            findings.append(
                Finding(
                    code="deletion_faithfulness_below_random",
                    severity="warning",
                    message=(
                        f"At deletion fraction {frac:.2f}, top-attributed drop ({top_drop:.4f}) "
                        f"did not exceed random control ({mean_rand:.4f})."
                    ),
                )
            )

    return DeletionFaithfulnessResult(
        baseline_score=baseline_score,
        points=tuple(points),
        n_random_trials=n_trials,
        seed=seed_int,
        findings=tuple(findings),
    )


@dataclass(frozen=True, slots=True)
class ROIAttributionSummary:
    """Spatial attribution localization statistics for a single ROI."""

    roi_name: str
    n_voxels: int
    volume_fraction: float
    abs_mass_fraction: float
    enrichment_ratio: float | None
    signed_sum: float
    signed_mean: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize the ROI attribution summary to a strict JSON-safe dictionary."""
        return {
            "roi_name": self.roi_name,
            "n_voxels": self.n_voxels,
            "volume_fraction": self.volume_fraction,
            "abs_mass_fraction": self.abs_mass_fraction,
            "enrichment_ratio": self.enrichment_ratio,
            "signed_sum": self.signed_sum,
            "signed_mean": self.signed_mean,
        }


@dataclass(frozen=True, slots=True)
class AttributionLocalizationResult:
    """ROI-level localization and channel-share summary for a 3D or 4D attribution map."""

    total_abs_attribution: float
    roi_summaries: tuple[ROIAttributionSummary, ...]
    channel_abs_shares: Mapping[str, float]
    findings: tuple[Finding, ...]

    def __post_init__(self) -> None:
        """Freeze channel-share mapping as ``MappingProxyType``."""
        object.__setattr__(
            self,
            "channel_abs_shares",
            MappingProxyType({str(k): float(v) for k, v in self.channel_abs_shares.items()}),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize localization metrics and channel shares to a strict JSON-safe dictionary."""
        return {
            "total_abs_attribution": self.total_abs_attribution,
            "roi_summaries": [summary.to_dict() for summary in self.roi_summaries],
            "channel_abs_shares": dict(self.channel_abs_shares),
            "findings": [finding.to_dict() for finding in self.findings],
        }


def summarize_attribution_by_roi(
    attribution: NDArray[Any] | SpatialImage,
    masks: Mapping[str, NDArray[np.bool_] | SpatialImage],
    *,
    channel_names: Sequence[str] | None = None,
) -> AttributionLocalizationResult:
    """Summarize attribution mass fraction, volume enrichment, and per-channel shares.

    Parameters
    ----------
    attribution : numpy.ndarray | SpatialImage
        3D ``(slice, row, column)`` or 4D ``(channel, slice, row, column)`` finite
        attribution map.
    masks : Mapping[str, numpy.ndarray | SpatialImage]
        Non-empty mapping from ROI name to boolean 3D mask matching spatial shape.
    channel_names : Sequence[str] | None, optional
        Optional channel labels for 4D inputs (defaults to ``ch_0``, ``ch_1``, ...).

    Returns
    -------
    AttributionLocalizationResult
        Per-ROI localization summaries, per-channel absolute shares, and findings.
    """
    raw_attr = attribution.array if isinstance(attribution, SpatialImage) else attribution
    try:
        arr = np.asarray(raw_attr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"attribution must be numeric: {exc}") from exc
    if not np.all(np.isfinite(arr)):
        raise InputError("attribution must contain only finite values.")

    if arr.ndim == 3:
        if channel_names is not None:
            raise InputError("channel_names is only valid for 4D (C, D, H, W) attributions.")
        spatial_signed = arr
        spatial_abs = np.abs(arr)
        ch_shares: dict[str, float] = {}
        spatial_shape = arr.shape
    elif arr.ndim == 4:
        n_ch = int(arr.shape[0])
        names = (
            tuple(channel_names)
            if channel_names is not None
            else tuple(f"ch_{i}" for i in range(n_ch))
        )
        if len(names) != n_ch:
            raise InputError(
                f"channel_names length ({len(names)}) must match channel axis ({n_ch})."
            )
        abs_4d = np.abs(arr)
        tot_4d = float(np.sum(abs_4d))
        ch_shares = {
            names[i]: (float(np.sum(abs_4d[i]) / tot_4d) if tot_4d > 1e-15 else 0.0)
            for i in range(n_ch)
        }
        spatial_signed = np.sum(arr, axis=0)
        spatial_abs = np.sum(abs_4d, axis=0)
        spatial_shape = arr.shape[1:]
    else:
        raise InputError("attribution must be 3D (D, H, W) or 4D (C, D, H, W).")

    if not masks:
        raise InputError("masks mapping must be non-empty.")

    total_abs = float(np.sum(spatial_abs))
    total_vox = int(np.prod(spatial_shape))
    roi_summaries: list[ROIAttributionSummary] = []
    findings: list[Finding] = []
    if total_abs <= 1e-15:
        findings.append(
            Finding(
                code="zero_attribution_map",
                severity="warning",
                message=(
                    "Total absolute attribution mass is zero; localization ratios are degenerate."
                ),
            )
        )

    for rname in sorted(masks):
        raw_mask = masks[rname]
        if isinstance(raw_mask, SpatialImage):
            if raw_mask.array.dtype != np.dtype(np.bool_) or raw_mask.intensity_unit != "mask":
                raise ContractViolationError(
                    f"Mask '{rname}' SpatialImage must have bool dtype and intensity_unit='mask'."
                )
            m = np.asarray(raw_mask.array, dtype=np.bool_)
        else:
            m_arr = np.asarray(raw_mask)
            if m_arr.dtype != np.dtype(np.bool_):
                raise ContractViolationError(
                    f"Mask '{rname}' must have bool dtype, got {m_arr.dtype}."
                )
            m = m_arr
        if m.shape != spatial_shape:
            raise InputError(
                f"Mask '{rname}' shape {m.shape} does not match attribution spatial shape "
                f"{spatial_shape}."
            )
        n_vox = int(np.count_nonzero(m))
        vol_frac = float(n_vox / total_vox)
        if n_vox == 0:
            roi_summaries.append(
                ROIAttributionSummary(
                    roi_name=rname,
                    n_voxels=0,
                    volume_fraction=0.0,
                    abs_mass_fraction=0.0,
                    enrichment_ratio=None,
                    signed_sum=0.0,
                    signed_mean=0.0,
                )
            )
            continue

        mass_frac = float(np.sum(spatial_abs[m]) / total_abs) if total_abs > 1e-15 else 0.0
        enrich = float(mass_frac / vol_frac) if (total_abs > 1e-15 and vol_frac > 0.0) else None
        s_sum = float(np.sum(spatial_signed[m]))
        s_mean = float(s_sum / n_vox)
        roi_summaries.append(
            ROIAttributionSummary(
                roi_name=rname,
                n_voxels=n_vox,
                volume_fraction=vol_frac,
                abs_mass_fraction=mass_frac,
                enrichment_ratio=enrich,
                signed_sum=s_sum,
                signed_mean=s_mean,
            )
        )

    return AttributionLocalizationResult(
        total_abs_attribution=total_abs,
        roi_summaries=tuple(roi_summaries),
        channel_abs_shares=ch_shares,
        findings=tuple(findings),
    )


def _separable_box_blur(arr: NDArray[np.float32], radius: int = 1) -> NDArray[np.float32]:
    """Pure-NumPy edge-replicated separable box blur along every axis."""
    out = arr.astype(np.float64, copy=True)
    if radius <= 0:
        return arr.copy()
    k = 2 * radius + 1
    for axis in range(out.ndim):
        if out.shape[axis] <= 1:
            continue
        pad_width = [(0, 0)] * out.ndim
        pad_width[axis] = (radius, radius)
        padded = np.pad(out, pad_width, mode="edge")
        acc = np.zeros_like(out)
        n = out.shape[axis]
        for offset in range(k):
            slc = [slice(None)] * out.ndim
            slc[axis] = slice(offset, offset + n)
            acc += padded[tuple(slc)]
        out = acc / float(k)
    return out.astype(np.float32)


def _trapezoid_auc(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return float(ys[0]) if ys else 0.0
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    span = float(xa[-1] - xa[0])
    if span <= 0.0:
        return float(np.mean(ya))
    return float(np.sum(0.5 * (ya[:-1] + ya[1:]) * (xa[1:] - xa[:-1])) / span)


def evaluate_insertion_faithfulness(
    predict_fn: Callable[[NDArray[np.float32]], float],
    input_array: NDArray[Any],
    attribution: NDArray[Any],
    *,
    fractions: Sequence[float] = (0.05, 0.10, 0.20),
    baseline: NDArray[Any] | float = 0.0,
    n_random_trials: int = 5,
    seed: int = 0,
) -> DeletionFaithfulnessResult:
    """Insert top-attributed elements from ``input_array`` onto ``baseline`` vs random controls.

    Caller arrays are never mutated; every call to ``predict_fn`` receives a fresh
    ``float32`` copy starting from ``baseline`` with the top-``k`` attributed
    elements restored from ``input_array``.
    """
    x = np.asarray(input_array, dtype=np.float32)
    attr = np.asarray(attribution, dtype=np.float64)
    if x.size == 0:
        raise InputError("input_array must be non-empty.")
    if attr.shape != x.shape:
        raise InputError(f"attribution shape {attr.shape} != input_array shape {x.shape}.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(attr)):
        raise InputError("input_array and attribution must contain only finite values.")
    if isinstance(n_random_trials, bool) or n_random_trials < 1:
        raise InputError("n_random_trials must be an integer >= 1.")

    fracs = [float(f) for f in fractions]
    if not fracs or any(not math.isfinite(f) or f <= 0.0 or f >= 1.0 for f in fracs):
        raise InputError("fractions must be non-empty and strictly within (0, 1).")

    if np.ndim(baseline) == 0:
        base_arr = np.full_like(x, float(np.asarray(baseline).item()), dtype=np.float32)
    else:
        base_arr = np.asarray(baseline, dtype=np.float32)
        if base_arr.shape != x.shape:
            raise InputError(f"baseline shape {base_arr.shape} != input_array shape {x.shape}.")
    if not np.all(np.isfinite(base_arr)):
        raise InputError("baseline must contain only finite values.")

    base_score = float(predict_fn(base_arr.copy()))
    if not math.isfinite(base_score):
        raise InputError(f"predict_fn returned non-finite baseline score {base_score!r}.")

    flat_x = x.reshape(-1)
    flat_b = base_arr.reshape(-1)
    flat_abs = np.abs(attr).reshape(-1)
    n_total = int(flat_x.size)
    order = np.argsort(-flat_abs, kind="mergesort")
    rng = np.random.default_rng(seed)

    points: list[DeletionFaithfulnessPoint] = []
    for frac in sorted(fracs):
        k = max(1, min(n_total, round(frac * n_total)))
        top_idx = order[:k]
        work = flat_b.copy()
        work[top_idx] = flat_x[top_idx]
        top_score = float(predict_fn(work.reshape(x.shape).copy()))
        if not math.isfinite(top_score):
            raise InputError("predict_fn returned a non-finite score during top-k insertion.")
        top_gain_abs = abs(top_score - base_score)

        rand_gains_abs: list[float] = []
        for _ in range(n_random_trials):
            r_idx = rng.choice(n_total, size=k, replace=False)
            rw = flat_b.copy()
            rw[r_idx] = flat_x[r_idx]
            rs = float(predict_fn(rw.reshape(x.shape).copy()))
            if not math.isfinite(rs):
                raise InputError(
                    "predict_fn returned a non-finite score during random-control insertion."
                )
            rand_gains_abs.append(abs(rs - base_score))

        mean_rand_abs = float(np.mean(rand_gains_abs))
        ratio = top_gain_abs / max(mean_rand_abs, 1e-12)
        points.append(
            DeletionFaithfulnessPoint(
                fraction=frac,
                top_attribution_abs_drop=top_gain_abs,
                random_control_abs_drop=mean_rand_abs,
                faithfulness_ratio=ratio,
            )
        )

    findings: list[Finding] = []
    if all(pt.faithfulness_ratio <= 1.0 for pt in points):
        findings.append(
            Finding(
                code="insertion_faithfulness_below_random",
                severity="warning",
                message=(
                    "Inserting top-attributed elements did not outperform matched random "
                    "controls at any evaluated fraction."
                ),
            )
        )

    return DeletionFaithfulnessResult(
        baseline_score=base_score,
        points=tuple(points),
        n_random_trials=n_random_trials,
        seed=seed,
        findings=tuple(findings),
    )


@dataclass(frozen=True, slots=True)
class BaselineFaithfulnessSummary:
    """Deletion and insertion faithfulness summary for one reference baseline strategy."""

    baseline_name: str
    deletion_auc_ratio: float
    insertion_auc_ratio: float
    deletion: DeletionFaithfulnessResult
    insertion: DeletionFaithfulnessResult

    def to_dict(self) -> dict[str, Any]:
        """Serialize baseline faithfulness summary to strict JSON."""
        return {
            "baseline_name": self.baseline_name,
            "deletion_auc_ratio": self.deletion_auc_ratio,
            "insertion_auc_ratio": self.insertion_auc_ratio,
            "deletion": self.deletion.to_dict(),
            "insertion": self.insertion.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class BaselineFaithfulnessComparison:
    """Cross-baseline comparison of deletion and insertion attribution faithfulness."""

    summaries: tuple[BaselineFaithfulnessSummary, ...]
    most_sensitive_baseline: str
    baseline_spread_deletion: float
    baseline_spread_insertion: float
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize cross-baseline faithfulness comparison to strict JSON."""
        return {
            "summaries": [s.to_dict() for s in self.summaries],
            "most_sensitive_baseline": self.most_sensitive_baseline,
            "baseline_spread_deletion": self.baseline_spread_deletion,
            "baseline_spread_insertion": self.baseline_spread_insertion,
            "findings": [f.to_dict() for f in self.findings],
        }


def compare_faithfulness_baselines(
    predict_fn: Callable[[NDArray[np.float32]], float],
    input_array: NDArray[Any],
    attribution: NDArray[Any],
    *,
    baselines: Sequence[str] = ("zero", "mean", "noise", "blur"),
    fractions: Sequence[float] = (0.05, 0.10, 0.20, 0.40),
    n_random_trials: int = 5,
    blur_radius: int = 1,
    seed: int = 0,
) -> BaselineFaithfulnessComparison:
    """Compare deletion and insertion faithfulness across ``zero/mean/noise/blur`` baselines.

    Caller arrays are never mutated. Pure NumPy (zero ``scipy`` required).
    """
    x = np.asarray(input_array, dtype=np.float32)
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise InputError("input_array must be non-empty and finite.")
    if not baselines:
        raise InputError("baselines must be non-empty.")

    rng = np.random.default_rng(seed)
    x_mean = float(np.mean(x))
    x_std = float(np.std(x))
    summaries: list[BaselineFaithfulnessSummary] = []

    for b_idx, b_name in enumerate(baselines):
        if b_name == "zero":
            b_arr: NDArray[np.float32] | float = 0.0
        elif b_name == "mean":
            b_arr = x_mean
        elif b_name == "noise":
            sd = x_std if x_std > 1e-8 else 1.0
            b_arr = rng.normal(loc=x_mean, scale=sd, size=x.shape).astype(np.float32)
        elif b_name == "blur":
            b_arr = _separable_box_blur(x, radius=blur_radius)
        else:
            raise InputError(
                f"Unsupported baseline {b_name!r}; expected one of 'zero', 'mean', 'noise', 'blur'."
            )

        d_res = evaluate_deletion_faithfulness(
            predict_fn,
            x,
            attribution,
            fractions=fractions,
            baseline=b_arr,
            n_random_trials=n_random_trials,
            seed=seed + b_idx * 17,
        )
        i_res = evaluate_insertion_faithfulness(
            predict_fn,
            x,
            attribution,
            fractions=fractions,
            baseline=b_arr,
            n_random_trials=n_random_trials,
            seed=seed + b_idx * 17 + 101,
        )
        d_auc = _trapezoid_auc(
            [p.fraction for p in d_res.points],
            [p.faithfulness_ratio for p in d_res.points],
        )
        i_auc = _trapezoid_auc(
            [p.fraction for p in i_res.points],
            [p.faithfulness_ratio for p in i_res.points],
        )
        summaries.append(
            BaselineFaithfulnessSummary(
                baseline_name=b_name,
                deletion_auc_ratio=d_auc,
                insertion_auc_ratio=i_auc,
                deletion=d_res,
                insertion=i_res,
            )
        )

    del_aucs = [s.deletion_auc_ratio for s in summaries]
    ins_aucs = [s.insertion_auc_ratio for s in summaries]
    best_s = max(summaries, key=lambda s: s.deletion_auc_ratio + s.insertion_auc_ratio)
    spread_del = float(max(del_aucs) - min(del_aucs)) if len(del_aucs) > 1 else 0.0
    spread_ins = float(max(ins_aucs) - min(ins_aucs)) if len(ins_aucs) > 1 else 0.0
    findings: list[Finding] = []
    if max(spread_del, spread_ins) >= 0.5:
        findings.append(
            Finding(
                code="attribution_baseline_sensitivity_detected",
                severity="warning",
                message=(
                    f"Faithfulness ratio varies across baselines (del spread={spread_del:.3f}, "
                    f"insertion spread={spread_ins:.3f}); report results across multiple "
                    "reference baselines."
                ),
            )
        )
    return BaselineFaithfulnessComparison(
        summaries=tuple(summaries),
        most_sensitive_baseline=best_s.baseline_name,
        baseline_spread_deletion=spread_del,
        baseline_spread_insertion=spread_ins,
        findings=tuple(findings),
    )
