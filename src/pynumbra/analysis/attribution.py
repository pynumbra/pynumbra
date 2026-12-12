# SPDX-License-Identifier: Apache-2.0
"""Gradient-based Integrated Gradients attribution with convergence diagnostics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pynumbra.analysis.contracts import AnalysisRequest, AnalysisResult
from pynumbra.core.findings import Finding
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import SpatialImage
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.models.contracts import ModelAdapter, ModelCapability, TargetSpec

__all__ = ["IntegratedGradientsPlugin", "integrated_gradients"]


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
