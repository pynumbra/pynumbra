# SPDX-License-Identifier: Apache-2.0
"""Controlled occlusion interventions with matched random spatial controls."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pynumbra.analysis.contracts import AnalysisRequest, AnalysisResult
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import SpatialImage
from pynumbra.errors import CapabilityError, ContractViolationError, InputError
from pynumbra.models.contracts import ModelAdapter, ModelCapability, PredictionBundle, TargetSpec

__all__ = ["OcclusionInterventionPlugin", "run_occlusion_intervention"]


def _extract_target_scalar(
    bundle: PredictionBundle,
    target: TargetSpec,
    *,
    has_channel_axis: bool = True,
) -> float:
    """Extract the scalar target defined by ``target`` from a :class:`PredictionBundle`."""
    if target.source == "logits":
        bucket = bundle.logits
    elif target.source == "probabilities":
        bucket = bundle.probabilities
    else:
        bucket = bundle.continuous_maps

    if target.output_name not in bucket:
        raise CapabilityError(
            target.source,
            bundle.model_name,
            f"PredictionBundle has no output {target.output_name!r} under '{target.source}'.",
        )

    selected = np.asarray(bucket[target.output_name], dtype=np.float64)
    if target.class_index is not None:
        if selected.ndim < 2:
            raise InputError(
                f"TargetSpec.class_index={target.class_index} requires a channel axis "
                f"(ndim >= 2), got shape {selected.shape}."
            )
        if target.class_index >= selected.shape[1]:
            raise InputError(
                f"TargetSpec.class_index={target.class_index} out of bounds for "
                f"channel count {selected.shape[1]}."
            )
        selected = selected[:, target.class_index]
    elif has_channel_axis and selected.ndim >= 2 and selected.shape[1] > 1:
        raise InputError(
            f"Ambiguous multi-channel output shape {selected.shape}: "
            "specify TargetSpec.class_index."
        )
    elif has_channel_axis and selected.ndim >= 2 and selected.shape[1] == 1:
        selected = selected[:, 0]

    if target.reduction == "voxel":
        spatial = selected[0] if selected.ndim == 4 and selected.shape[0] == 1 else selected
        if spatial.ndim != 3:
            raise InputError(
                f"TargetSpec.reduction='voxel' requires 3D spatial shape, got {spatial.shape}."
            )
        assert target.voxel_index is not None
        si, ri, ci = target.voxel_index
        if not (
            0 <= si < spatial.shape[0] and 0 <= ri < spatial.shape[1] and 0 <= ci < spatial.shape[2]
        ):
            raise InputError(
                f"TargetSpec.voxel_index={target.voxel_index} out of bounds for {spatial.shape}."
            )
        return float(spatial[si, ri, ci])

    if target.roi_mask is not None:
        spatial = selected[0] if selected.ndim == 4 and selected.shape[0] == 1 else selected
        if spatial.shape != target.roi_mask.shape:
            raise InputError(
                f"TargetSpec.roi_mask shape {target.roi_mask.shape} does not match "
                f"spatial output shape {spatial.shape}."
            )
        vals = spatial[target.roi_mask]
        return float(np.mean(vals) if target.reduction == "mean" else np.sum(vals))

    return float(np.mean(selected) if target.reduction == "mean" else np.sum(selected))


def _apply_mask(
    image: SpatialImage | NDArray[Any],
    base_arr: NDArray[Any],
    mask: NDArray[np.bool_],
    fill_value: float,
) -> SpatialImage | NDArray[Any]:
    perturbed = np.array(base_arr, copy=True)
    if perturbed.shape == mask.shape:
        perturbed[mask] = fill_value
    else:
        perturbed[..., mask] = fill_value

    if isinstance(image, SpatialImage):
        return SpatialImage(
            array=perturbed,
            geometry=image.geometry,
            intensity_unit=image.intensity_unit,
            lineage=image.lineage,
        )
    return perturbed


def run_occlusion_intervention(
    adapter: ModelAdapter,
    image: SpatialImage | NDArray[Any],
    target: TargetSpec,
    occlusion_mask: NDArray[np.bool_],
    *,
    fill_value: float = 0.0,
    matched_random_controls: int = 0,
    seed: int = 0,
    case_ref: CaseRef | None = None,
) -> AnalysisResult:
    """Run controlled spatial occlusion with optional size-matched random controls.

    Works uniformly across black-box (`CallableModelAdapter`) and white-box
    (`PyTorchModelAdapter`) models because only forward prediction is required.

    Parameters
    ----------
    adapter : ModelAdapter
        Model adapter supporting ``ModelCapability.PREDICT``.
    image : SpatialImage | ndarray
        Baseline volumetric input.
    target : TargetSpec
        Explicit target scalar to compare between baseline and occluded runs.
    occlusion_mask : ndarray
        Boolean mask selecting voxels replaced by ``fill_value``. Must be non-empty and
        match the spatial dimensions of ``image``.
    fill_value : float, optional
        Constant intensity replacing occluded voxels. Defaults to ``0.0``.
    matched_random_controls : int, optional
        Number of equal-cardinality random spatial masks evaluated as negative controls.
        Defaults to ``0``.
    seed : int, optional
        Deterministic NumPy RNG seed for control sampling. Defaults to ``0``.
    case_ref : CaseRef | None, optional
        Optional pseudonymous case reference.
    """
    adapter.spec.require(ModelCapability.PREDICT)
    if target.source == "logits":
        adapter.spec.require(ModelCapability.LOGITS)
    elif target.source == "probabilities":
        adapter.spec.require(ModelCapability.PROBABILITIES)

    fill = float(fill_value)
    if not math.isfinite(fill):
        raise ContractViolationError(f"fill_value must be finite, got {fill_value}.")
    if matched_random_controls < 0:
        raise ContractViolationError(
            f"matched_random_controls must be >= 0, got {matched_random_controls}."
        )

    mask = np.asarray(occlusion_mask)
    if mask.dtype != np.dtype(np.bool_):
        raise ContractViolationError(f"occlusion_mask must have bool dtype, got {mask.dtype}.")
    k_voxels = int(np.count_nonzero(mask))
    if k_voxels == 0:
        raise ContractViolationError("occlusion_mask must contain at least one True voxel.")

    base_arr = np.asarray(image.array if isinstance(image, SpatialImage) else image)
    if base_arr.ndim < 3 or (mask.shape != base_arr.shape and mask.shape != base_arr.shape[-3:]):
        raise InputError(
            f"occlusion_mask shape {mask.shape} is incompatible with input shape {base_arr.shape}."
        )

    has_ch = "channel" in adapter.spec.input_axes
    base_bundle = adapter.predict(image, case_ref=case_ref)
    s_base = _extract_target_scalar(base_bundle, target, has_channel_axis=has_ch)

    occ_input = _apply_mask(image, base_arr, mask, fill)
    occ_bundle = adapter.predict(occ_input, case_ref=case_ref)
    s_occ = _extract_target_scalar(occ_bundle, target, has_channel_axis=has_ch)
    delta = s_occ - s_base

    metrics: dict[str, float] = {
        "baseline_target": s_base,
        "occluded_target": s_occ,
        "target_delta": delta,
        "abs_target_delta": abs(delta),
        "occluded_voxels": float(k_voxels),
    }

    if matched_random_controls > 0:
        rng = np.random.default_rng(seed)
        flat_mask = mask.ravel()
        outside_idx = np.flatnonzero(~flat_mask)
        pool = outside_idx if len(outside_idx) >= k_voxels else np.arange(flat_mask.size)
        ctrl_deltas = np.empty(matched_random_controls, dtype=np.float64)

        for idx in range(matched_random_controls):
            chosen = rng.choice(pool, size=k_voxels, replace=False)
            ctrl_mask = np.zeros(flat_mask.size, dtype=np.bool_)
            ctrl_mask[chosen] = True
            ctrl_input = _apply_mask(image, base_arr, ctrl_mask.reshape(mask.shape), fill)
            ctrl_bundle = adapter.predict(ctrl_input, case_ref=case_ref)
            s_ctrl = _extract_target_scalar(ctrl_bundle, target, has_channel_axis=has_ch)
            ctrl_deltas[idx] = s_ctrl - s_base

        ctrl_mean = float(np.mean(ctrl_deltas))
        ctrl_std = float(np.std(ctrl_deltas))
        metrics["control_delta_mean"] = ctrl_mean
        metrics["control_delta_std"] = ctrl_std
        metrics["delta_vs_control"] = delta - ctrl_mean

    request = AnalysisRequest(
        method="intervention.occlusion",
        target=target,
        parameters={
            "fill_value": fill,
            "matched_random_controls": matched_random_controls,
            "occluded_voxels": k_voxels,
        },
        seed=seed,
        case_ref=case_ref,
        baseline_description=f"constant:{fill}",
    )
    return AnalysisResult(
        request=request,
        metrics=metrics,
        units=f"delta_{target.source}",
        assumptions=(
            "Constant-fill occlusion can push perturbed inputs outside the training distribution.",
            "Compare target_delta against matched random spatial controls before "
            "inferring specificity.",
        ),
        metadata={"model_name": adapter.spec.name, "adapter": adapter.spec.adapter},
    )


class OcclusionInterventionPlugin:
    """Plugin wrapper exposing :func:`run_occlusion_intervention` as an :class:`AnalysisPlugin`."""

    @property
    def name(self) -> str:
        """Canonical method identifier."""
        return "intervention.occlusion"

    def required_capabilities(self) -> frozenset[ModelCapability]:
        """Require only forward prediction capability."""
        return frozenset({ModelCapability.PREDICT})

    def run(
        self,
        adapter: ModelAdapter,
        image: SpatialImage | NDArray[Any],
        request: AnalysisRequest,
        *,
        occlusion_mask: NDArray[np.bool_] | None = None,
    ) -> AnalysisResult:
        """Execute occlusion intervention using ``occlusion_mask`` and ``request.parameters``."""
        if occlusion_mask is None:
            raise ContractViolationError(
                "OcclusionInterventionPlugin.run requires an explicit boolean occlusion_mask."
            )
        raw_fill = request.parameters.get("fill_value", 0.0)
        raw_ctrls = request.parameters.get("matched_random_controls", 0)
        fill = float(raw_fill) if isinstance(raw_fill, int | float) else 0.0
        ctrls = int(raw_ctrls) if isinstance(raw_ctrls, int | float) else 0
        return run_occlusion_intervention(
            adapter,
            image,
            request.target,
            occlusion_mask,
            fill_value=fill,
            matched_random_controls=ctrls,
            seed=request.seed,
            case_ref=request.case_ref,
        )
