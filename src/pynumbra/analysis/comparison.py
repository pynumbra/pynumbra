# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-vs-checkpoint prediction parity and CKA layer representation comparison."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pynumbra.analysis.channels import reduce_bundle_target, resolve_channel_axis
from pynumbra.analysis.representation import linear_cka
from pynumbra.core.findings import Finding
from pynumbra.core.image import SpatialImage
from pynumbra.errors import CapabilityError, ContractViolationError, InputError
from pynumbra.models.contracts import ModelAdapter, ModelCapability, TargetSpec

__all__ = [
    "CheckpointComparisonResult",
    "compare_model_adapters",
]


@dataclass(frozen=True)
class CheckpointComparisonResult:
    """Comparison of predictions, target scalars, and CKA layer geometry across two models."""

    model_a_name: str
    model_b_name: str
    output_name: str
    prediction_max_abs_diff: float
    prediction_mean_abs_diff: float
    prediction_dice: float | None
    target_scalar_a: float | None
    target_scalar_b: float | None
    target_delta: float | None
    layer_cka: Mapping[str, float]
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize checkpoint comparison summary to a JSON dictionary."""
        return {
            "model_a_name": self.model_a_name,
            "model_b_name": self.model_b_name,
            "output_name": self.output_name,
            "prediction_max_abs_diff": self.prediction_max_abs_diff,
            "prediction_mean_abs_diff": self.prediction_mean_abs_diff,
            "prediction_dice": self.prediction_dice,
            "target_scalar_a": self.target_scalar_a,
            "target_scalar_b": self.target_scalar_b,
            "target_delta": self.target_delta,
            "layer_cka": dict(sorted(self.layer_cka.items())),
            "findings": [f.to_dict() for f in self.findings],
        }


def _select_shared_output(
    bundle_a: Any,
    bundle_b: Any,
    output_name: str | None,
) -> tuple[str, NDArray[np.float64], NDArray[np.float64], bool, bool]:
    """Return ``(output_name, arr_a, arr_b, is_prob_or_mask, is_binary_mask)``."""
    for bucket, is_prob_or_mask, is_binary_mask in (
        ("probabilities", True, False),
        ("logits", False, False),
        ("continuous_maps", False, False),
        ("masks", True, True),
    ):
        map_a: Mapping[str, Any] = getattr(bundle_a, bucket)
        map_b: Mapping[str, Any] = getattr(bundle_b, bucket)
        if output_name is not None:
            if output_name in map_a and output_name in map_b:
                arr_a = np.asarray(map_a[output_name], dtype=np.float64)
                arr_b = np.asarray(map_b[output_name], dtype=np.float64)
                return output_name, arr_a, arr_b, is_prob_or_mask, is_binary_mask
        else:
            shared = sorted(set(map_a.keys()) & set(map_b.keys()))
            if shared:
                key = shared[0]
                arr_a = np.asarray(map_a[key], dtype=np.float64)
                arr_b = np.asarray(map_b[key], dtype=np.float64)
                return key, arr_a, arr_b, is_prob_or_mask, is_binary_mask
    raise InputError(
        "No matching output arrays found between model_a and model_b PredictionBundles."
    )


def _foreground_mask(
    bundle: Any,
    output_name: str,
    arr: NDArray[np.float64],
    *,
    is_binary_mask: bool,
) -> NDArray[np.bool_]:
    if is_binary_mask:
        return np.asarray(arr >= 0.5, dtype=np.bool_)
    ch_axis = resolve_channel_axis(bundle, output_name, arr, has_channel_axis=True)
    if ch_axis is not None and arr.shape[ch_axis] >= 2:
        return np.asarray(np.argmax(arr, axis=ch_axis) > 0, dtype=np.bool_)
    return np.asarray(arr >= 0.5, dtype=np.bool_)


def compare_model_adapters(
    adapter_a: ModelAdapter,
    adapter_b: ModelAdapter,
    image: SpatialImage | NDArray[Any],
    *,
    output_name: str | None = None,
    target: TargetSpec | None = None,
    layers: Sequence[str] | None = None,
    max_retained_bytes: int = 64 * 1024 * 1024,
    max_cka_samples: int = 512,
) -> CheckpointComparisonResult:
    """Compare predictions, target scalars, and layer CKA geometry between two models.

    When ``layers`` is provided, both adapters must declare
    :attr:`~pynumbra.models.contracts.ModelCapability.ACTIVATIONS`; otherwise
    :class:`~pynumbra.errors.CapabilityError` is raised loudly.
    """
    if max_cka_samples < 4:
        raise ContractViolationError(f"max_cka_samples must be >= 4, got {max_cka_samples}.")
    layer_list: list[str] | None = None
    if layers is not None:
        layer_list = list(layers)
        if not layer_list:
            raise InputError("layers must not be empty when provided.")
        for _label, adp in (("model_a", adapter_a), ("model_b", adapter_b)):
            if ModelCapability.ACTIVATIONS not in adp.capabilities():
                raise CapabilityError(
                    "activations",
                    adp.spec.name,
                    f"{adp.spec.name!r} does not support layer inspection for CKA.",
                )
    for adp in (adapter_a, adapter_b):
        adp.spec.require(ModelCapability.PREDICT)
        if target is not None:
            if target.source == "logits":
                adp.spec.require(ModelCapability.LOGITS)
            elif target.source == "probabilities":
                adp.spec.require(ModelCapability.PROBABILITIES)

    pred_a = adapter_a.predict(image)
    pred_b = adapter_b.predict(image)
    out_key, arr_a, arr_b, is_prob_or_mask, is_binary_mask = _select_shared_output(
        pred_a, pred_b, output_name
    )
    if arr_a.shape != arr_b.shape:
        raise ContractViolationError(
            f"Shared output {out_key!r} shape mismatch: {arr_a.shape} vs {arr_b.shape}."
        )

    diff = np.abs(arr_a - arr_b)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))

    pred_dice: float | None = None
    if is_prob_or_mask:
        if not is_binary_mask:
            ch_a = resolve_channel_axis(pred_a, out_key, arr_a, has_channel_axis=True)
            ch_b = resolve_channel_axis(pred_b, out_key, arr_b, has_channel_axis=True)
            if ch_a != ch_b:
                raise ContractViolationError(
                    f"Shared output {out_key!r} channel axis mismatch: {ch_a} vs {ch_b}."
                )
        m_a = _foreground_mask(pred_a, out_key, arr_a, is_binary_mask=is_binary_mask)
        m_b = _foreground_mask(pred_b, out_key, arr_b, is_binary_mask=is_binary_mask)
        denom = int(np.count_nonzero(m_a)) + int(np.count_nonzero(m_b))
        if denom > 0:
            inter = int(np.count_nonzero(m_a & m_b))
            pred_dice = (2.0 * inter) / denom
        else:
            pred_dice = 1.0

    t_a: float | None = None
    t_b: float | None = None
    t_delta: float | None = None
    if target is not None:
        t_a = reduce_bundle_target(pred_a, target)
        t_b = reduce_bundle_target(pred_b, target)
        t_delta = t_b - t_a

    layer_cka: dict[str, float] = {}
    findings: list[Finding] = []
    if layer_list is not None:
        insp_a = adapter_a.inspect(
            image, layers=layer_list, retain_arrays=True, max_retained_bytes=max_retained_bytes
        )
        insp_b = adapter_b.inspect(
            image, layers=layer_list, retain_arrays=True, max_retained_bytes=max_retained_bytes
        )
        findings.extend(insp_a.warnings)
        findings.extend(insp_b.warnings)

        by_a = {(a.layer_name, a.call_index): a for a in insp_a.activations}
        by_b = {(b.layer_name, b.call_index): b for b in insp_b.activations}
        for key in sorted(set(by_a.keys()) & set(by_b.keys())):
            act_a = by_a[key]
            act_b = by_b[key]
            if act_a.array is None or act_b.array is None:
                continue
            a_np = np.asarray(act_a.array, dtype=np.float64)
            b_np = np.asarray(act_b.array, dtype=np.float64)
            # Represent spatial positions as samples when N_batch == 1 and ndim >= 3
            if a_np.shape[0] == 1 and a_np.ndim >= 3 and b_np.shape[0] == 1 and b_np.ndim >= 3:
                x_mat = a_np[0].reshape(a_np.shape[1], -1).T
                y_mat = b_np[0].reshape(b_np.shape[1], -1).T
            else:
                x_mat = a_np.reshape(a_np.shape[0], -1)
                y_mat = b_np.reshape(b_np.shape[0], -1)

            if x_mat.shape[0] != y_mat.shape[0] or x_mat.shape[0] < 4:
                findings.append(
                    Finding(
                        code="cka_skipped_insufficient_samples",
                        severity="info",
                        message=(
                            f"Skipped CKA for {key[0]}#{key[1]}: sample counts "
                            f"{x_mat.shape[0]} vs {y_mat.shape[0]}."
                        ),
                    )
                )
                continue
            if x_mat.shape[0] > max_cka_samples:
                idx = np.linspace(0, x_mat.shape[0] - 1, max_cka_samples, dtype=np.int64)
                x_mat = x_mat[idx]
                y_mat = y_mat[idx]
                findings.append(
                    Finding(
                        code="cka_spatial_subsampled",
                        severity="info",
                        message=(
                            f"Subsampled {key[0]}#{key[1]} to {max_cka_samples} spatial positions "
                            "for bounded O(N^2) debiased CKA."
                        ),
                    )
                )
            try:
                cka_res = linear_cka(x_mat, y_mat, debiased=True)
                label_key = key[0] if key[1] == 0 else f"{key[0]}#{key[1]}"
                layer_cka[label_key] = cka_res.score
            except ContractViolationError:
                findings.append(
                    Finding(
                        code="cka_skipped_degenerate_layer",
                        severity="info",
                        message=f"Skipped CKA for {key[0]}#{key[1]} due to zero-variance features.",
                    )
                )

    return CheckpointComparisonResult(
        model_a_name=adapter_a.spec.name,
        model_b_name=adapter_b.spec.name,
        output_name=out_key,
        prediction_max_abs_diff=max_abs,
        prediction_mean_abs_diff=mean_abs,
        prediction_dice=pred_dice,
        target_scalar_a=t_a,
        target_scalar_b=t_b,
        target_delta=t_delta,
        layer_cka=MappingProxyType(layer_cka),
        findings=tuple(findings),
    )
