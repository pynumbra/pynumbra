# SPDX-License-Identifier: Apache-2.0
"""Deep channel diagnostics (dead/saturated units) and controlled channel ablations."""

from __future__ import annotations

import importlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.findings import Finding
from pynumbra.core.image import SpatialImage
from pynumbra.errors import (
    CapabilityError,
    ContractViolationError,
    InputError,
    UnsupportedInputError,
)
from pynumbra.models.contracts import (
    ModelAdapter,
    ModelCapability,
    PredictionBundle,
    TargetSpec,
)
from pynumbra.models.pytorch import PyTorchModelAdapter

__all__ = [
    "ChannelAblationEntry",
    "ChannelAblationResult",
    "ChannelDiagnostic",
    "ChannelDiagnosticsReport",
    "LayerChannelDiagnostics",
    "diagnose_layer_channels",
    "resolve_channel_axis",
    "run_channel_ablation",
]

ChannelAblationMode = Literal["zero", "mean"]


def resolve_channel_axis(
    bundle: PredictionBundle,
    output_name: str,
    arr: NDArray[Any],
    *,
    has_channel_axis: bool = True,
) -> int | None:
    """Resolve the channel axis for ``output_name`` explicitly without guessing 4D layouts."""
    if output_name in bundle.output_axes:
        axes = bundle.output_axes[output_name]
        if len(axes) != arr.ndim:
            raise ContractViolationError(
                f"PredictionBundle.output_axes[{output_name!r}] has {len(axes)} axes {axes}, "
                f"but output array has ndim={arr.ndim} (shape {arr.shape})."
            )
        return axes.index("channel") if "channel" in axes else None
    if not has_channel_axis:
        return None
    if arr.ndim in (2, 5):
        return 1
    if arr.ndim == 4:
        raise ContractViolationError(
            f"Ambiguous 4D output {output_name!r} with shape {arr.shape} lacks explicit "
            "output_axes metadata on PredictionBundle; cannot determine channel axis."
        )
    return None


def reduce_bundle_target(
    bundle: PredictionBundle,
    target: TargetSpec,
    *,
    has_channel_axis: bool = True,
) -> float:
    """Evaluate a deterministic scalar from a ``PredictionBundle`` according to ``TargetSpec``."""
    source_map = getattr(bundle, target.source)
    if target.output_name not in source_map:
        raise InputError(
            f"Target output {target.output_name!r} not present in bundle.{target.source}."
        )
    selected = np.asarray(source_map[target.output_name], dtype=np.float64)
    ch_axis = resolve_channel_axis(
        bundle, target.output_name, selected, has_channel_axis=has_channel_axis
    )

    if target.class_index is not None:
        if ch_axis is None:
            raise InputError(
                f"TargetSpec.class_index={target.class_index} requires a known channel axis, "
                f"got shape {selected.shape}."
            )
        if target.class_index >= selected.shape[ch_axis]:
            raise InputError(
                f"TargetSpec.class_index={target.class_index} out of bounds for "
                f"{selected.shape[ch_axis]} channels."
            )
        selected = np.take(selected, target.class_index, axis=ch_axis)
    elif ch_axis is not None and selected.shape[ch_axis] > 1:
        raise InputError(
            f"Ambiguous multi-channel output shape {selected.shape}: "
            "specify TargetSpec.class_index."
        )
    elif ch_axis is not None and selected.shape[ch_axis] == 1:
        selected = np.take(selected, 0, axis=ch_axis)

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
                f"TargetSpec.roi_mask shape {target.roi_mask.shape} != spatial {spatial.shape}."
            )
        vals = spatial[target.roi_mask]
    else:
        vals = selected

    if target.reduction == "mean":
        return float(np.mean(vals))
    if target.reduction == "sum":
        return float(np.sum(vals))
    raise InputError(f"Unsupported TargetSpec.reduction={target.reduction!r}.")


@dataclass(frozen=True)
class ChannelDiagnostic:
    """Per-channel summary statistics paired with dead/saturated health indicators."""

    channel_index: int
    mean: float
    std: float
    min: float
    max: float
    l2_norm: float
    zero_fraction: float
    is_dead: bool
    is_saturated: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize channel diagnostic summary to JSON."""
        return {
            "channel_index": self.channel_index,
            "mean": self.mean,
            "std": self.std,
            "min": self.min,
            "max": self.max,
            "l2_norm": self.l2_norm,
            "zero_fraction": self.zero_fraction,
            "is_dead": self.is_dead,
            "is_saturated": self.is_saturated,
        }


@dataclass(frozen=True)
class LayerChannelDiagnostics:
    """Channel-level activation health report for a single inspected module invocation."""

    layer_name: str
    call_index: int
    shape: tuple[int, ...]
    n_channels: int
    dead_channel_indices: tuple[int, ...]
    saturated_channel_indices: tuple[int, ...]
    channels: tuple[ChannelDiagnostic, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize layer channel diagnostics to JSON."""
        return {
            "layer_name": self.layer_name,
            "call_index": self.call_index,
            "shape": list(self.shape),
            "n_channels": self.n_channels,
            "dead_channel_indices": list(self.dead_channel_indices),
            "saturated_channel_indices": list(self.saturated_channel_indices),
            "channels": [ch.to_dict() for ch in self.channels],
        }


@dataclass(frozen=True)
class ChannelDiagnosticsReport:
    """Multi-layer channel health report under an explicit retention budget."""

    model_name: str
    layers: tuple[LayerChannelDiagnostics, ...]
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize full channel diagnostics report and findings to JSON."""
        return {
            "model_name": self.model_name,
            "layers": [layer.to_dict() for layer in self.layers],
            "findings": [f.to_dict() for f in self.findings],
        }


def diagnose_layer_channels(
    adapter: ModelAdapter,
    image: SpatialImage | NDArray[Any],
    layers: Sequence[str],
    *,
    dead_zero_fraction: float = 0.95,
    dead_std_tol: float = 1e-7,
    saturation_abs_limit: float = 1e3,
    max_retained_bytes: int = 64 * 1024 * 1024,
) -> ChannelDiagnosticsReport:
    """Inspect selected layers and detect dead or saturated channels per invocation.

    Uses :meth:`PyTorchModelAdapter.inspect` under an explicit memory budget. Raises
    :class:`~pynumbra.errors.CapabilityError` when activations cannot be inspected.
    """
    if ModelCapability.ACTIVATIONS not in adapter.capabilities() or not isinstance(
        adapter, PyTorchModelAdapter
    ):
        raise CapabilityError(
            "activations",
            adapter.spec.name,
            f"Adapter {adapter.spec.name!r} does not support channel diagnostics "
            "(requires ModelCapability.ACTIVATIONS).",
        )
    if not (0.0 <= dead_zero_fraction <= 1.0):
        raise ContractViolationError("dead_zero_fraction must lie in [0.0, 1.0].")
    if dead_std_tol < 0.0 or saturation_abs_limit <= 0.0:
        raise ContractViolationError("dead_std_tol must be >= 0 and saturation_abs_limit > 0.")

    insp = adapter.inspect(
        image,
        layers=layers,
        retain_arrays=True,
        max_retained_bytes=max_retained_bytes,
    )
    findings = list(insp.warnings)
    layer_reports: list[LayerChannelDiagnostics] = []

    for act in insp.activations:
        if act.array is None:
            continue
        arr = np.asarray(act.array)
        if arr.ndim < 2 or arr.shape[1] < 1:
            findings.append(
                Finding(
                    code="channel_axis_unavailable",
                    severity="info",
                    message=(
                        f"Activation {act.layer_name!r} with shape {act.shape} has no "
                        "2D+ channel axis and was skipped from channel diagnostics."
                    ),
                )
            )
            continue

        n_ch = int(arr.shape[1])
        ch_diags: list[ChannelDiagnostic] = []
        dead_idx: list[int] = []
        sat_idx: list[int] = []
        for c_idx in range(n_ch):
            ch_arr = np.asarray(arr[:, c_idx], dtype=np.float64)
            finite = ch_arr[np.isfinite(ch_arr)]
            if finite.size == 0:
                mean_v = std_v = min_v = max_v = l2_v = zero_f = 0.0
                is_dead = False
                is_sat = True
            else:
                mean_v = float(np.mean(finite))
                std_v = float(np.std(finite))
                min_v = float(np.min(finite))
                max_v = float(np.max(finite))
                l2_v = float(np.linalg.norm(finite))
                zero_f = float(np.count_nonzero(finite == 0.0) / finite.size)
                is_dead = zero_f >= dead_zero_fraction or (
                    abs(mean_v) <= dead_std_tol and std_v <= dead_std_tol
                )
                is_sat = max(abs(min_v), abs(max_v)) >= saturation_abs_limit

            if is_dead:
                dead_idx.append(c_idx)
            if is_sat:
                sat_idx.append(c_idx)
            ch_diags.append(
                ChannelDiagnostic(
                    channel_index=c_idx,
                    mean=mean_v,
                    std=std_v,
                    min=min_v,
                    max=max_v,
                    l2_norm=l2_v,
                    zero_fraction=zero_f,
                    is_dead=is_dead,
                    is_saturated=is_sat,
                )
            )

        if dead_idx:
            findings.append(
                Finding(
                    code="dead_channels_detected",
                    severity="info",
                    message=f"Layer {act.layer_name!r} has {len(dead_idx)}/{n_ch} dead channel(s).",
                )
            )
        if sat_idx:
            findings.append(
                Finding(
                    code="saturated_channels_detected",
                    severity="warning",
                    message=(
                        f"Layer {act.layer_name!r} has {len(sat_idx)}/{n_ch} saturated channel(s)."
                    ),
                )
            )

        layer_reports.append(
            LayerChannelDiagnostics(
                layer_name=act.layer_name,
                call_index=act.call_index,
                shape=act.shape,
                n_channels=n_ch,
                dead_channel_indices=tuple(dead_idx),
                saturated_channel_indices=tuple(sat_idx),
                channels=tuple(ch_diags),
            )
        )

    return ChannelDiagnosticsReport(
        model_name=adapter.spec.name,
        layers=tuple(layer_reports),
        findings=tuple(findings),
    )


@dataclass(frozen=True)
class ChannelAblationEntry:
    """Target prediction shift measured when ablating one channel (or channel group)."""

    channels: tuple[int, ...]
    ablated_scalar: float
    target_delta: float
    control_delta_mean: float | None = None
    control_delta_std: float | None = None
    delta_vs_control: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize channel ablation entry to JSON."""
        return {
            "channels": list(self.channels),
            "ablated_scalar": self.ablated_scalar,
            "target_delta": self.target_delta,
            "control_delta_mean": self.control_delta_mean,
            "control_delta_std": self.control_delta_std,
            "delta_vs_control": self.delta_vs_control,
        }


@dataclass(frozen=True)
class ChannelAblationResult:
    """Controlled channel ablation result on a single PyTorch layer and case."""

    model_name: str
    layer_name: str
    mode: ChannelAblationMode
    baseline_scalar: float
    n_channels: int
    entries: tuple[ChannelAblationEntry, ...]
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize channel ablation summary and entries to JSON."""
        return {
            "model_name": self.model_name,
            "layer_name": self.layer_name,
            "mode": self.mode,
            "baseline_scalar": self.baseline_scalar,
            "n_channels": self.n_channels,
            "entries": [e.to_dict() for e in self.entries],
            "findings": [f.to_dict() for f in self.findings],
        }


def run_channel_ablation(
    adapter: ModelAdapter,
    image: SpatialImage | NDArray[Any],
    layer_name: str,
    target: TargetSpec,
    *,
    channels: Sequence[int | Sequence[int]] | None = None,
    mode: ChannelAblationMode = "zero",
    matched_random_controls: int = 0,
    seed: int = 0,
) -> ChannelAblationResult:
    """Measure target scalar shifts when ablating selected channels at ``layer_name``.

    Runs under ``torch.no_grad()`` using a temporary forward hook that guarantees
    hook detachment in a ``finally`` block without mutating model weights.
    """
    if ModelCapability.ACTIVATIONS not in adapter.capabilities() or not isinstance(
        adapter, PyTorchModelAdapter
    ):
        raise CapabilityError(
            "activations",
            adapter.spec.name,
            f"Adapter {adapter.spec.name!r} does not support channel ablation "
            "(requires ModelCapability.ACTIVATIONS).",
        )
    adapter.spec.require(ModelCapability.PREDICT)
    if target.source == "logits":
        adapter.spec.require(ModelCapability.LOGITS)
    elif target.source == "probabilities":
        adapter.spec.require(ModelCapability.PROBABILITIES)
    if mode not in {"zero", "mean"}:
        raise ContractViolationError(f"mode must be 'zero' or 'mean', got {mode!r}.")
    if isinstance(matched_random_controls, bool) or matched_random_controls < 0:
        raise ContractViolationError("matched_random_controls must be >= 0.")

    named_mods = dict(adapter.module.named_modules())
    if not layer_name or layer_name not in named_mods:
        raise InputError(
            f"Unknown module layer_name={layer_name!r} on model {adapter.spec.name!r}."
        )
    submod = named_mods[layer_name]

    # Inspect layer shape cleanly first to determine channel count.
    probe = adapter.inspect(image, layers=[layer_name], retain_arrays=False)
    if not probe.activations:
        raise InputError(f"Layer {layer_name!r} was not executed during forward pass.")
    act0 = probe.activations[0]
    if len(act0.shape) < 2 or act0.shape[1] < 1:
        raise InputError(
            f"Layer {layer_name!r} output shape {act0.shape} lacks a 2D+ channel dimension."
        )
    n_channels = int(act0.shape[1])
    baseline_scalar = reduce_bundle_target(probe.prediction, target)

    groups: list[tuple[int, ...]] = []
    if channels is None:
        groups = [(c,) for c in range(n_channels)]
    else:
        if not channels:
            raise InputError("channels sequence must not be empty when provided.")
        for item in channels:
            raw_item: Any = item
            if isinstance(raw_item, bool | np.bool_):
                raise InputError(f"Channel index must be an integer, not bool ({raw_item!r}).")
            if isinstance(raw_item, int | np.integer):
                grp = (int(cast(int | np.integer[Any], raw_item)),)
            elif isinstance(raw_item, str | bytes | bytearray):
                raise InputError(
                    f"Channel ablation group must be a sequence of integers, got {raw_item!r}."
                )
            else:
                raw_grp = list(cast(Sequence[Any], raw_item))
                if not raw_grp:
                    raise InputError(
                        "Channel ablation group must contain at least one channel index."
                    )
                parsed_grp: list[int] = []
                for c_item in raw_grp:
                    if isinstance(c_item, bool | np.bool_):
                        raise InputError(
                            f"Channel index must be an integer, not bool ({c_item!r})."
                        )
                    if not isinstance(c_item, int | np.integer):
                        raise InputError(f"Channel index must be an integer, got {c_item!r}.")
                    parsed_grp.append(int(cast(int | np.integer[Any], c_item)))
                grp = tuple(parsed_grp)
            for c in grp:
                if not (0 <= c < n_channels):
                    raise InputError(f"Channel index {c} out of range [0, {n_channels}).")
            groups.append(tuple(sorted(set(grp))))

    torch = importlib.import_module("torch")

    def _ablate_tensor(tensor: Any, ch_group: tuple[int, ...]) -> Any:
        out_t = tensor.clone()
        if out_t.ndim >= 2:
            if mode == "zero":
                out_t[:, list(ch_group)] = 0.0
            else:
                dims = (0, *range(2, out_t.ndim))
                ch_means = out_t[:, list(ch_group)].mean(dim=dims, keepdim=True)
                out_t[:, list(ch_group)] = ch_means
        return out_t

    def _run_with_ablation(ch_group: tuple[int, ...]) -> float:
        def _ablate_hook(_mod: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
            if isinstance(output, torch.Tensor):
                return _ablate_tensor(output, ch_group)
            if isinstance(output, tuple | list):
                seq = cast(tuple[Any, ...] | list[Any], output)
                if len(seq) > 0 and isinstance(seq[0], torch.Tensor):
                    out_t = _ablate_tensor(seq[0], ch_group)
                    seq_type = cast(Any, type(seq))
                    if isinstance(seq, tuple) and hasattr(seq, "_fields"):
                        return seq_type._make((out_t, *seq[1:]))
                    return seq_type((out_t, *seq[1:]))
            raise UnsupportedInputError(
                f"Channel ablation on layer {layer_name!r} requires a torch.Tensor or a "
                f"tuple/list with a primary torch.Tensor at index 0, "
                f"got {type(cast(Any, output)).__name__}."
            )

        handle = submod.register_forward_hook(_ablate_hook)
        try:
            bundle = adapter.predict(image)
        finally:
            handle.remove()
        return reduce_bundle_target(bundle, target)

    rng = np.random.default_rng(seed)
    all_idx = np.arange(n_channels, dtype=np.int64)
    entries: list[ChannelAblationEntry] = []

    for grp in groups:
        abl_scalar = _run_with_ablation(grp)
        t_delta = abl_scalar - baseline_scalar

        ctrl_mean: float | None = None
        ctrl_std: float | None = None
        d_vs_ctrl: float | None = None
        if matched_random_controls > 0 and n_channels > len(grp):
            pool = np.array([c for c in all_idx if c not in grp], dtype=np.int64)
            src_pool = pool if pool.size >= len(grp) else all_idx
            ctrl_deltas: list[float] = []
            for _ in range(matched_random_controls):
                perm = rng.permutation(src_pool.size)[: len(grp)]
                ctrl_grp = tuple(int(src_pool[int(i)]) for i in perm)
                c_scalar = _run_with_ablation(ctrl_grp)
                ctrl_deltas.append(c_scalar - baseline_scalar)
            ctrl_mean = float(np.mean(ctrl_deltas))
            ctrl_std = float(np.std(ctrl_deltas))
            d_vs_ctrl = t_delta - ctrl_mean

        if not math.isfinite(t_delta):
            raise ContractViolationError(
                "Non-finite target_delta produced during channel ablation."
            )
        entries.append(
            ChannelAblationEntry(
                channels=grp,
                ablated_scalar=abl_scalar,
                target_delta=t_delta,
                control_delta_mean=ctrl_mean,
                control_delta_std=ctrl_std,
                delta_vs_control=d_vs_ctrl,
            )
        )

    findings = (
        Finding(
            code="channel_ablation_single_case",
            severity="info",
            message=(
                "Channel ablation measures single-case functional sensitivity; aggregate across "
                "independent held-out cases before generalizing feature claims."
            ),
        ),
    )
    return ChannelAblationResult(
        model_name=adapter.spec.name,
        layer_name=layer_name,
        mode=mode,
        baseline_scalar=baseline_scalar,
        n_channels=n_channels,
        entries=tuple(entries),
        findings=findings,
    )
