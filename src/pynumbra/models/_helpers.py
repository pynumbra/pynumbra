# SPDX-License-Identifier: Apache-2.0
"""Internal helpers shared across PyNumbra model adapters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.image import SpatialImage
from pynumbra.errors import ContractViolationError, GeometryError, InputError
from pynumbra.models.contracts import ModelTask

__all__ = [
    "is_spatial_channel_collection",
    "matching_output_geometry",
    "parse_task",
    "require_aligned_channel",
    "restore_training_state",
    "snapshot_training_state",
    "stack_spatial_image_channels",
    "tensor_to_numpy",
    "upcast_if_low_precision",
]


def is_spatial_channel_collection(value: Any) -> bool:
    """Return ``True`` when ``value`` is a ``Mapping`` or non-string/bytes ``Sequence``."""
    return isinstance(value, Mapping) or (
        isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray)
    )


def require_aligned_channel(
    first: SpatialImage,
    other: SpatialImage,
    name: str,
    *,
    affine_atol: float = 1e-4,
) -> None:
    """Validate that ``other`` matches ``first`` in shape, axes, coordinate system, and affine."""
    fg = first.geometry
    og = other.geometry
    if fg.shape != og.shape or fg.axes != og.axes:
        raise GeometryError(
            f"channel geometry {(fg.shape, fg.axes)} does not match {name} {(og.shape, og.axes)}."
        )
    if fg.coordinate_system != og.coordinate_system:
        raise GeometryError(
            f"channel coordinate_system ({fg.coordinate_system}) does not match "
            f"{name} ({og.coordinate_system})."
        )
    if not np.allclose(fg.affine, og.affine, atol=affine_atol, rtol=0.0):
        raise GeometryError(
            f"{name} affine does not align with channel 0 within {affine_atol:g} mm."
        )


def stack_spatial_image_channels(
    image: Sequence[SpatialImage] | Mapping[str, SpatialImage],
    *,
    dtype: Any = np.float32,
    affine_atol: float = 1e-4,
) -> tuple[NDArray[Any], SpatialGeometry, str]:
    """Validate aligned ``Sequence``/``Mapping`` of ``SpatialImage``s and stack to ``(C, D, H, W)``.

    Mirrors :class:`~pynumbra.models.nnunet.NNUNetV2Adapter` channel validation
    semantics across all 3D adapters and analysis helpers. Per-channel
    :attr:`~pynumbra.core.image.SpatialImage.lineage` is intentionally omitted
    when stacking multi-channel collections so channel-0 provenance is not
    misattributed to other channels. When ``dtype`` is ``None``, NumPy result
    type promotion across channel arrays is preserved.
    """
    if isinstance(cast(Any, image), Mapping):
        mapping = cast(Mapping[str, SpatialImage], image)
        if not mapping:
            raise InputError("Channel mapping must contain at least one SpatialImage.")
        first: SpatialImage | None = None
        channel_arrays: list[NDArray[Any]] = []
        for key, value in mapping.items():
            if type(key) is not str or not key.strip():
                raise ContractViolationError("Channel mapping keys must be non-empty strings.")
            raw_value: Any = value
            if not isinstance(raw_value, SpatialImage):
                raise ContractViolationError(
                    f"Channel mapping value for {key!r} must be a SpatialImage."
                )
            if first is None:
                first = raw_value
            else:
                require_aligned_channel(
                    first, raw_value, f"channel {key!r}", affine_atol=affine_atol
                )
            channel_arrays.append(np.asarray(raw_value.array, dtype=dtype))
        assert first is not None
        stacked = np.stack(channel_arrays, axis=0)
        return stacked, first.geometry, "mapping"

    channels = list(cast(Sequence[SpatialImage], image))
    if not channels:
        raise InputError("Channel sequence must contain at least one SpatialImage.")
    first_channel: SpatialImage | None = None
    seq_arrays: list[NDArray[Any]] = []
    for idx, value in enumerate(channels):
        raw_entry: Any = value
        if not isinstance(raw_entry, SpatialImage):
            raise ContractViolationError(f"Channel sequence entry {idx} must be a SpatialImage.")
        if first_channel is None:
            first_channel = raw_entry
        elif idx > 0:
            require_aligned_channel(
                first_channel, raw_entry, f"channel index {idx}", affine_atol=affine_atol
            )
        seq_arrays.append(np.asarray(raw_entry.array, dtype=dtype))
    assert first_channel is not None
    stacked_seq = np.stack(seq_arrays, axis=0)
    return stacked_seq, first_channel.geometry, "sequence"


def parse_task(value: Any) -> ModelTask:
    """Parse a ``ModelTask`` enum or string, raising ``ContractViolationError`` on invalid input."""
    if isinstance(value, ModelTask):
        return value
    try:
        return ModelTask(value)
    except ValueError as exc:
        raise ContractViolationError(f"Unsupported ModelTask: {value!r}.") from exc


def matching_output_geometry(
    geometry: SpatialGeometry | None,
    output_map: Mapping[str, NDArray[Any]],
) -> SpatialGeometry | None:
    """Return ``geometry`` only when every output has a matching trailing 3D spatial shape."""
    if geometry is None or not output_map:
        return None
    for arr in output_map.values():
        if arr.ndim < 3 or tuple(int(d) for d in arr.shape[-3:]) != geometry.shape:
            return None
    return geometry


def upcast_if_low_precision(torch: Any, tensor: Any) -> Any:
    """Cast float16/bfloat16 tensors to float32 before softmax/sigmoid reductions."""
    t_dtype = getattr(tensor, "dtype", None)
    bf16 = getattr(torch, "bfloat16", None)
    fp16 = getattr(torch, "float16", None)
    if t_dtype is not None and (
        (bf16 is not None and t_dtype == bf16) or (fp16 is not None and t_dtype == fp16)
    ):
        return tensor.float()
    return tensor


def tensor_to_numpy(torch: Any, tensor: Any) -> NDArray[Any]:
    """Detach and convert a tensor to NumPy, casting bfloat16 to float32 first."""
    detached = tensor.detach()
    bf16 = getattr(torch, "bfloat16", None)
    if bf16 is not None and getattr(detached, "dtype", None) == bf16:
        detached = detached.float()
    return np.asarray(detached.cpu().numpy())


def snapshot_training_state(module: Any) -> list[tuple[Any, bool]]:
    """Snapshot per-submodule ``.training`` flags without clobbering mixed modes."""
    modules_fn: Any = getattr(module, "modules", None)
    if callable(modules_fn):
        submodules = cast(Sequence[Any], modules_fn())
        return [(sub, bool(getattr(sub, "training", False))) for sub in submodules]
    if hasattr(module, "training"):
        return [(module, bool(module.training))]
    return []


def restore_training_state(state: Sequence[tuple[Any, bool]]) -> None:
    """Restore per-submodule ``.training`` flags directly without recursive broadcast."""
    for sub, was_training in state:
        if hasattr(sub, "training"):
            sub.training = was_training
