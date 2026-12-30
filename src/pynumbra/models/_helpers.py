# SPDX-License-Identifier: Apache-2.0
"""Internal helpers shared across PyNumbra model adapters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.geometry import SpatialGeometry
from pynumbra.errors import ContractViolationError
from pynumbra.models.contracts import ModelTask

__all__ = [
    "matching_output_geometry",
    "parse_task",
    "restore_training_state",
    "snapshot_training_state",
    "tensor_to_numpy",
    "upcast_if_low_precision",
]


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
