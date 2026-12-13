# SPDX-License-Identifier: Apache-2.0
"""Optional MONAI 3D sliding-window segmentation/inference adapter."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import JSONValue, ProcessingStep, SpatialImage
from pynumbra.errors import ContractViolationError, InputError, UnsupportedInputError
from pynumbra.models.contracts import (
    GradientResult,
    InspectionResult,
    ModelCapability,
    ModelSpec,
    ModelTask,
    PredictionBundle,
    TargetSpec,
)

__all__ = ["MonaiSlidingWindowAdapter"]

OutputKind = Literal["logits", "probabilities", "continuous_maps"]
BlendMode = Literal["constant", "gaussian"]
DTypeName = Literal["float32", "float64"]


def _import_monai() -> tuple[Any, Any]:
    try:
        torch = importlib.import_module("torch")
        importlib.import_module("monai")
        inferers = importlib.import_module("monai.inferers")
        return torch, inferers
    except ImportError as exc:
        raise UnsupportedInputError(
            "MonaiSlidingWindowAdapter requires the optional 'monai' extra. "
            "Install with `pip install 'pynumbra[monai]'`."
        ) from exc


def _coerce_output_map(
    raw_output: Any,
    *,
    output_name: str,
    tensor_type: type[Any],
) -> dict[str, Any]:
    if isinstance(raw_output, tensor_type):
        return {output_name: raw_output}
    if isinstance(raw_output, Mapping):
        mapping = cast(Mapping[Any, Any], raw_output)
        out: dict[str, Any] = {}
        for key, val in mapping.items():
            if not isinstance(val, tensor_type):
                raise InputError(
                    f"Module output {key!r} must be a torch.Tensor, got {type(val).__name__}."
                )
            out[str(key)] = val
        if not out:
            raise InputError("Module returned an empty output mapping.")
        return out
    raise InputError(
        f"Unsupported module output type {type(raw_output).__name__}; "
        "expected torch.Tensor or Mapping[str, torch.Tensor]."
    )


class MonaiSlidingWindowAdapter:
    """Optional adapter running tiled 3D inference via ``monai.inferers.sliding_window_inference``.

    Because each forward call evaluates a tiled ROI patch and blends patches
    across the volume, whole-volume neural activations and gradients are
    intentionally omitted from :meth:`capabilities` (raising
    :class:`~pynumbra.errors.CapabilityError` on :meth:`inspect` and
    :meth:`input_gradient` rather than fabricating whole-volume internals).

    Parameters
    ----------
    module : torch.nn.Module
        3D PyTorch / MONAI neural network expecting ``(batch, channel, slice, row, column)``.
    name : str
        Pseudonymous model identifier.
    roi_size : tuple[int, int, int]
        3D patch window size ``(slice, row, column)`` passed to ``sliding_window_inference``.
    task : ModelTask | str, optional
        Task family. Defaults to ``ModelTask.SEGMENTATION``.
    sw_batch_size : int, optional
        Number of sliding windows batched per forward pass. Defaults to ``1``.
    overlap : float, optional
        Fractional overlap between adjacent tiles in ``[0.0, 1.0)``. Defaults to ``0.25``.
    mode : Literal["constant", "gaussian"], optional
        Tile blending weighting mode. Defaults to ``"constant"``.
    output_name : str, optional
        Output key for single-tensor forward outputs. Defaults to ``"output"``.
    output_kind : Literal["logits", "probabilities", "continuous_maps"], optional
        Semantic bucket of direct module outputs. Defaults to ``"logits"``.
    class_names : Sequence[str], optional
        Optional semantic class labels corresponding to output channels.
    device : str, optional
        Target PyTorch execution device. Defaults to ``"cpu"``.
    dtype : Literal["float32", "float64"], optional
        Input tensor floating-point precision. Defaults to ``"float32"``.
    preprocess : Callable[[ndarray], ndarray] | None, optional
        Optional deterministic NumPy preprocessing transform applied prior to inference.
    apply_softmax : bool, optional
        When ``True`` and ``output_kind == "logits"``, compute class-axis
        probabilities via ``softmax(dim=1)`` alongside preserved raw logits.
    apply_sigmoid : bool, optional
        When ``True`` and ``output_kind == "logits"``, compute probabilities via
        ``sigmoid`` alongside preserved raw logits.
    checkpoint_sha256 : str | None, optional
        Optional lowercase SHA-256 hex digest of model weights.
    metadata : Mapping[str, JSONValue] | None, optional
        Optional JSON-serializable metadata dictionary.
    """

    def __init__(
        self,
        module: Any,
        *,
        name: str,
        roi_size: tuple[int, int, int],
        task: ModelTask | str = ModelTask.SEGMENTATION,
        sw_batch_size: int = 1,
        overlap: float = 0.25,
        mode: BlendMode = "constant",
        output_name: str = "output",
        output_kind: OutputKind = "logits",
        class_names: Sequence[str] = (),
        device: str = "cpu",
        dtype: DTypeName = "float32",
        preprocess: Callable[[NDArray[Any]], NDArray[Any]] | None = None,
        apply_softmax: bool = False,
        apply_sigmoid: bool = False,
        checkpoint_sha256: str | None = None,
        metadata: Mapping[str, JSONValue] | None = None,
    ) -> None:
        torch, _ = _import_monai()
        if not isinstance(module, torch.nn.Module):
            raise InputError("MonaiSlidingWindowAdapter requires a torch.nn.Module instance.")
        if len(roi_size) != 3 or any(type(d) is not int or d <= 0 for d in roi_size):
            raise ContractViolationError(
                f"roi_size must be a 3-tuple of positive ints, got {roi_size!r}."
            )
        if type(sw_batch_size) is not int or sw_batch_size < 1:
            raise ContractViolationError(
                f"sw_batch_size must be a positive integer, got {sw_batch_size!r}."
            )
        if type(overlap) is bool or not math.isfinite(overlap) or not (0.0 <= float(overlap) < 1.0):
            raise ContractViolationError(
                f"overlap must be a finite float in [0.0, 1.0), got {overlap!r}."
            )
        if mode not in ("constant", "gaussian"):
            raise ContractViolationError(f"Unsupported sliding-window blend mode: {mode!r}.")
        if output_kind not in ("logits", "probabilities", "continuous_maps"):
            raise ContractViolationError(f"Unsupported output_kind: {output_kind!r}.")
        if dtype not in ("float32", "float64"):
            raise ContractViolationError(f"Unsupported dtype: {dtype!r}.")
        if apply_softmax and apply_sigmoid:
            raise ContractViolationError("Cannot enable both apply_softmax and apply_sigmoid.")
        if preprocess is not None and not callable(preprocess):
            raise ContractViolationError("preprocess must be callable or None.")

        caps: set[ModelCapability] = {ModelCapability.PREDICT}
        if output_kind == "logits":
            caps.add(ModelCapability.LOGITS)
            if apply_softmax or apply_sigmoid:
                caps.add(ModelCapability.PROBABILITIES)
        elif output_kind == "probabilities":
            caps.add(ModelCapability.PROBABILITIES)

        roi_tuple = (int(roi_size[0]), int(roi_size[1]), int(roi_size[2]))
        meta: dict[str, JSONValue] = {
            "module_class": type(module).__name__,
            "roi_size": list(roi_tuple),
            "sw_batch_size": int(sw_batch_size),
            "overlap": float(overlap),
            "blend_mode": mode,
            "device": str(device),
            "dtype": dtype,
        }
        if metadata is not None:
            meta.update(dict(metadata))

        self._module = module
        self._roi_size = roi_tuple
        self._sw_batch_size = int(sw_batch_size)
        self._overlap = float(overlap)
        self._mode: BlendMode = mode
        self._output_name = output_name
        self._output_kind: OutputKind = output_kind
        self._device = str(device)
        self._dtype_name: DTypeName = dtype
        self._preprocess = preprocess
        self._apply_softmax = bool(apply_softmax)
        self._apply_sigmoid = bool(apply_sigmoid)
        self._spec = ModelSpec(
            name=name,
            adapter="monai_sliding_window",
            framework="monai",
            task=ModelTask(task) if not isinstance(task, ModelTask) else task,
            input_axes=("batch", "channel", "slice", "row", "column"),
            output_names=(output_name,),
            capabilities=frozenset(caps),
            class_names=tuple(class_names),
            checkpoint_sha256=checkpoint_sha256,
            metadata=meta,
        )

    @property
    def spec(self) -> ModelSpec:
        """Return the immutable model specification and capability manifest."""
        return self._spec

    def capabilities(self) -> frozenset[ModelCapability]:
        """Return declared capabilities supported by this MONAI sliding-window adapter."""
        return self._spec.capabilities

    def predict(
        self,
        image: SpatialImage | NDArray[Any],
        *,
        case_ref: CaseRef | None = None,
    ) -> PredictionBundle:
        """Execute tiled sliding-window inference without altering baseline module state."""
        torch, inferers = _import_monai()
        np_dtype = np.float32 if self._dtype_name == "float32" else np.float64

        geometry: SpatialGeometry | None = None
        lineage: list[ProcessingStep] = []
        if isinstance(image, SpatialImage):
            geometry = image.geometry
            lineage.extend(image.lineage)
            arr = np.array(image.array, dtype=np_dtype, copy=True)
        else:
            arr = np.array(image, dtype=np_dtype, copy=True)

        if self._preprocess is not None:
            arr = np.array(self._preprocess(arr), dtype=np_dtype, copy=True)
            lineage.append(
                ProcessingStep(
                    name="model.preprocess",
                    parameters={"model_name": self._spec.name, "dtype": self._dtype_name},
                )
            )

        if arr.ndim == 3:
            arr = arr[np.newaxis, np.newaxis, ...]
        elif arr.ndim != 5:
            raise InputError(
                f"MonaiSlidingWindowAdapter expects 3D (S, R, C) or 5D (B, C, S, R, C) input, "
                f"got shape {arr.shape}."
            )

        x_tensor = torch.as_tensor(arr, device=self._device)
        self._module.to(self._device)
        was_training = bool(self._module.training)
        self._module.eval()
        try:
            with torch.no_grad():
                raw_out = inferers.sliding_window_inference(
                    inputs=x_tensor,
                    roi_size=self._roi_size,
                    sw_batch_size=self._sw_batch_size,
                    predictor=self._module,
                    overlap=self._overlap,
                    mode=self._mode,
                )
        finally:
            self._module.train(was_training)

        tensor_map = _coerce_output_map(
            raw_out,
            output_name=self._output_name,
            tensor_type=torch.Tensor,
        )
        detached_np = {
            key: np.asarray(tensor.detach().cpu().numpy()) for key, tensor in tensor_map.items()
        }
        probs_np: dict[str, NDArray[Any]] = {}
        if self._output_kind == "probabilities":
            probs_np = detached_np
        elif self._apply_softmax:
            probs_np = {
                key: np.asarray(torch.softmax(tensor.detach(), dim=1).cpu().numpy())
                for key, tensor in tensor_map.items()
            }
        elif self._apply_sigmoid:
            probs_np = {
                key: np.asarray(torch.sigmoid(tensor.detach()).cpu().numpy())
                for key, tensor in tensor_map.items()
            }

        lineage.append(
            ProcessingStep(
                name="model.monai_sliding_window",
                parameters={
                    "model_name": self._spec.name,
                    "roi_size": list(self._roi_size),
                    "sw_batch_size": self._sw_batch_size,
                    "overlap": self._overlap,
                    "mode": self._mode,
                },
            )
        )
        return PredictionBundle(
            model_name=self._spec.name,
            task=self._spec.task,
            logits=detached_np if self._output_kind == "logits" else {},
            probabilities=probs_np,
            continuous_maps=detached_np if self._output_kind == "continuous_maps" else {},
            geometry=geometry,
            case_ref=case_ref,
            lineage=tuple(lineage),
        )

    def inspect(
        self,
        image: SpatialImage | NDArray[Any],
        layers: Sequence[str],
        *,
        case_ref: CaseRef | None = None,
        retain_arrays: bool = False,
        max_retained_bytes: int = 16 * 1024 * 1024,
    ) -> InspectionResult:
        """Reject whole-volume layer inspection during tiled sliding-window inference."""
        del image, layers, case_ref, retain_arrays, max_retained_bytes
        self._spec.require(ModelCapability.ACTIVATIONS)
        raise AssertionError("Unreachable")  # pragma: no cover

    def input_gradient(
        self,
        image: SpatialImage | NDArray[Any],
        target: TargetSpec,
        *,
        case_ref: CaseRef | None = None,
    ) -> GradientResult:
        """Reject whole-volume gradients during non-uniform tiled sliding-window inference."""
        del image, target, case_ref
        self._spec.require(ModelCapability.GRADIENTS)
        raise AssertionError("Unreachable")  # pragma: no cover
