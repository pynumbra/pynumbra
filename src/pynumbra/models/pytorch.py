# SPDX-License-Identifier: Apache-2.0
"""Optional PyTorch model adapter with forward-hook inspection and target gradients."""

from __future__ import annotations

import importlib
import math
import pickle
import struct
import zipfile
import zlib
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.artifacts.hashing import sha256_file
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import JSONValue, ProcessingStep, SpatialImage
from pynumbra.errors import (
    CapabilityError,
    ContractViolationError,
    InputError,
    UnsupportedInputError,
)
from pynumbra.models._helpers import (
    is_spatial_channel_collection,
    matching_output_geometry,
    parse_task,
    restore_training_state,
    snapshot_training_state,
    stack_spatial_image_channels,
    tensor_to_numpy,
    upcast_if_low_precision,
)
from pynumbra.models.contracts import (
    ActivationSummary,
    GradientResult,
    InspectionResult,
    ModelCapability,
    ModelSpec,
    ModelTask,
    PredictionBundle,
    TargetSpec,
)

__all__ = ["PyTorchModelAdapter", "load_torch_state_dict"]

TorchOutputKind = Literal["logits", "probabilities", "continuous_maps"]
_SUMMARY_CHUNK_ELEMS = 262_144


def load_torch_state_dict(
    module: Any,
    checkpoint_path: str | Path,
    *,
    map_location: str = "cpu",
    strict: bool = True,
) -> str:
    """Safely load a PyTorch ``state_dict`` using ``weights_only=True`` and return its SHA-256.

    This helper lazily imports ``torch``, verifies that ``checkpoint_path`` exists
    and is a regular file, computes its SHA-256 hex digest with
    :func:`~pynumbra.artifacts.hashing.sha256_file`, and unconditionally calls
    ``torch.load(..., map_location=map_location, weights_only=True)``. No unsafe
    deserialization flag is exposed and there is no fallback to
    ``weights_only=False``. Loaded payloads are validated to be a non-empty
    ``str -> torch.Tensor`` mapping before calling ``module.load_state_dict``.

    Parameters
    ----------
    module : torch.nn.Module
        Target PyTorch module receiving the validated weights.
    checkpoint_path : str | pathlib.Path
        Path to a regular checkpoint file containing a serialized ``state_dict``.
        The raw path is never stored in model metadata or returned.
    map_location : str, optional
        Device placement passed to ``torch.load`` (e.g., ``"cpu"``). Defaults to
        ``"cpu"``.
    strict : bool, optional
        Whether keys in the loaded ``state_dict`` must exactly match
        ``module.state_dict()``. Defaults to ``True``.

    Returns
    -------
    str
        Lowercase 64-character SHA-256 hex digest of the checkpoint file.

    Raises
    ------
    InputError
        If ``module`` is not a ``torch.nn.Module``, ``checkpoint_path`` does not
        exist or is not a regular file, or the validated ``state_dict`` is
        incompatible with ``module``.
    UnsupportedInputError
        If the optional ``torch`` extra is not installed, if
        ``weights_only=True`` rejects an unsafe or invalid pickle payload, or if
        the loaded object is not a non-empty ``str -> torch.Tensor`` mapping.
    """
    torch = _import_torch()
    if not isinstance(module, torch.nn.Module):
        raise InputError(
            f"load_torch_state_dict requires a torch.nn.Module, got {type(module).__name__}."
        )

    path = Path(checkpoint_path)
    if not path.is_file():
        raise InputError("Checkpoint path does not exist or is not a regular file.")

    digest = sha256_file(path)
    try:
        raw_state: Any = torch.load(path, map_location=map_location, weights_only=True)
    except (
        pickle.UnpicklingError,
        struct.error,
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OSError,
    ) as exc:
        raise UnsupportedInputError(
            f"Rejected checkpoint payload under weights_only=True ({type(exc).__name__}). "
            "Only safe tensor state_dict payloads are permitted."
        ) from exc

    if not isinstance(raw_state, Mapping):
        raise UnsupportedInputError(
            f"Checkpoint payload must contain a mapping of str -> torch.Tensor, "
            f"got {type(raw_state).__name__}."
        )
    raw_map = cast(Mapping[Any, Any], raw_state)
    if not raw_map:
        raise UnsupportedInputError("Checkpoint payload contains an empty state_dict.")

    clean_state: dict[str, Any] = {}
    for key, val in raw_map.items():
        if not isinstance(key, str) or not key.strip():
            raise UnsupportedInputError(
                f"Checkpoint state_dict keys must be non-empty strings, got {type(key).__name__}."
            )
        if not isinstance(val, torch.Tensor):
            raise UnsupportedInputError(
                f"Checkpoint state_dict value for {key!r} must be a torch.Tensor, "
                f"got {type(val).__name__}."
            )
        clean_state[key] = val

    try:
        module.load_state_dict(clean_state, strict=strict)
    except RuntimeError as exc:
        raise InputError(
            f"Checkpoint state_dict is incompatible with {type(module).__name__}: {exc}"
        ) from exc

    return digest


def _import_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise UnsupportedInputError(
            "PyTorch model execution requires the optional 'torch' extra. "
            'Install it with `uv sync --extra torch` or `pip install "pynumbra[torch]"`.'
        ) from exc


def _extract_primary_tensor(torch: Any, output: Any) -> tuple[Any | None, bool]:
    """Extract the first Tensor from a module output, noting tuple/list wrapping."""
    if isinstance(output, torch.Tensor):
        return output, False
    if isinstance(output, tuple | list) and output:
        seq = cast(Sequence[Any], output)
        first: Any = seq[0]
        if isinstance(first, torch.Tensor):
            return first, True
    return None, False


class _ChunkedStatsAccumulator:
    """Bounded-memory Chan parallel mean/M2 and scaled-L2 accumulator over chunks."""

    def __init__(self) -> None:
        self.count: int = 0
        self.nonfinite_count: int = 0
        self.zero_count: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0
        self.min_val: float = math.inf
        self.max_val: float = -math.inf
        self.l2_scale: float = 0.0
        self.l2_ssq: float = 0.0

    def update(self, array: NDArray[Any]) -> None:
        flat = np.ravel(array)
        total = int(flat.size)
        if total == 0:
            return
        for start in range(0, total, _SUMMARY_CHUNK_ELEMS):
            chunk = flat[start : start + _SUMMARY_CHUNK_ELEMS]
            finite_mask = np.isfinite(chunk)
            c_n = int(np.count_nonzero(finite_mask))
            self.nonfinite_count += int(chunk.size) - c_n
            if c_n == 0:
                continue
            vals = chunk if c_n == int(chunk.size) else chunk[finite_mask]
            c_min = float(np.min(vals))
            c_max = float(np.max(vals))
            if c_min < self.min_val:
                self.min_val = c_min
            if c_max > self.max_val:
                self.max_val = c_max
            self.zero_count += int(np.count_nonzero(vals == 0.0))

            c_mean = float(np.mean(vals, dtype=np.float64))
            c_m2 = float(np.var(vals, dtype=np.float64)) * c_n
            if self.count == 0:
                self.mean = c_mean
                self.m2 = c_m2
                self.count = c_n
            else:
                new_n = self.count + c_n
                delta = c_mean - self.mean
                self.mean += delta * (c_n / new_n)
                self.m2 += c_m2 + delta * delta * (self.count * c_n / new_n)
                self.count = new_n

            c_abs_max = max(abs(c_min), abs(c_max))
            if c_abs_max > 0.0:
                if c_abs_max > self.l2_scale:
                    ratio = self.l2_scale / c_abs_max
                    self.l2_ssq = self.l2_ssq * ratio * ratio
                    self.l2_scale = c_abs_max
                scaled = vals.astype(np.float64, copy=False) / self.l2_scale
                self.l2_ssq += float(np.dot(scaled, scaled))

    def merge(self, other: _ChunkedStatsAccumulator) -> None:
        self.nonfinite_count += other.nonfinite_count
        self.zero_count += other.zero_count
        if other.count == 0:
            return
        if other.min_val < self.min_val:
            self.min_val = other.min_val
        if other.max_val > self.max_val:
            self.max_val = other.max_val
        if self.count == 0:
            self.mean = other.mean
            self.m2 = other.m2
            self.count = other.count
        else:
            new_n = self.count + other.count
            delta = other.mean - self.mean
            self.mean += delta * (other.count / new_n)
            self.m2 += other.m2 + delta * delta * (self.count * other.count / new_n)
            self.count = new_n
        if other.l2_scale > 0.0:
            if other.l2_scale > self.l2_scale:
                ratio = self.l2_scale / other.l2_scale
                self.l2_ssq = self.l2_ssq * ratio * ratio + other.l2_ssq
                self.l2_scale = other.l2_scale
            else:
                ratio = other.l2_scale / self.l2_scale
                self.l2_ssq += other.l2_ssq * ratio * ratio


def _summarize_tensor(
    layer_name: str,
    call_index: int,
    tensor: Any,
    *,
    retain_array: bool,
    torch: Any | None = None,
) -> ActivationSummary:
    torch_mod = torch if torch is not None else _import_torch()
    detached = tensor.detach()
    dtype_str = str(detached.dtype).replace("torch.", "")
    numel_fn: Any = getattr(detached, "numel", None)
    elem_size_fn: Any = getattr(detached, "element_size", None)
    arr = tensor_to_numpy(torch_mod, detached)
    if callable(numel_fn) and callable(elem_size_fn):
        nbytes = int(cast(Any, numel_fn())) * int(cast(Any, elem_size_fn()))
    else:
        nbytes = int(arr.nbytes)
    shape = tuple(int(dim) for dim in arr.shape)

    global_acc = _ChunkedStatsAccumulator()
    channel_means: tuple[float, ...] | None = None
    if arr.ndim >= 2 and arr.shape[1] > 0:
        c_means: list[float] = []
        for ch_idx in range(arr.shape[1]):
            ch_acc = _ChunkedStatsAccumulator()
            ch_acc.update(arr[:, ch_idx])
            c_means.append(ch_acc.mean if ch_acc.count > 0 else 0.0)
            global_acc.merge(ch_acc)
        channel_means = tuple(c_means)
    else:
        global_acc.update(arr)

    if global_acc.count > 0:
        mean_val = float(global_acc.mean)
        std_val = float(math.sqrt(max(0.0, global_acc.m2 / global_acc.count)))
        min_val = float(global_acc.min_val)
        max_val = float(global_acc.max_val)
        l2_val = float(global_acc.l2_scale * math.sqrt(global_acc.l2_ssq))
        zero_frac = float(global_acc.zero_count / global_acc.count)
    else:
        mean_val = 0.0
        std_val = 0.0
        min_val = 0.0
        max_val = 0.0
        l2_val = 0.0
        zero_frac = 0.0

    retained = np.ascontiguousarray(arr, dtype=np.float32) if retain_array else None
    return ActivationSummary(
        layer_name=layer_name,
        call_index=call_index,
        shape=shape,
        dtype=dtype_str,
        nbytes=nbytes,
        mean=mean_val,
        std=std_val,
        min=min_val,
        max=max_val,
        l2_norm=l2_val,
        zero_fraction=zero_frac,
        nonfinite_count=global_acc.nonfinite_count,
        channel_means=channel_means,
        array=retained,
    )


class PyTorchModelAdapter:
    """Optional PyTorch adapter supporting inference, hook inspection, and target gradients.

    PyTorch is imported lazily when instantiated so core PyNumbra remains
    framework-independent. Hooks never mutate module outputs, are always
    removed on completion or error, and :meth:`input_gradient` uses
    ``torch.autograd.grad`` without touching parameter ``.grad`` attributes.

    Parameters
    ----------
    module : torch.nn.Module
        PyTorch module to wrap.
    name : str
        Pseudonymous model name.
    task : ModelTask | str
        Scientific task family.
    output_name : str, optional
        Output key for single-tensor forward outputs. Defaults to ``"output"``.
    output_kind : Literal["logits", "probabilities", "continuous_maps"], optional
        Semantic category of the module's direct output. Defaults to ``"logits"``.
    input_axes : tuple[str, ...], optional
        Expected input axes. Defaults to ``("batch", "channel", "slice", "row", "column")``.
    class_names : tuple[str, ...], optional
        Optional semantic class labels matching channel indices.
    device : str, optional
        Target PyTorch execution device (e.g., ``"cpu"``). Defaults to ``"cpu"``.
    dtype : Literal["float32", "float64"], optional
        Floating-point precision used on input tensors. Defaults to ``"float32"``.
    preprocess : Callable[[ndarray], ndarray] | None, optional
        Optional deterministic NumPy preprocessing transform applied prior to tensor conversion.
    apply_softmax : bool, optional
        When ``True`` and ``output_kind == "logits"``, compute class-axis probabilities
        via ``softmax(dim=1)``. Defaults to ``False``.
    apply_sigmoid : bool, optional
        When ``True`` and ``output_kind == "logits"``, compute probabilities via ``sigmoid``.
        Defaults to ``False``.
    checkpoint_sha256 : str | None, optional
        Optional SHA-256 hex digest of checkpoint weights.
    metadata : Mapping[str, JSONValue] | None, optional
        Optional JSON-serializable metadata.
    """

    def __init__(
        self,
        module: Any,
        *,
        name: str,
        task: ModelTask | str,
        output_name: str = "output",
        output_kind: TorchOutputKind = "logits",
        input_axes: tuple[str, ...] = ("batch", "channel", "slice", "row", "column"),
        class_names: tuple[str, ...] = (),
        device: str = "cpu",
        dtype: Literal["float32", "float64"] = "float32",
        preprocess: Callable[[NDArray[Any]], NDArray[Any]] | None = None,
        apply_softmax: bool = False,
        apply_sigmoid: bool = False,
        checkpoint_sha256: str | None = None,
        metadata: Mapping[str, JSONValue] | None = None,
    ) -> None:
        torch = _import_torch()
        if not isinstance(module, torch.nn.Module):
            raise InputError(
                f"PyTorchModelAdapter requires a torch.nn.Module, got {type(module).__name__}."
            )
        if output_kind not in ("logits", "probabilities", "continuous_maps"):
            raise ContractViolationError(f"Unsupported output_kind: {output_kind!r}.")
        if apply_softmax and apply_sigmoid:
            raise ContractViolationError("Cannot enable both apply_softmax and apply_sigmoid.")
        if (apply_softmax or apply_sigmoid) and output_kind != "logits":
            raise ContractViolationError(
                "apply_softmax and apply_sigmoid are only valid when output_kind == 'logits'."
            )
        if dtype not in ("float32", "float64"):
            raise ContractViolationError(f"Unsupported dtype: {dtype!r}.")

        caps: set[ModelCapability] = {
            ModelCapability.PREDICT,
            ModelCapability.ACTIVATIONS,
            ModelCapability.GRADIENTS,
        }
        if output_kind == "logits":
            caps.add(ModelCapability.LOGITS)
        if output_kind == "probabilities" or apply_softmax or apply_sigmoid:
            caps.add(ModelCapability.PROBABILITIES)

        self._module = module
        self._output_name = output_name
        self._output_kind: TorchOutputKind = output_kind
        self._device = str(device)
        self._dtype_name: Literal["float32", "float64"] = dtype
        self._preprocess = preprocess
        self._apply_softmax = bool(apply_softmax)
        self._apply_sigmoid = bool(apply_sigmoid)
        self._spec = ModelSpec(
            name=name,
            adapter="pytorch",
            framework="pytorch",
            task=parse_task(task),
            input_axes=tuple(input_axes),
            output_names=(output_name,),
            capabilities=frozenset(caps),
            class_names=tuple(class_names),
            checkpoint_sha256=checkpoint_sha256,
            metadata=dict(metadata) if metadata is not None else {},
        )

    @classmethod
    def from_state_dict(
        cls,
        module: Any,
        checkpoint_path: str | Path,
        *,
        name: str,
        task: ModelTask | str,
        map_location: str = "cpu",
        strict: bool = True,
        output_name: str = "output",
        output_kind: TorchOutputKind = "logits",
        input_axes: tuple[str, ...] = ("batch", "channel", "slice", "row", "column"),
        class_names: tuple[str, ...] = (),
        device: str = "cpu",
        dtype: Literal["float32", "float64"] = "float32",
        preprocess: Callable[[NDArray[Any]], NDArray[Any]] | None = None,
        apply_softmax: bool = False,
        apply_sigmoid: bool = False,
        metadata: Mapping[str, JSONValue] | None = None,
    ) -> PyTorchModelAdapter:
        """Construct a :class:`PyTorchModelAdapter` after safely loading a ``state_dict``.

        Calls :func:`load_torch_state_dict` (which enforces ``weights_only=True``
        unconditionally) and attaches the verified SHA-256 hex digest to
        :attr:`ModelSpec.checkpoint_sha256` without storing raw file paths.

        Parameters
        ----------
        module : torch.nn.Module
            Target PyTorch module receiving the loaded weights.
        checkpoint_path : str | pathlib.Path
            Regular file containing a serialized ``state_dict`` mapping.
        name : str
            Pseudonymous model name.
        task : ModelTask | str
            Scientific task family.
        map_location : str, optional
            Device mapping passed to ``torch.load``. Defaults to ``"cpu"``.
        strict : bool, optional
            Enforce exact key matching in ``module.load_state_dict``. Defaults to ``True``.
        output_name : str, optional
            Output key for single-tensor forward outputs. Defaults to ``"output"``.
        output_kind : Literal["logits", "probabilities", "continuous_maps"], optional
            Semantic category of direct module outputs. Defaults to ``"logits"``.
        input_axes : tuple[str, ...], optional
            Expected input axes. Defaults to ``("batch", "channel", "slice", "row", "column")``.
        class_names : tuple[str, ...], optional
            Optional semantic class labels matching channel indices.
        device : str, optional
            Target PyTorch execution device. Defaults to ``"cpu"``.
        dtype : Literal["float32", "float64"], optional
            Floating-point precision used on input tensors. Defaults to ``"float32"``.
        preprocess : Callable[[ndarray], ndarray] | None, optional
            Optional deterministic NumPy preprocessing transform.
        apply_softmax : bool, optional
            Compute class-axis probabilities via ``softmax(dim=1)``. Defaults to ``False``.
        apply_sigmoid : bool, optional
            Compute probabilities via ``sigmoid``. Defaults to ``False``.
        metadata : Mapping[str, JSONValue] | None, optional
            Optional JSON-serializable metadata (never pass raw file paths or PHI).

        Returns
        -------
        PyTorchModelAdapter
            Initialized adapter with ``spec.checkpoint_sha256`` populated.
        """
        # Validate constructor arguments before loading weights so invalid inputs
        # never mutate the caller's module state.
        adapter = cls(
            module,
            name=name,
            task=task,
            output_name=output_name,
            output_kind=output_kind,
            input_axes=input_axes,
            class_names=class_names,
            device=device,
            dtype=dtype,
            preprocess=preprocess,
            apply_softmax=apply_softmax,
            apply_sigmoid=apply_sigmoid,
            checkpoint_sha256=None,
            metadata=metadata,
        )
        digest = load_torch_state_dict(
            module,
            checkpoint_path,
            map_location=map_location,
            strict=strict,
        )
        spec = adapter._spec
        adapter._spec = ModelSpec(
            name=spec.name,
            adapter=spec.adapter,
            framework=spec.framework,
            task=spec.task,
            input_axes=spec.input_axes,
            output_names=spec.output_names,
            capabilities=spec.capabilities,
            class_names=spec.class_names,
            checkpoint_sha256=digest,
            metadata=dict(spec.metadata),
        )
        return adapter

    @property
    def spec(self) -> ModelSpec:
        """Return the immutable model specification."""
        return self._spec

    @property
    def module(self) -> Any:
        """Return the underlying wrapped ``torch.nn.Module``."""
        return self._module

    def capabilities(self) -> frozenset[ModelCapability]:
        """Return declared capabilities supported by this PyTorch adapter."""
        return self._spec.capabilities

    def list_layers(self) -> tuple[str, ...]:
        """Return named submodule paths eligible for selective activation inspection."""
        return tuple(layer_name for layer_name, _ in self._module.named_modules() if layer_name)

    def _torch_dtype(self, torch: Any) -> Any:
        return torch.float32 if self._dtype_name == "float32" else torch.float64

    def _prepare_input(
        self,
        image: SpatialImage | NDArray[Any] | Sequence[SpatialImage] | Mapping[str, SpatialImage],
    ) -> tuple[NDArray[Any], SpatialGeometry | None, list[ProcessingStep], int]:
        """Prepare model-shaped array and track singleton dims prepended for shape restoration."""
        target_dtype = np.float64 if self._dtype_name == "float64" else np.float32
        geometry: SpatialGeometry | None = None
        lineage: list[ProcessingStep] = []
        if isinstance(image, SpatialImage):
            arr = np.asarray(image.array, dtype=target_dtype)
            geometry = image.geometry
            lineage.extend(image.lineage)
        elif is_spatial_channel_collection(image):
            arr, geometry, _mode = stack_spatial_image_channels(
                cast(Sequence[SpatialImage] | Mapping[str, SpatialImage], image),
                dtype=target_dtype,
            )
        else:
            arr = np.asarray(image, dtype=target_dtype)

        if self._preprocess is not None:
            arr = np.asarray(self._preprocess(arr), dtype=target_dtype)

        added_leading = 0
        expected_ndim = len(self._spec.input_axes)
        if expected_ndim == 5:
            if arr.ndim == 3:
                arr = arr[np.newaxis, np.newaxis, ...]
                added_leading = 2
            elif arr.ndim == 4:
                arr = arr[np.newaxis, ...]
                added_leading = 1

        if arr.ndim != expected_ndim:
            raise InputError(
                f"Model {self._spec.name!r} expects {expected_ndim}D input "
                f"{self._spec.input_axes}, got {arr.ndim}D shape {arr.shape}."
            )
        return np.array(arr, dtype=target_dtype, copy=True), geometry, lineage, added_leading

    def _extract_output_mapping(self, torch: Any, raw_output: Any) -> dict[str, Any]:
        if isinstance(raw_output, torch.Tensor):
            return {self._output_name: raw_output}
        if isinstance(raw_output, Mapping):
            raw_map = cast(Mapping[Any, Any], raw_output)
            expected = set(self._spec.output_names)
            actual = {str(k) for k in raw_map}
            if actual != expected:
                raise InputError(
                    f"Module output keys {sorted(actual)} do not match "
                    f"ModelSpec.output_names {sorted(expected)}."
                )
            out: dict[str, Any] = {}
            for k, val in raw_map.items():
                if not isinstance(val, torch.Tensor):
                    raise InputError(
                        f"Module output {k!r} must be a torch.Tensor, got {type(val).__name__}."
                    )
                out[str(k)] = val
            return out
        raise InputError(
            f"Unsupported module output type {type(raw_output).__name__}; "
            "expected torch.Tensor or Mapping[str, torch.Tensor]."
        )

    def _build_bundle(
        self,
        torch: Any,
        tensor_map: Mapping[str, Any],
        *,
        geometry: SpatialGeometry | None,
        case_ref: CaseRef | None,
        lineage: Sequence[ProcessingStep],
        warnings: Sequence[Finding] = (),
        step_name: str = "model.predict",
    ) -> PredictionBundle:
        detached_np = {key: tensor_to_numpy(torch, tensor) for key, tensor in tensor_map.items()}
        probs_np: dict[str, NDArray[Any]] = {}
        if self._output_kind == "probabilities":
            probs_np = detached_np
        elif self._apply_softmax:
            probs_np = {
                key: tensor_to_numpy(
                    torch, torch.softmax(upcast_if_low_precision(torch, tensor.detach()), dim=1)
                )
                for key, tensor in tensor_map.items()
            }
        elif self._apply_sigmoid:
            probs_np = {
                key: tensor_to_numpy(
                    torch, torch.sigmoid(upcast_if_low_precision(torch, tensor.detach()))
                )
                for key, tensor in tensor_map.items()
            }

        output_axes = {
            key: self._spec.input_axes
            for key, arr in detached_np.items()
            if arr.ndim == len(self._spec.input_axes)
        }
        step = ProcessingStep(
            name=step_name,
            parameters={
                "model_name": self._spec.name,
                "adapter": self._spec.adapter,
                "output_kind": self._output_kind,
                "device": self._device,
                "dtype": self._dtype_name,
            },
        )
        return PredictionBundle(
            model_name=self._spec.name,
            task=self._spec.task,
            logits=detached_np if self._output_kind == "logits" else {},
            probabilities=probs_np,
            continuous_maps=detached_np if self._output_kind == "continuous_maps" else {},
            geometry=matching_output_geometry(geometry, detached_np),
            case_ref=case_ref,
            warnings=tuple(warnings),
            lineage=(*lineage, step),
            output_axes=output_axes,
        )

    def predict(
        self,
        image: SpatialImage | NDArray[Any] | Sequence[SpatialImage] | Mapping[str, SpatialImage],
        *,
        case_ref: CaseRef | None = None,
    ) -> PredictionBundle:
        """Run deterministic ``eval()`` inference under ``torch.no_grad()``.

        Per-channel ``SpatialImage.lineage`` is omitted when ``image`` is a
        multi-channel ``Sequence`` or ``Mapping`` collection.
        """
        torch = _import_torch()
        arr, geometry, lineage, _added = self._prepare_input(image)
        self._module.to(self._device)
        training_state = snapshot_training_state(self._module)
        self._module.eval()
        try:
            with torch.no_grad():
                x = torch.as_tensor(arr, dtype=self._torch_dtype(torch), device=self._device)
                raw_out = self._module(x)
                tensor_map = self._extract_output_mapping(torch, raw_out)
                return self._build_bundle(
                    torch, tensor_map, geometry=geometry, case_ref=case_ref, lineage=lineage
                )
        finally:
            restore_training_state(training_state)

    def inspect(
        self,
        image: SpatialImage | NDArray[Any] | Sequence[SpatialImage] | Mapping[str, SpatialImage],
        layers: Sequence[str],
        *,
        case_ref: CaseRef | None = None,
        retain_arrays: bool = False,
        max_retained_bytes: int = 16 * 1024 * 1024,
    ) -> InspectionResult:
        """Run forward inference with selective forward hooks and strict cleanup."""
        torch = _import_torch()
        if max_retained_bytes < 0:
            raise ContractViolationError("max_retained_bytes must be non-negative.")

        requested_layers = tuple(dict.fromkeys(layers))
        if not requested_layers:
            raise InputError("inspect() requires at least one layer name in 'layers'.")

        named_modules = dict(self._module.named_modules())
        unknown = [name for name in requested_layers if name not in named_modules or name == ""]
        if unknown:
            raise InputError(f"Unknown PyTorch layer name(s): {', '.join(unknown)}.")

        arr, geometry, lineage, _added = self._prepare_input(image)
        self._module.to(self._device)
        training_state = snapshot_training_state(self._module)
        self._module.eval()

        summaries: list[ActivationSummary] = []
        warnings: list[Finding] = []
        call_counts: dict[str, int] = defaultdict(int)
        total_captured = 0
        total_retained = 0
        tuple_warned: set[str] = set()
        budget_warned: set[str] = set()
        handles: list[Any] = []

        def _make_hook(layer_name: str) -> Callable[[Any, Any, Any], None]:
            def _hook(_mod: Any, _inp: Any, output: Any) -> None:
                nonlocal total_captured, total_retained
                tensor, was_tuple = _extract_primary_tensor(torch, output)
                if tensor is None:
                    warnings.append(
                        Finding(
                            code="non_tensor_activation",
                            severity="warning",
                            message=(
                                f"Layer {layer_name!r} returned {type(output).__name__}; skipped."
                            ),
                        )
                    )
                    return
                if was_tuple and layer_name not in tuple_warned:
                    tuple_warned.add(layer_name)
                    warnings.append(
                        Finding(
                            code="tuple_activation_output",
                            severity="warning",
                            message=(
                                f"Layer {layer_name!r} returned a sequence; inspected element 0."
                            ),
                        )
                    )

                call_idx = call_counts[layer_name]
                call_counts[layer_name] = call_idx + 1

                approx_f32_bytes = int(tensor.numel()) * 4
                retain_this = bool(
                    retain_arrays and (total_retained + approx_f32_bytes <= max_retained_bytes)
                )
                if retain_arrays and not retain_this and layer_name not in budget_warned:
                    budget_warned.add(layer_name)
                    warnings.append(
                        Finding(
                            code="activation_budget_exceeded",
                            severity="warning",
                            message=(
                                f"Retained activation byte budget ({max_retained_bytes} B) "
                                f"exceeded at layer {layer_name!r}; storing summary only."
                            ),
                        )
                    )

                summary = _summarize_tensor(
                    layer_name, call_idx, tensor, retain_array=retain_this, torch=torch
                )
                total_captured += summary.nbytes
                if summary.array is not None:
                    total_retained += int(summary.array.nbytes)
                summaries.append(summary)

            return _hook

        try:
            for layer_name in requested_layers:
                handle = named_modules[layer_name].register_forward_hook(_make_hook(layer_name))
                handles.append(handle)

            with torch.no_grad():
                x = torch.as_tensor(arr, dtype=self._torch_dtype(torch), device=self._device)
                raw_out = self._module(x)
                tensor_map = self._extract_output_mapping(torch, raw_out)
        finally:
            for handle in handles:
                handle.remove()
            restore_training_state(training_state)

        for layer_name in requested_layers:
            if call_counts[layer_name] == 0:
                warnings.append(
                    Finding(
                        code="layer_not_executed",
                        severity="warning",
                        message=f"Requested layer {layer_name!r} was not invoked during forward.",
                    )
                )

        bundle = self._build_bundle(
            torch,
            tensor_map,
            geometry=geometry,
            case_ref=case_ref,
            lineage=lineage,
            warnings=warnings,
            step_name="model.inspect",
        )
        return InspectionResult(
            prediction=bundle,
            activations=tuple(summaries),
            total_captured_nbytes=total_captured,
            total_retained_nbytes=total_retained,
            warnings=tuple(warnings),
        )

    def input_gradient(
        self,
        image: SpatialImage | NDArray[Any] | Sequence[SpatialImage] | Mapping[str, SpatialImage],
        target: TargetSpec,
        *,
        case_ref: CaseRef | None = None,
    ) -> GradientResult:
        """Compute exact autograd input gradients for an explicit :class:`TargetSpec`."""
        torch = _import_torch()
        self._spec.require(ModelCapability.GRADIENTS)

        if target.output_name not in self._spec.output_names:
            raise InputError(
                f"Unknown target output_name {target.output_name!r}; "
                f"expected one of {self._spec.output_names}."
            )
        if target.source == "probabilities" and not self._spec.supports(
            ModelCapability.PROBABILITIES
        ):
            raise CapabilityError(
                "probabilities",
                self._spec.adapter,
                "Target source 'probabilities' requires output_kind='probabilities' or "
                "apply_softmax/apply_sigmoid=True.",
            )
        if target.source == "logits" and self._output_kind != "logits":
            raise CapabilityError(
                "logits",
                self._spec.adapter,
                f"Target source 'logits' is unavailable for output_kind={self._output_kind!r}.",
            )
        if target.source == "continuous_maps" and self._output_kind != "continuous_maps":
            raise InputError(
                f"Target source 'continuous_maps' does not match output_kind={self._output_kind!r}."
            )

        arr, geometry, lineage, added_leading = self._prepare_input(image)
        self._module.to(self._device)
        training_state = snapshot_training_state(self._module)
        self._module.eval()

        try:
            with torch.enable_grad():
                x = (
                    torch.as_tensor(arr, dtype=self._torch_dtype(torch), device=self._device)
                    .detach()
                    .clone()
                    .requires_grad_(True)
                )
                raw_out = self._module(x)
                tensor_map = self._extract_output_mapping(torch, raw_out)
                selected = tensor_map[target.output_name]
                if target.source == "probabilities" and self._output_kind == "logits":
                    selected_fp = upcast_if_low_precision(torch, selected)
                    selected = (
                        torch.softmax(selected_fp, dim=1)
                        if self._apply_softmax
                        else torch.sigmoid(selected_fp)
                    )

                scalar = self._reduce_target(torch, selected, target)
                if not bool(getattr(scalar, "requires_grad", False)) or scalar.grad_fn is None:
                    raise ContractViolationError(
                        "Reduced target scalar is not differentiable with respect to the input "
                        "tensor (requires_grad is False or grad_fn is None)."
                    )
                grad_tensor = torch.autograd.grad(
                    scalar, x, retain_graph=False, create_graph=False
                )[0]
                target_scalar = float(scalar.detach().cpu().item())
        finally:
            restore_training_state(training_state)

        grad_np = np.asarray(tensor_to_numpy(torch, grad_tensor), dtype=np.float32)
        if added_leading == 2:
            grad_np = grad_np[0, 0]
        elif added_leading == 1:
            grad_np = grad_np[0]

        grad_l2 = float(np.linalg.norm(grad_np))
        grad_max = float(np.max(np.abs(grad_np))) if grad_np.size > 0 else 0.0

        bundle = self._build_bundle(
            torch,
            tensor_map,
            geometry=geometry,
            case_ref=case_ref,
            lineage=lineage,
            step_name="model.input_gradient",
        )
        return GradientResult(
            prediction=bundle,
            target=target,
            target_scalar=target_scalar,
            input_gradient=grad_np,
            gradient_l2_norm=grad_l2,
            gradient_max_abs=grad_max,
        )

    @staticmethod
    def _reduce_target(torch: Any, tensor: Any, target: TargetSpec) -> Any:
        selected = tensor
        if target.class_index is not None:
            if selected.ndim < 2:
                raise InputError(
                    f"TargetSpec.class_index={target.class_index} requires a channel axis "
                    f"(ndim >= 2), got shape {tuple(selected.shape)}."
                )
            n_channels = int(selected.shape[1])
            if target.class_index >= n_channels:
                raise InputError(
                    f"TargetSpec.class_index={target.class_index} out of bounds for "
                    f"channel count {n_channels}."
                )
            selected = selected[:, target.class_index]
        elif selected.ndim >= 2 and int(selected.shape[1]) > 1:
            raise InputError(
                f"Ambiguous multi-channel output shape {tuple(selected.shape)}: "
                "specify TargetSpec.class_index."
            )
        elif selected.ndim >= 2 and int(selected.shape[1]) == 1:
            selected = selected[:, 0]

        if target.reduction == "voxel":
            spatial = (
                selected[0] if selected.ndim == 4 and int(selected.shape[0]) == 1 else selected
            )
            if spatial.ndim != 3:
                raise InputError(
                    f"TargetSpec.reduction='voxel' requires 3D spatial shape after batch/channel "
                    f"selection, got shape {tuple(spatial.shape)}."
                )
            assert target.voxel_index is not None
            si, ri, ci = target.voxel_index
            s_dim, r_dim, c_dim = (int(d) for d in spatial.shape)
            if not (0 <= si < s_dim and 0 <= ri < r_dim and 0 <= ci < c_dim):
                raise InputError(
                    f"TargetSpec.voxel_index={target.voxel_index} out of bounds for "
                    f"spatial shape {(s_dim, r_dim, c_dim)}."
                )
            return spatial[si, ri, ci]

        if target.roi_mask is not None:
            spatial = (
                selected[0] if selected.ndim == 4 and int(selected.shape[0]) == 1 else selected
            )
            expected_shape = tuple(int(d) for d in target.roi_mask.shape)
            actual_shape = tuple(int(d) for d in spatial.shape)
            if actual_shape != expected_shape:
                raise InputError(
                    f"TargetSpec.roi_mask shape {expected_shape} does not match "
                    f"spatial output shape {actual_shape}."
                )
            mask_tensor = torch.as_tensor(
                np.array(target.roi_mask, dtype=np.bool_, copy=True),
                dtype=torch.bool,
                device=spatial.device,
            )
            masked_vals = spatial[mask_tensor]
            return masked_vals.mean() if target.reduction == "mean" else masked_vals.sum()

        return selected.mean() if target.reduction == "mean" else selected.sum()
