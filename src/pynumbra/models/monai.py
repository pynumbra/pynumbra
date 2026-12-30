# SPDX-License-Identifier: Apache-2.0
"""Optional MONAI 3D sliding-window segmentation/inference adapter."""

from __future__ import annotations

import importlib
import inspect
import json
import math
import pickle
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.artifacts.hashing import sha256_file
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import JSONValue, ProcessingStep, SpatialImage
from pynumbra.errors import ContractViolationError, InputError, UnsupportedInputError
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
    GradientResult,
    InspectionResult,
    ModelCapability,
    ModelSpec,
    ModelTask,
    PredictionBundle,
    TargetSpec,
)

__all__ = [
    "MonaiBundleAdapter",
    "MonaiModelAdapter",
    "MonaiSlidingWindowAdapter",
    "load_monai_bundle_adapter",
]

OutputKind = Literal["logits", "probabilities", "continuous_maps"]
BlendMode = Literal["constant", "gaussian"]
DTypeName = Literal["float32", "float64"]
_MAX_CONFIG_DEPTH = 64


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
        if (apply_softmax or apply_sigmoid) and output_kind != "logits":
            raise ContractViolationError(
                "apply_softmax and apply_sigmoid are only valid when output_kind == 'logits'."
            )
        if preprocess is not None and not callable(preprocess):
            raise ContractViolationError("preprocess must be callable or None.")
        if metadata is not None and not isinstance(cast(Any, metadata), Mapping):
            raise ContractViolationError("metadata must be a Mapping[str, JSONValue] or None.")

        caps: set[ModelCapability] = {ModelCapability.PREDICT}
        if output_kind == "logits":
            caps.add(ModelCapability.LOGITS)
            if apply_softmax or apply_sigmoid:
                caps.add(ModelCapability.PROBABILITIES)
        elif output_kind == "probabilities":
            caps.add(ModelCapability.PROBABILITIES)

        roi_tuple = (int(roi_size[0]), int(roi_size[1]), int(roi_size[2]))
        authoritative_meta: dict[str, JSONValue] = {
            "module_class": type(module).__name__,
            "roi_size": list(roi_tuple),
            "sw_batch_size": int(sw_batch_size),
            "overlap": float(overlap),
            "blend_mode": mode,
            "device": str(device),
            "dtype": dtype,
        }
        meta: dict[str, JSONValue] = {}
        if metadata is not None:
            meta.update(dict(metadata))
        meta.update(authoritative_meta)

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
            task=parse_task(task),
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
        image: SpatialImage | NDArray[Any] | Sequence[SpatialImage] | Mapping[str, SpatialImage],
        *,
        case_ref: CaseRef | None = None,
    ) -> PredictionBundle:
        """Execute tiled sliding-window inference without altering baseline module state.

        Per-channel ``SpatialImage.lineage`` is omitted when ``image`` is a
        multi-channel ``Sequence`` or ``Mapping`` collection.
        """
        torch, inferers = _import_monai()
        np_dtype = np.float32 if self._dtype_name == "float32" else np.float64

        geometry: SpatialGeometry | None = None
        lineage: list[ProcessingStep] = []
        if isinstance(image, SpatialImage):
            geometry = image.geometry
            lineage.extend(image.lineage)
            arr = np.array(image.array, dtype=np_dtype, copy=True)
        elif is_spatial_channel_collection(image):
            arr, geometry, _mode = stack_spatial_image_channels(
                cast(Sequence[SpatialImage] | Mapping[str, SpatialImage], image),
                dtype=np_dtype,
            )
            arr = np.array(arr, dtype=np_dtype, copy=True)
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
        elif arr.ndim == 4:
            arr = arr[np.newaxis, ...]
        elif arr.ndim != 5:
            raise InputError(
                "MonaiSlidingWindowAdapter expects 3D (S, R, C), 4D (C, S, R, C), "
                f"or 5D (B, C, S, R, C) input, got shape {arr.shape}."
            )

        x_tensor = torch.as_tensor(arr, device=self._device)
        self._module.to(self._device)
        training_state = snapshot_training_state(self._module)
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
            restore_training_state(training_state)

        tensor_map = _coerce_output_map(
            raw_out,
            output_name=self._output_name,
            tensor_type=torch.Tensor,
        )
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
            for key, out_arr in detached_np.items()
            if out_arr.ndim == len(self._spec.input_axes)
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
            geometry=matching_output_geometry(geometry, detached_np),
            case_ref=case_ref,
            lineage=tuple(lineage),
            output_axes=output_axes,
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


def _scan_config_object(parsed: Any) -> list[str]:
    """Detect MONAI markers, cycles, and excessive nesting iteratively."""
    found: set[str] = set()

    def _check_string(value: str) -> None:
        if "$" in value:
            found.add("$")
        if "%" in value:
            found.add("%")

    active: set[int] = set()
    stack: list[tuple[Any, int, bool]] = [(parsed, 0, True)]
    while stack:
        obj, depth, entering = stack.pop()
        if depth > _MAX_CONFIG_DEPTH:
            found.add("excessive_nesting")
            continue
        if isinstance(obj, Mapping):
            mapping = cast(Mapping[Any, Any], obj)
            obj_id = id(mapping)
            if not entering:
                active.discard(obj_id)
                continue
            if obj_id in active:
                found.add("cyclic_reference")
                continue
            active.add(obj_id)
            stack.append((mapping, depth, False))
            for key, value in mapping.items():
                if key == "_target_":
                    found.add("_target_")
                if isinstance(key, str):
                    _check_string(key)
                stack.append((value, depth + 1, True))
        elif isinstance(obj, list | tuple):
            seq = cast(Sequence[Any], obj)
            obj_id = id(seq)
            if not entering:
                active.discard(obj_id)
                continue
            if obj_id in active:
                found.add("cyclic_reference")
                continue
            active.add(obj_id)
            stack.append((seq, depth, False))
            for item in seq:
                stack.append((item, depth + 1, True))
        elif isinstance(obj, str):
            _check_string(obj)
    return sorted(found)


def _validate_config_suffix(relative: str, suffix: str) -> None:
    """Reject config extensions that cannot be inspected structurally."""
    if suffix in {".json", ".yaml", ".yml"}:
        return
    extension = suffix if suffix else "<none>"
    raise ContractViolationError(
        f"MONAI bundle config {relative!r} has unsupported extension {extension!r}; "
        "only .json, .yaml, and .yml configs can be safely inspected. Set "
        "trust_bundle_code=True only for a trusted bundle whose provenance you "
        "verified."
    )


def _scan_bundle_config_text(text: str, *, suffix: str, relative: str) -> list[str]:
    """Inspect decoded JSON/YAML bundle config text before parsing; fail closed."""
    _validate_config_suffix(relative, suffix)
    if suffix == ".json":
        try:
            parsed: Any = json.loads(text)
        except (ValueError, TypeError, RecursionError) as exc:
            raise ContractViolationError(
                f"MONAI bundle JSON config {relative!r} is not valid JSON ({exc}) and "
                "cannot be safely inspected. Fix the config or set trust_bundle_code=True "
                "only for a trusted bundle whose provenance you verified."
            ) from exc
        return _scan_config_object(parsed)
    if suffix in {".yaml", ".yml"}:
        try:
            yaml_mod: Any = importlib.import_module("yaml")
        except ImportError as exc:
            raise ContractViolationError(
                f"MONAI bundle YAML config {relative!r} cannot be safely inspected "
                "without PyYAML. Install PyYAML or set trust_bundle_code=True only "
                "for a trusted bundle whose provenance you verified."
            ) from exc
        safe_load = getattr(yaml_mod, "safe_load", None)
        if not callable(safe_load):
            raise ContractViolationError(
                f"MONAI bundle YAML config {relative!r} cannot be safely inspected "
                "because PyYAML does not provide safe_load. Set trust_bundle_code=True "
                "only for a trusted bundle whose provenance you verified."
            )
        try:
            parsed = safe_load(text)
        except Exception as exc:
            raise ContractViolationError(
                f"MONAI bundle YAML config {relative!r} could not be parsed with "
                f"yaml.safe_load ({type(exc).__name__}: {exc}) and cannot be safely "
                "inspected. Set trust_bundle_code=True only for a trusted bundle "
                "whose provenance you verified."
            ) from exc
        return _scan_config_object(parsed)
    raise AssertionError("Unreachable")  # pragma: no cover


def _resolve_bundle_path(root: Path, relative: str, label: str) -> Path:
    """Resolve ``relative`` strictly inside resolved ``root``; reject path traversal."""
    candidate_rel = Path(relative)
    if candidate_rel.is_absolute():
        raise ContractViolationError(f"{label} must be a relative path inside bundle_dir.")
    candidate = (root / candidate_rel).resolve()
    if not candidate.is_relative_to(root):
        raise ContractViolationError(
            f"{label} resolves outside bundle_dir; path traversal is rejected."
        )
    return candidate


def _create_monai_parser(parser_cls: Any, config_files: list[str]) -> Any:
    """Create a MONAI ``ConfigParser`` across legacy and current constructor APIs.

    Current MONAI releases expose ``ConfigParser(config=None, excludes=None, globals=None)``
    with ``read_config(config_files)``, while older or injected parsers accept
    ``config_files=...`` directly. Signature-adaptive construction supports both.
    """
    try:
        signature = inspect.signature(parser_cls)
    except (TypeError, ValueError):
        signature = None
    if signature is not None and "config_files" in signature.parameters:
        return parser_cls(config_files=config_files)
    try:
        parser = parser_cls()
    except TypeError:
        return parser_cls(config_files=config_files)
    read_config = getattr(parser, "read_config", None)
    if not callable(read_config):
        raise RuntimeError(
            "ConfigParser must accept config_files=... or provide read_config(config_files)."
        )
    read_config(config_files)
    return parser


class MonaiBundleAdapter:
    """Thin prediction-only adapter for a MONAI Bundle network with provenance metadata.

    The network object is supplied directly (or parsed by
    :func:`load_monai_bundle_adapter`) so constructing the adapter never imports
    ``torch`` or ``monai``; those imports happen lazily in :meth:`predict`.
    Whole-volume neural activations and gradients are intentionally not declared
    and raise :class:`~pynumbra.errors.CapabilityError`.

    Parameters
    ----------
    network : Any
        Callable network object expecting ``(batch, channel, slice, row, column)``.
    name : str
        Pseudonymous model identifier.
    task : ModelTask | str, optional
        Task family. Defaults to ``ModelTask.SEGMENTATION``.
    output_name : str, optional
        Output key for single-tensor outputs. Defaults to ``"output"``.
    output_kind : Literal["logits", "probabilities", "continuous_maps"], optional
        Semantic bucket of direct network outputs. Defaults to ``"logits"``.
    class_names : Sequence[str], optional
        Optional semantic class labels corresponding to output channels.
    device : str, optional
        Target PyTorch execution device. Defaults to ``"cpu"``.
    apply_softmax : bool, optional
        When ``True`` with ``output_kind == "logits"``, add class-axis softmax
        probabilities alongside raw logits. Defaults to ``False``.
    apply_sigmoid : bool, optional
        When ``True`` with ``output_kind == "logits"``, add sigmoid probabilities
        alongside raw logits. Defaults to ``False``.
    checkpoint_sha256 : str | None, optional
        Optional lowercase SHA-256 hex digest of bundle weights.
    metadata : Mapping[str, JSONValue] | None, optional
        Optional JSON-serializable provenance metadata.
    """

    def __init__(
        self,
        network: Any,
        *,
        name: str,
        task: ModelTask | str = ModelTask.SEGMENTATION,
        output_name: str = "output",
        output_kind: OutputKind = "logits",
        class_names: Sequence[str] = (),
        device: str = "cpu",
        apply_softmax: bool = False,
        apply_sigmoid: bool = False,
        checkpoint_sha256: str | None = None,
        metadata: Mapping[str, JSONValue] | None = None,
    ) -> None:
        if not callable(network):
            raise InputError("MonaiBundleAdapter requires a callable network object.")
        if type(name) is not str or not name.strip():
            raise ContractViolationError("MonaiBundleAdapter name must be a non-empty string.")
        if type(output_name) is not str or not output_name.strip():
            raise ContractViolationError(
                "MonaiBundleAdapter output_name must be a non-empty string."
            )
        if output_kind not in ("logits", "probabilities", "continuous_maps"):
            raise ContractViolationError(f"Unsupported output_kind: {output_kind!r}.")
        if apply_softmax and apply_sigmoid:
            raise ContractViolationError("Cannot enable both apply_softmax and apply_sigmoid.")
        if (apply_softmax or apply_sigmoid) and output_kind != "logits":
            raise ContractViolationError(
                "apply_softmax and apply_sigmoid require output_kind='logits'."
            )
        if type(device) is not str or not device.strip():
            raise ContractViolationError("MonaiBundleAdapter device must be a non-empty string.")
        if metadata is not None and not isinstance(cast(Any, metadata), Mapping):
            raise ContractViolationError("metadata must be a Mapping[str, JSONValue] or None.")

        caps: set[ModelCapability] = {ModelCapability.PREDICT}
        if output_kind == "logits":
            caps.add(ModelCapability.LOGITS)
            if apply_softmax or apply_sigmoid:
                caps.add(ModelCapability.PROBABILITIES)
        elif output_kind == "probabilities":
            caps.add(ModelCapability.PROBABILITIES)

        authoritative_meta: dict[str, JSONValue] = {
            "network_class": type(network).__name__,
            "output_kind": output_kind,
            "device": device,
        }
        meta: dict[str, JSONValue] = {}
        if metadata is not None:
            meta.update(dict(metadata))
        meta.update(authoritative_meta)

        self._network = network
        self._output_name = output_name
        self._output_kind: OutputKind = output_kind
        self._device = device
        self._apply_softmax = bool(apply_softmax)
        self._apply_sigmoid = bool(apply_sigmoid)
        self._spec = ModelSpec(
            name=name,
            adapter="monai_bundle",
            framework="monai",
            task=parse_task(task),
            input_axes=("batch", "channel", "slice", "row", "column"),
            output_names=(output_name,),
            capabilities=frozenset(caps),
            class_names=tuple(class_names),
            checkpoint_sha256=checkpoint_sha256,
            metadata=meta,
        )

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: str | Path,
        **kwargs: Any,
    ) -> MonaiModelAdapter:
        """Load a bundle adapter via :func:`load_monai_bundle_adapter`."""
        return load_monai_bundle_adapter(bundle_dir, **kwargs)

    @property
    def spec(self) -> ModelSpec:
        """Return the immutable model specification and provenance metadata."""
        return self._spec

    def capabilities(self) -> frozenset[ModelCapability]:
        """Return declared capabilities supported by this MONAI bundle adapter."""
        return self._spec.capabilities

    def predict(
        self,
        image: SpatialImage | NDArray[Any] | Sequence[SpatialImage] | Mapping[str, SpatialImage],
        *,
        case_ref: CaseRef | None = None,
    ) -> PredictionBundle:
        """Run deterministic ``eval()`` inference with lazy ``torch``/``monai`` import.

        Per-channel ``SpatialImage.lineage`` is omitted when ``image`` is a
        multi-channel ``Sequence`` or ``Mapping`` collection.
        """
        torch, _ = _import_monai()
        geometry: SpatialGeometry | None = None
        lineage: list[ProcessingStep] = []
        if isinstance(image, SpatialImage):
            geometry = image.geometry
            lineage.extend(image.lineage)
            arr = np.array(image.array, dtype=np.float32, copy=True)
        elif is_spatial_channel_collection(image):
            arr, geometry, _mode = stack_spatial_image_channels(
                cast(Sequence[SpatialImage] | Mapping[str, SpatialImage], image),
                dtype=np.float32,
            )
            arr = np.array(arr, dtype=np.float32, copy=True)
        else:
            arr = np.array(image, dtype=np.float32, copy=True)
        if arr.ndim == 3:
            arr = arr[np.newaxis, np.newaxis, ...]
        elif arr.ndim == 4:
            arr = arr[np.newaxis, ...]
        elif arr.ndim != 5:
            raise InputError(
                "MonaiBundleAdapter expects 3D (S, R, C), 4D (C, S, R, C), "
                f"or 5D (B, C, S, R, C) input, got shape {arr.shape}."
            )

        x_tensor = torch.as_tensor(arr, device=self._device)
        to_fn = getattr(self._network, "to", None)
        if callable(to_fn):
            to_fn(self._device)
        training_state = snapshot_training_state(self._network)
        eval_fn = getattr(self._network, "eval", None)
        if callable(eval_fn):
            eval_fn()
        try:
            with torch.no_grad():
                raw_out = self._network(x_tensor)
        finally:
            restore_training_state(training_state)

        tensor_map = _coerce_output_map(
            raw_out,
            output_name=self._output_name,
            tensor_type=torch.Tensor,
        )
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
            for key, out_arr in detached_np.items()
            if out_arr.ndim == len(self._spec.input_axes)
        }
        step = ProcessingStep(
            name="model.monai_bundle",
            parameters={
                "model_name": self._spec.name,
                "adapter": self._spec.adapter,
                "output_kind": self._output_kind,
                "output_name": self._output_name,
                "device": self._device,
                "network_key": self._spec.metadata.get("network_key"),
                "checkpoint_sha256": self._spec.checkpoint_sha256,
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
            lineage=(*lineage, step),
            output_axes=output_axes,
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
        """Reject whole-volume layer inspection for external bundle networks."""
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
        """Reject gradient requests for external bundle networks."""
        del image, target, case_ref
        self._spec.require(ModelCapability.GRADIENTS)
        raise AssertionError("Unreachable")  # pragma: no cover


# Public alias matching the requested ``MonaiModelAdapter.from_bundle`` entry point.
MonaiModelAdapter = MonaiBundleAdapter


def load_monai_bundle_adapter(
    bundle_dir: str | Path,
    *,
    name: str,
    task: ModelTask | str = "segmentation",
    config_files: Sequence[str] = ("configs/inference.json",),
    network_key: str = "network_def",
    checkpoint_relpath: str | None = "models/model.pt",
    device: str = "cpu",
    trust_bundle_code: bool = False,
    allow_unsafe_pickle: bool = False,
    parser_factory: Callable[..., Any] | None = None,
    **adapter_kwargs: Any,
) -> MonaiModelAdapter:
    """Load a MONAI Bundle network with strict code-trust and path-safety gates.

    Before invoking any parser, every listed config file is inspected with
    structured, fail-closed decoding: JSON uses strict ``json.loads``, and YAML
    uses lazily imported ``yaml.safe_load``. Decoded structures are walked for
    ``_target_`` keys and MONAI ``$`` ConfigExpression or ``%`` external-macro
    syntax. If any are found and ``trust_bundle_code`` is not ``True``, loading
    is refused with :class:`~pynumbra.errors.ContractViolationError`. Malformed
    JSON/YAML, unavailable PyYAML, and unknown config extensions also fail closed
    unless ``trust_bundle_code=True``. All config and checkpoint paths must
    resolve strictly inside ``bundle_dir``; path traversal is rejected. Config
    and checkpoint files are SHA-256 hashed and recorded in adapter metadata;
    the checkpoint digest is stored in ``ModelSpec.checkpoint_sha256``.

    PyTorch weights are loaded with ``weights_only=True`` by default. Loading
    falls back to ``weights_only=False`` only when ``allow_unsafe_pickle=True``
    is passed explicitly. When ``parser_factory`` is injected (offline tests or
    custom parsing), the checkpoint is hashed but weights are not loaded through
    ``torch``; the injected parser/network owns weight restoration.

    Parameters
    ----------
    bundle_dir : str | pathlib.Path
        Bundle root directory.
    name : str
        Pseudonymous model identifier.
    task : ModelTask | str, optional
        Task family. Defaults to ``"segmentation"``.
    config_files : Sequence[str], optional
        Relative config paths inside ``bundle_dir``.
        Defaults to ``("configs/inference.json",)``.
    network_key : str, optional
        Config key resolved via ``parser.get_parsed_content(network_key)``.
        Defaults to ``"network_def"``.
    checkpoint_relpath : str | None, optional
        Relative checkpoint path inside ``bundle_dir``, or ``None`` to skip
        checkpoint hashing and loading. Defaults to ``"models/model.pt"``.
    device : str, optional
        Target PyTorch execution device. Defaults to ``"cpu"``.
    trust_bundle_code : bool, optional
        Explicit opt-in to parse configs containing ``_target_`` keys or ``$``
        expressions. Defaults to ``False``.
    allow_unsafe_pickle : bool, optional
        Explicit opt-in to load checkpoints that fail ``weights_only=True``.
        Defaults to ``False``.
    parser_factory : Callable[..., Any] | None, optional
        Optional injection called as ``parser_factory(config_files=[...])``
        returning an object with ``get_parsed_content(key)``. When supplied,
        ``monai`` and ``torch`` are not imported.
    **adapter_kwargs : Any
        Extra keyword arguments forwarded to :class:`MonaiBundleAdapter` (for
        example ``output_name``, ``output_kind``, ``class_names``).

    Returns
    -------
    MonaiModelAdapter
        Adapter (``MonaiBundleAdapter`` alias) holding the parsed callable network
        and full file-hash provenance.
    """
    raw_trust: Any = trust_bundle_code
    if not isinstance(raw_trust, bool):
        raise ContractViolationError(
            f"trust_bundle_code must be a bool, got {trust_bundle_code!r}."
        )
    raw_unsafe: Any = allow_unsafe_pickle
    if not isinstance(raw_unsafe, bool):
        raise ContractViolationError(
            f"allow_unsafe_pickle must be a bool, got {allow_unsafe_pickle!r}."
        )
    if type(name) is not str or not name.strip():
        raise ContractViolationError("name must be a non-empty string.")
    if type(network_key) is not str or not network_key.strip():
        raise ContractViolationError("network_key must be a non-empty string.")
    if type(device) is not str or not device.strip():
        raise ContractViolationError("device must be a non-empty string.")
    if parser_factory is not None and not callable(parser_factory):
        raise ContractViolationError("parser_factory must be callable or None.")
    raw_configs = tuple(config_files)
    if not raw_configs:
        raise ContractViolationError("config_files must contain at least one relative config path.")
    for rel in raw_configs:
        if type(rel) is not str or not rel.strip():
            raise ContractViolationError("config_files entries must be non-empty strings.")
    if checkpoint_relpath is not None and (
        type(checkpoint_relpath) is not str or not checkpoint_relpath.strip()
    ):
        raise ContractViolationError("checkpoint_relpath must be a non-empty string or None.")

    root = Path(bundle_dir)
    if not root.is_dir():
        raise InputError("bundle_dir does not exist or is not a directory.")
    root = root.resolve()

    resolved_configs: list[Path] = []
    config_digests: dict[str, str] = {}
    violations: dict[str, list[str]] = {}
    for rel in raw_configs:
        config_path = _resolve_bundle_path(root, rel, f"config_files entry {rel!r}")
        if not config_path.is_file():
            raise InputError(f"MONAI bundle config file {rel!r} does not exist.")
        resolved_configs.append(config_path)
        config_digests[rel] = sha256_file(config_path)
        if trust_bundle_code:
            continue
        suffix = config_path.suffix.lower()
        _validate_config_suffix(rel, suffix)
        try:
            text = config_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise InputError(
                f"MONAI bundle config file {rel!r} could not be read as UTF-8 text: {exc}"
            ) from exc
        markers = _scan_bundle_config_text(text, suffix=suffix, relative=rel)
        if markers:
            violations[rel] = markers
    if violations:
        detail = "; ".join(
            f"{rel}: {', '.join(markers)} items" for rel, markers in violations.items()
        )
        raise ContractViolationError(
            "MONAI Bundle configs can execute Python objects or resolve external "
            f"config expressions/macros (found {detail}). `_target_` instantiates "
            "arbitrary Python objects, `$` marks MONAI ConfigExpression syntax, "
            "and `%` marks external config macro references. Cyclic references and "
            "excessive nesting also fail closed. Set trust_bundle_code=True only for "
            "a trusted bundle whose provenance you verified."
        )

    checkpoint_path: Path | None = None
    checkpoint_digest: str | None = None
    if checkpoint_relpath is not None:
        checkpoint_path = _resolve_bundle_path(root, checkpoint_relpath, "checkpoint_relpath")
        if not checkpoint_path.is_file():
            raise InputError(f"MONAI bundle checkpoint {checkpoint_relpath!r} does not exist.")
        checkpoint_digest = sha256_file(checkpoint_path)

    parser: Any
    if parser_factory is not None:
        parser = parser_factory(config_files=[str(path) for path in resolved_configs])
    else:
        try:
            bundle_mod = importlib.import_module("monai.bundle")
        except ImportError as exc:
            raise UnsupportedInputError(
                "load_monai_bundle_adapter requires the optional 'monai' extra. "
                "Install with `pip install 'pynumbra[monai]'`."
            ) from exc
        parser_cls = getattr(bundle_mod, "ConfigParser", None)
        if parser_cls is None:
            raise UnsupportedInputError(
                "monai.bundle.ConfigParser is unavailable in the installed monai package."
            )
        try:
            parser = _create_monai_parser(parser_cls, [str(path) for path in resolved_configs])
        except Exception as exc:
            raise InputError(
                f"Failed to parse MONAI bundle config ({type(exc).__name__}): {exc}"
            ) from exc
    getter = getattr(parser, "get_parsed_content", None)
    if not callable(getter):
        raise InputError("MONAI bundle parser must provide get_parsed_content(key).")
    try:
        network = getter(network_key)
    except Exception as exc:
        raise InputError(
            f"Failed to resolve MONAI bundle network key {network_key!r} "
            f"({type(exc).__name__}): {exc}"
        ) from exc
    if network is None:
        raise InputError(f"MONAI bundle config key {network_key!r} resolved to None.")
    if not callable(network):
        raise InputError(
            f"MONAI bundle config key {network_key!r} must resolve to a callable network."
        )

    reserved_collisions = sorted(
        k for k in ("name", "task", "device", "checkpoint_sha256") if k in adapter_kwargs
    )
    if reserved_collisions:
        raise ContractViolationError(
            "Do not pass loader-owned keyword argument(s) in adapter_kwargs: "
            f"{reserved_collisions}."
        )
    caller_metadata = adapter_kwargs.pop("metadata", None)
    if caller_metadata is not None and not isinstance(caller_metadata, Mapping):
        raise ContractViolationError("metadata must be a Mapping[str, JSONValue] or None.")

    weights_loaded = False
    weights_only_used: bool | None = None
    if parser_factory is None and checkpoint_path is not None:
        loader = getattr(network, "load_state_dict", None)
        if not callable(loader):
            raise InputError(
                f"MONAI bundle network {type(network).__name__} does not provide a callable "
                "load_state_dict(...) method; cannot load checkpoint weights."
            )
        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise UnsupportedInputError(
                "Loading MONAI bundle weights requires the optional 'monai' extra. "
                "Install with `pip install 'pynumbra[monai]'`."
            ) from exc
        device_fn = getattr(torch, "device", None)
        if callable(device_fn):
            try:
                device_fn(device)
            except Exception as exc:
                raise InputError(f"Invalid torch device {device!r}: {exc}") from exc
        state: Any
        try:
            state = torch.load(checkpoint_path, map_location=device, weights_only=True)
            weights_only_used = True
        except Exception as exc:
            err_msg = str(exc).lower()
            is_pickle_rejection = isinstance(exc, pickle.UnpicklingError) or (
                isinstance(exc, ValueError | RuntimeError)
                and any(
                    tok in err_msg for tok in ("weights only", "weights_only", "unpickl", "pickle")
                )
            )
            if not is_pickle_rejection:
                raise InputError(
                    f"Failed to load MONAI bundle checkpoint ({type(exc).__name__}): {exc}"
                ) from exc
            if not allow_unsafe_pickle:
                raise UnsupportedInputError(
                    "Rejected MONAI bundle checkpoint under weights_only=True. "
                    "Set allow_unsafe_pickle=True only for a trusted checkpoint whose "
                    "provenance you verified."
                ) from exc
            try:
                state = torch.load(checkpoint_path, map_location=device, weights_only=False)
            except Exception as unsafe_exc:
                raise InputError(
                    "Failed to load MONAI bundle checkpoint "
                    f"({type(unsafe_exc).__name__}): {unsafe_exc}"
                ) from unsafe_exc
            weights_only_used = False
        if not isinstance(state, Mapping):
            raise UnsupportedInputError(
                "MONAI bundle checkpoint must contain a state_dict mapping."
            )
        state_map = dict(cast(Mapping[Any, Any], state))
        if not state_map:
            raise UnsupportedInputError("MONAI bundle checkpoint contains an empty state_dict.")
        try:
            loader(state_map)
        except Exception as exc:
            raise InputError(
                f"Failed to load MONAI bundle checkpoint into network ({type(exc).__name__}): {exc}"
            ) from exc
        weights_loaded = True

    authoritative_meta: dict[str, JSONValue] = {
        "bundle_config_files": [str(rel) for rel in raw_configs],
        "config_sha256": {str(rel): digest for rel, digest in config_digests.items()},
        "network_key": network_key,
        "trust_bundle_code": trust_bundle_code,
        "weights_loaded": weights_loaded,
        "weights_only": weights_only_used,
        "checkpoint_relpath": checkpoint_relpath,
        "checkpoint_sha256": checkpoint_digest,
    }
    meta: dict[str, JSONValue] = {}
    if caller_metadata is not None:
        meta.update(dict(cast(Mapping[str, JSONValue], caller_metadata)))
    meta.update(authoritative_meta)
    return MonaiBundleAdapter(
        network,
        name=name,
        task=task,
        device=device,
        checkpoint_sha256=checkpoint_digest,
        metadata=meta,
        **adapter_kwargs,
    )
