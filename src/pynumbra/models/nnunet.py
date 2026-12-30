# SPDX-License-Identifier: Apache-2.0
"""Thin optional nnU-Net v2 3D segmentation adapter with provenance and safe loading.

The adapter wraps either an injected duck-typed predictor (for offline use and
tests) or a trained model folder loaded through the optional ``nnunetv2``
package. It never bundles weights, never imports ``torch`` or ``nnunetv2`` at
module import time, and declares truthful prediction-only capabilities.
"""

from __future__ import annotations

import importlib
import inspect
import math
from collections.abc import Mapping, Sequence
from pathlib import Path, PureWindowsPath
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.artifacts.hashing import aggregate_sha256, sha256_file
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import JSONValue, ProcessingStep, SpatialImage
from pynumbra.errors import (
    ContractViolationError,
    GeometryError,
    InputError,
    UnsupportedInputError,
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

__all__ = ["NNUNetV2Adapter"]

Spacing = tuple[float, float, float]
FoldSpec = int | str


def _validate_nonempty_str(value: Any, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise ContractViolationError(f"{name} must be a non-empty string.")
    return value


def _validate_checkpoint_name(value: Any) -> str:
    """Validate a plain checkpoint filename with no path components or traversal."""
    if type(value) is not str or not value.strip():
        raise ContractViolationError("checkpoint_name must be a non-empty filename string.")
    if value != value.strip():
        raise ContractViolationError(
            "checkpoint_name must not have leading or trailing whitespace."
        )
    if "/" in value or "\\" in value:
        raise ContractViolationError(
            "checkpoint_name must be a plain filename with no path separators."
        )
    if value in {".", ".."} or "\x00" in value:
        raise ContractViolationError(
            "checkpoint_name must be a plain filename without traversal or control characters."
        )
    windows_path = PureWindowsPath(value)
    if Path(value).name != value or windows_path.name != value:
        raise ContractViolationError(
            "checkpoint_name must be a plain filename with no path components."
        )
    if Path(value).is_absolute() or windows_path.is_absolute() or bool(windows_path.drive):
        raise ContractViolationError(
            "checkpoint_name must not be an absolute path or include a drive prefix."
        )
    return value


def _validate_bool_option(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ContractViolationError(f"{name} must be a bool, got {value!r}.")
    return value


def _validate_positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise ContractViolationError(f"{name} must be a finite positive float, got {value!r}.")
    raw = cast(int | float | np.integer | np.floating, value)
    result = float(raw.item() if isinstance(raw, np.generic) else raw)
    if not math.isfinite(result) or result <= 0.0:
        raise ContractViolationError(f"{name} must be a finite positive float, got {value!r}.")
    return result


def _validate_tile_step_size(tile_step_size: Any) -> float:
    value = _validate_positive_float(tile_step_size, "tile_step_size")
    if value > 1.0:
        raise ContractViolationError(f"tile_step_size must lie in (0, 1], got {tile_step_size!r}.")
    return value


def _validate_spacing(spacing: Sequence[float] | None) -> Spacing | None:
    if spacing is None:
        return None
    if isinstance(spacing, str | bytes | bytearray):
        raise ContractViolationError("spacing must be a 3-tuple of positive finite floats.")
    try:
        entries = tuple(spacing)
    except TypeError as exc:
        raise ContractViolationError(
            "spacing must be a 3-tuple of positive finite floats."
        ) from exc
    if len(entries) != 3:
        raise ContractViolationError(
            "spacing must contain exactly 3 entries (slice_mm, row_mm, col_mm), "
            f"got {len(entries)}."
        )
    s0 = _validate_positive_float(entries[0], "spacing[0]")
    s1 = _validate_positive_float(entries[1], "spacing[1]")
    s2 = _validate_positive_float(entries[2], "spacing[2]")
    return (s0, s1, s2)


def _validate_folds(folds: Sequence[FoldSpec]) -> tuple[FoldSpec, ...]:
    try:
        entries = tuple(folds)
    except TypeError as exc:
        raise ContractViolationError(
            "folds must be a non-empty sequence of non-negative ints or strings."
        ) from exc
    if not entries:
        raise ContractViolationError(
            "folds must be a non-empty sequence of non-negative ints or strings."
        )
    validated: list[FoldSpec] = []
    for entry in entries:
        if isinstance(entry, bool | np.bool_):
            raise ContractViolationError(f"Invalid fold specification: {entry!r}.")
        if isinstance(entry, int | np.integer):
            fold_int = int(entry)
            if fold_int < 0:
                raise ContractViolationError(f"fold index must be >= 0, got {fold_int}.")
            validated.append(fold_int)
        elif type(entry) is str:
            if not entry or entry != entry.strip() or any(ch.isspace() for ch in entry):
                raise ContractViolationError(
                    f"String fold specification must not be empty or contain whitespace: {entry!r}."
                )
            if (
                "/" in entry
                or "\\" in entry
                or ".." in entry
                or entry == "."
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in entry)
            ):
                raise ContractViolationError(
                    "String fold specification must not contain path separators, '..', "
                    f"or control characters: {entry!r}."
                )
            validated.append(entry)
        else:
            raise ContractViolationError(f"Invalid fold specification: {entry!r}.")
    return tuple(validated)


def _folds_json(folds: Sequence[FoldSpec]) -> list[JSONValue]:
    values: list[JSONValue] = []
    for fold in folds:
        values.append(int(fold) if isinstance(fold, int) else str(fold))
    return values


def _import_nnunet_predictor_class() -> tuple[Any, Any]:
    """Lazily import ``torch`` and ``nnUNetPredictor`` with an actionable error."""
    try:
        torch = importlib.import_module("torch")
        pred_mod = importlib.import_module("nnunetv2.inference.predict_from_raw_data")
    except ImportError as exc:
        raise UnsupportedInputError(
            "NNUNetV2Adapter.from_model_folder requires the optional 'nnunetv2' and 'torch' "
            "packages. Install nnunetv2 separately in the active environment; PyNumbra does "
            "not bundle external model packages or weights."
        ) from exc
    predictor_cls = getattr(pred_mod, "nnUNetPredictor", None)
    if predictor_cls is None:
        raise UnsupportedInputError(
            "nnunetv2.inference.predict_from_raw_data.nnUNetPredictor is unavailable in the "
            "installed nnunetv2 package."
        )
    return torch, predictor_cls


def _resolve_contained_path(model_folder: Path, candidate: Path, label: str) -> Path:
    """Resolve a path and reject symlinks or traversal escaping model_folder."""
    resolved = candidate.resolve()
    if not resolved.is_relative_to(model_folder):
        raise ContractViolationError(
            f"{label} resolves outside model_folder; "
            "path traversal or escaping symbolic links are rejected."
        )
    return resolved


def _resolve_contained_checkpoint(model_folder: Path, candidate: Path) -> Path:
    """Resolve a checkpoint path and reject symlinks or paths escaping model_folder."""
    return _resolve_contained_path(model_folder, candidate, f"Checkpoint path {candidate.name!r}")


def _discover_checkpoint_files(
    model_folder: Path,
    folds: tuple[FoldSpec, ...],
    checkpoint_name: str,
) -> list[Path]:
    root = model_folder.resolve()
    if any(isinstance(fold, str) and fold == "all" for fold in folds):
        fold_dirs = sorted(
            path for path in root.iterdir() if path.is_dir() and path.name.startswith("fold_")
        )
        existing: list[Path] = []
        for directory in fold_dirs:
            candidate = directory / checkpoint_name
            if candidate.is_file():
                existing.append(_resolve_contained_checkpoint(root, candidate))
        if existing:
            return existing
        direct = root / checkpoint_name
        if direct.is_file():
            return [_resolve_contained_checkpoint(root, direct)]
        raise InputError(
            f"No checkpoint named {checkpoint_name!r} found under the supplied model_folder "
            "for folds='all'."
        )
    requested = list(folds)
    resolved_paths: list[Path] = []
    missing: list[FoldSpec] = []
    for fold in requested:
        path = root / f"fold_{fold}" / checkpoint_name
        if path.is_file():
            resolved_paths.append(_resolve_contained_checkpoint(root, path))
        else:
            missing.append(fold)
    if not missing:
        return resolved_paths
    direct = root / checkpoint_name
    if len(requested) == 1 and direct.is_file():
        return [_resolve_contained_checkpoint(root, direct)]
    raise InputError(
        f"No checkpoint named {checkpoint_name!r} found for requested fold(s) {missing!r}."
    )


def _require_aligned_channel(first: SpatialImage, other: SpatialImage, name: str) -> None:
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
    if not np.allclose(fg.affine, og.affine, atol=1e-4, rtol=0.0):
        raise GeometryError(f"{name} affine does not align with channel 0 within 1e-4 mm.")


def _coerce_label_map(raw: Any, spatial_shape: tuple[int, int, int]) -> NDArray[Any]:
    arr = np.asarray(raw)
    if not (np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.dtype(np.bool_)):
        raise InputError(
            f"nnU-Net predicted labels must have integer or bool dtype, got {arr.dtype}."
        )
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3 or tuple(int(d) for d in arr.shape) != spatial_shape:
        raise InputError(
            f"nnU-Net predicted label shape {arr.shape} does not match input spatial "
            f"shape {spatial_shape}."
        )
    return arr


class NNUNetV2Adapter:
    """Thin prediction-only adapter for nnU-Net v2 3D segmentation pipelines.

    The adapter never claims activation or gradient capabilities
    (``supports_gradients=False``, ``supports_activations=False``); calling
    :meth:`inspect` or :meth:`input_gradient` raises
    :class:`~pynumbra.errors.CapabilityError`.

    Parameters
    ----------
    predictor : Any
        Predictor object providing ``predict_single_npy_array(input_image,
        image_properties, segmentation_previous_stage=None,
        output_file_truncated=None, save_or_return_probabilities=False)``.
    name : str
        Pseudonymous model identifier.
    spacing : Sequence[float] | None, optional
        Explicit ``(slice_mm, row_mm, col_mm)`` spacing required only when
        predicting from raw ``(C, D, H, W)`` NumPy arrays.
    return_probabilities : bool, optional
        When ``True``, request ``(segmentation, probabilities)`` from the
        predictor and populate ``PredictionBundle.probabilities``. When ``False``,
        populate a boolean foreground mask from the predicted label map.
        Defaults to ``False``.
    class_names : Sequence[str], optional
        Optional semantic class labels corresponding to output channels.
    checkpoint_sha256 : str | None, optional
        Optional lowercase 64-character SHA-256 hex digest of checkpoint weights.
    metadata : Mapping[str, JSONValue] | None, optional
        Optional non-sensitive JSON-serializable metadata merged with provenance.
    tile_step_size : float, optional
        Sliding-window tile step size in ``(0, 1]``. Defaults to ``0.5``.
    use_gaussian : bool, optional
        Sliding-window Gaussian weighting flag. Defaults to ``True``.
    use_mirroring : bool, optional
        Test-time mirroring flag. Defaults to ``True``.
    folds : Sequence[int | str], optional
        Model fold identifiers used for provenance. Defaults to ``(0,)``.
    output_name : str | None, optional
        Output key; defaults to ``"probabilities"`` or ``"mask"``.
    """

    def __init__(
        self,
        predictor: Any,
        *,
        name: str,
        spacing: Sequence[float] | None = None,
        return_probabilities: bool = False,
        class_names: Sequence[str] = (),
        checkpoint_sha256: str | None = None,
        metadata: Mapping[str, JSONValue] | None = None,
        tile_step_size: float = 0.5,
        use_gaussian: bool = True,
        use_mirroring: bool = True,
        folds: Sequence[FoldSpec] = (0,),
        output_name: str | None = None,
    ) -> None:
        predict_fn = getattr(predictor, "predict_single_npy_array", None)
        if not callable(predict_fn):
            raise ContractViolationError(
                "predictor must provide a callable predict_single_npy_array(...) method."
            )
        model_name = _validate_nonempty_str(name, "name")
        spacing_tuple = _validate_spacing(spacing)
        return_probs = _validate_bool_option(return_probabilities, "return_probabilities")
        tile = _validate_tile_step_size(tile_step_size)
        gaussian = _validate_bool_option(use_gaussian, "use_gaussian")
        mirroring = _validate_bool_option(use_mirroring, "use_mirroring")
        folds_tuple = _validate_folds(folds)
        if output_name is None:
            resolved_output = "probabilities" if return_probs else "mask"
        else:
            resolved_output = _validate_nonempty_str(output_name, "output_name")

        caps: set[ModelCapability] = {ModelCapability.PREDICT}
        if return_probs:
            caps.add(ModelCapability.PROBABILITIES)

        base_meta: dict[str, JSONValue] = {
            "predictor_class": type(predictor).__name__,
            "spacing_mm": (
                [float(spacing_tuple[0]), float(spacing_tuple[1]), float(spacing_tuple[2])]
                if spacing_tuple is not None
                else None
            ),
            "tile_step_size": tile,
            "use_gaussian": gaussian,
            "use_mirroring": mirroring,
            "folds": _folds_json(folds_tuple),
            "return_probabilities": return_probs,
            "output_name": resolved_output,
        }
        merged_meta: dict[str, JSONValue] = {}
        if metadata is not None:
            if not isinstance(cast(Any, metadata), Mapping):
                raise ContractViolationError("metadata must be a Mapping[str, JSONValue] or None.")
            merged_meta.update(dict(metadata))
        merged_meta.update(base_meta)

        self._predictor = predictor
        self._spacing = spacing_tuple
        self._return_probabilities = return_probs
        self._output_name = resolved_output
        self._folds = folds_tuple
        self._tile_step_size = tile
        self._use_gaussian = gaussian
        self._use_mirroring = mirroring
        self._spec = ModelSpec(
            name=model_name,
            adapter="nnunet_v2",
            framework="nnunetv2",
            task=ModelTask.SEGMENTATION,
            input_axes=("channel", "slice", "row", "column"),
            output_names=(resolved_output,),
            capabilities=frozenset(caps),
            class_names=tuple(class_names),
            checkpoint_sha256=checkpoint_sha256,
            metadata=merged_meta,
        )

    @classmethod
    def from_model_folder(
        cls,
        model_folder: str | Path,
        *,
        name: str,
        folds: tuple[int | str, ...] = (0,),
        checkpoint_name: str = "checkpoint_final.pth",
        device: str = "cpu",
        tile_step_size: float = 0.5,
        use_gaussian: bool = True,
        use_mirroring: bool = True,
        return_probabilities: bool = False,
        allow_unsafe_pickle: bool = False,
        class_names: tuple[str, ...] = (),
    ) -> NNUNetV2Adapter:
        """Build an adapter from a trained nnU-Net v2 model folder.

        Because nnU-Net v2 checkpoint loading uses ``torch.load`` with pickled
        metadata that can execute arbitrary code, this constructor refuses to
        run unless ``allow_unsafe_pickle=True`` is passed explicitly after
        verifying checkpoint provenance.

        Parameters
        ----------
        model_folder : str | pathlib.Path
            Trained model folder containing ``fold_<k>/<checkpoint_name>`` or
            ``<checkpoint_name>`` checkpoints.
        name : str
            Pseudonymous model identifier.
        folds : tuple[int | str, ...], optional
            Fold identifiers or ``("all",)``. Defaults to ``(0,)``.
        checkpoint_name : str, optional
            Plain checkpoint filename with no path separators, drive prefix,
            or traversal components. Defaults to ``"checkpoint_final.pth"``.
            Discovered checkpoint paths must resolve strictly inside the
            resolved ``model_folder`` (symlink escapes are rejected).
        device : str, optional
            PyTorch device string. Defaults to ``"cpu"``.
        tile_step_size : float, optional
            Sliding-window tile step size in ``(0, 1]``. Defaults to ``0.5``.
        use_gaussian : bool, optional
            Gaussian sliding-window weighting flag. Defaults to ``True``.
        use_mirroring : bool, optional
            Test-time mirroring flag. Defaults to ``True``.
        return_probabilities : bool, optional
            Request probability maps instead of labels. Defaults to ``False``.
        allow_unsafe_pickle : bool, optional
            Explicit opt-in required to load pickled nnU-Net checkpoints.
            Defaults to ``False``.
        class_names : tuple[str, ...], optional
            Optional semantic class labels.

        Returns
        -------
        NNUNetV2Adapter
            Initialized adapter with hashed checkpoint and sliding-window provenance.

        Raises
        ------
        ContractViolationError
            If ``allow_unsafe_pickle`` is not explicitly ``True``, if
            ``checkpoint_name`` is not a plain filename, or if a discovered
            checkpoint resolves outside ``model_folder``.
        InputError
            If the model folder or checkpoint files are missing or invalid.
        UnsupportedInputError
            If ``nnunetv2`` or ``torch`` is not installed.
        """
        if allow_unsafe_pickle is not True:
            raise ContractViolationError(
                "NNUNetV2Adapter.from_model_folder refuses to load nnU-Net v2 checkpoints "
                "because nnU-Net uses torch.load with pickled metadata that can execute "
                "arbitrary code. Verify checkpoint provenance and pass "
                "allow_unsafe_pickle=True explicitly."
            )
        model_name = _validate_nonempty_str(name, "name")
        checkpoint_file_name = _validate_checkpoint_name(checkpoint_name)
        device_name = _validate_nonempty_str(device, "device")
        folds_tuple = _validate_folds(folds)
        tile = _validate_tile_step_size(tile_step_size)
        gaussian = _validate_bool_option(use_gaussian, "use_gaussian")
        mirroring = _validate_bool_option(use_mirroring, "use_mirroring")
        return_probs = _validate_bool_option(return_probabilities, "return_probabilities")

        folder_input = Path(model_folder)
        if not folder_input.is_dir():
            raise InputError("model_folder does not exist or is not a directory.")
        folder = folder_input.resolve()
        config_sha256: dict[str, JSONValue] = {}
        for cfg_name in ("plans.json", "dataset.json", "dataset_fingerprint.json"):
            cfg_candidate = folder / cfg_name
            if cfg_candidate.is_symlink() or cfg_candidate.exists():
                resolved_cfg = _resolve_contained_path(
                    folder, cfg_candidate, f"Config file {cfg_name!r}"
                )
                if resolved_cfg.is_file():
                    config_sha256[cfg_name] = sha256_file(resolved_cfg)
        checkpoint_files = _discover_checkpoint_files(folder, folds_tuple, checkpoint_file_name)
        digests = [sha256_file(path) for path in checkpoint_files]
        digest = digests[0] if len(digests) == 1 else aggregate_sha256(digests)

        torch, predictor_cls = _import_nnunet_predictor_class()
        try:
            torch_device = torch.device(device_name)
        except Exception as exc:
            raise InputError(f"Invalid torch device {device_name!r}: {exc}") from exc

        constructor_kwargs: dict[str, Any] = {
            "tile_step_size": tile,
            "use_gaussian": gaussian,
            "use_mirroring": mirroring,
            "device": torch_device,
            "verbose": False,
            "verbose_preprocessing": False,
            "allow_tqdm": False,
        }
        try:
            signature = inspect.signature(predictor_cls)
            accepts_var_kwargs = any(
                param.kind == inspect.Parameter.VAR_KEYWORD
                for param in signature.parameters.values()
            )
            if not accepts_var_kwargs:
                constructor_kwargs = {
                    key: value
                    for key, value in constructor_kwargs.items()
                    if key in signature.parameters
                }
        except (TypeError, ValueError):
            pass
        try:
            predictor = predictor_cls(**constructor_kwargs)
        except Exception as exc:
            raise InputError(
                f"Failed to construct nnUNetPredictor ({type(exc).__name__}): {exc}"
            ) from exc

        init_fn = getattr(predictor, "initialize_from_trained_model_folder", None)
        if not callable(init_fn):
            raise InputError(
                "nnUNetPredictor must provide initialize_from_trained_model_folder(...)."
            )
        use_folds: Any
        if any(isinstance(fold, str) and fold == "all" for fold in folds_tuple):
            use_folds = None
        else:
            use_folds = tuple(
                int(fold) if isinstance(fold, str) and fold.isdigit() else fold
                for fold in folds_tuple
            )
        try:
            init_fn(
                model_folder=str(folder),
                use_folds=use_folds,
                checkpoint_name=checkpoint_file_name,
            )
        except Exception as exc:
            raise InputError(f"Failed to initialize nnU-Net v2 predictor: {exc}") from exc

        extra_meta: dict[str, JSONValue] = {
            "device": device_name,
            "checkpoint_name": checkpoint_file_name,
            "checkpoint_count": len(checkpoint_files),
            "checkpoint_sha256": digest,
            "config_sha256": config_sha256,
        }
        return cls(
            predictor,
            name=model_name,
            return_probabilities=return_probs,
            class_names=class_names,
            checkpoint_sha256=digest,
            metadata=extra_meta,
            tile_step_size=tile,
            use_gaussian=gaussian,
            use_mirroring=mirroring,
            folds=folds_tuple,
        )

    @property
    def spec(self) -> ModelSpec:
        """Return the immutable model specification and capability manifest."""
        return self._spec

    def capabilities(self) -> frozenset[ModelCapability]:
        """Return declared capabilities (prediction and optional probabilities only)."""
        return self._spec.capabilities

    def _prepare_input(
        self,
        image: SpatialImage | NDArray[Any] | Sequence[SpatialImage] | Mapping[str, SpatialImage],
    ) -> tuple[
        NDArray[np.float32],
        SpatialGeometry | None,
        Spacing,
        str,
        list[ProcessingStep],
    ]:
        if isinstance(image, SpatialImage):
            arr = np.asarray(image.array, dtype=np.float32)[np.newaxis, ...]
            return (
                arr,
                image.geometry,
                image.geometry.spacing,
                "single_image",
                list(image.lineage),
            )

        if isinstance(cast(Any, image), Mapping):
            mapping = cast(Mapping[str, SpatialImage], image)
            if not mapping:
                raise InputError("Channel mapping must contain at least one SpatialImage.")
            first: SpatialImage | None = None
            channel_arrays: list[NDArray[np.float32]] = []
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
                    _require_aligned_channel(first, raw_value, f"channel {key!r}")
                channel_arrays.append(np.asarray(raw_value.array, dtype=np.float32))
            assert first is not None
            stacked = np.stack(channel_arrays, axis=0)
            return (stacked, first.geometry, first.geometry.spacing, "mapping", [])

        if isinstance(image, Sequence) and not isinstance(image, str | bytes | bytearray):
            channels = list(image)
            if not channels:
                raise InputError("Channel sequence must contain at least one SpatialImage.")
            first_channel: SpatialImage | None = None
            seq_arrays: list[NDArray[np.float32]] = []
            for idx, value in enumerate(channels):
                raw_entry: Any = value
                if not isinstance(raw_entry, SpatialImage):
                    raise ContractViolationError(
                        f"Channel sequence entry {idx} must be a SpatialImage."
                    )
                if first_channel is None:
                    first_channel = raw_entry
                elif idx > 0:
                    _require_aligned_channel(first_channel, raw_entry, f"channel index {idx}")
                seq_arrays.append(np.asarray(raw_entry.array, dtype=np.float32))
            assert first_channel is not None
            stacked_seq = np.stack(seq_arrays, axis=0)
            return (
                stacked_seq,
                first_channel.geometry,
                first_channel.geometry.spacing,
                "sequence",
                [],
            )

        raw = np.asarray(cast(Any, image))
        if not (np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)):
            raise InputError(
                f"NNUNetV2Adapter expects numeric image arrays, got dtype {raw.dtype}."
            )
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != 4:
            raise InputError(
                "NNUNetV2Adapter expects a (C, D, H, W) ndarray for raw array input, "
                f"got shape {arr.shape}."
            )
        if self._spacing is None:
            raise InputError(
                "Explicit spacing=(slice_mm, row_mm, col_mm) is required on the adapter "
                "when predicting with a raw ndarray."
            )
        return (arr, None, self._spacing, "array", [])

    def predict(
        self,
        image: SpatialImage | NDArray[Any] | Sequence[SpatialImage] | Mapping[str, SpatialImage],
        *,
        case_ref: CaseRef | None = None,
    ) -> PredictionBundle:
        """Run nnU-Net v2 inference and return a provenance-rich :class:`PredictionBundle`.

        Parameters
        ----------
        image : SpatialImage | ndarray | Sequence[SpatialImage] | Mapping[str, SpatialImage]
            Single 3D image, aligned multi-channel ``SpatialImage`` sequence/mapping
            stacked to ``(C, D, H, W)``, or raw ``(C, D, H, W)`` numeric array when
            the adapter was built with explicit ``spacing``.
        case_ref : CaseRef | None, optional
            Optional pseudonymous case reference.

        Returns
        -------
        PredictionBundle
            Probabilities (``return_probabilities=True``) or boolean foreground
            mask (``return_probabilities=False``) with geometry and lineage.
        """
        arr, geometry, spacing, input_mode, lineage = self._prepare_input(image)
        predict_fn: Any = self._predictor.predict_single_npy_array
        image_properties: dict[str, Any] = {
            "spacing": (float(spacing[0]), float(spacing[1]), float(spacing[2]))
        }
        raw_output: Any = predict_fn(
            arr,
            image_properties,
            segmentation_previous_stage=None,
            output_file_truncated=None,
            save_or_return_probabilities=self._return_probabilities,
        )
        spatial_shape = (int(arr.shape[1]), int(arr.shape[2]), int(arr.shape[3]))

        probabilities_map: dict[str, NDArray[Any]] = {}
        masks_map: dict[str, NDArray[np.bool_]] = {}
        output_axes: dict[str, tuple[str, ...]] = {}
        if self._return_probabilities:
            if not isinstance(raw_output, tuple | list):
                raise InputError(
                    "nnU-Net predictor must return a (segmentation, probabilities) pair "
                    "when return_probabilities=True."
                )
            seq = cast(Sequence[Any], raw_output)
            if len(seq) != 2:
                raise InputError(
                    "nnU-Net predictor must return a (segmentation, probabilities) pair "
                    "when return_probabilities=True."
                )
            probs = np.asarray(seq[1])
            if probs.ndim not in (3, 4) or (
                tuple(int(dim) for dim in probs.shape[-3:]) != spatial_shape
            ):
                raise InputError(
                    f"nnU-Net probabilities shape {probs.shape} is incompatible with input "
                    f"spatial shape {spatial_shape}."
                )
            if not np.issubdtype(probs.dtype, np.number):
                raise InputError(f"nnU-Net probabilities must be numeric, got dtype {probs.dtype}.")
            probabilities_map[self._output_name] = probs
            output_axes[self._output_name] = (
                ("channel", "slice", "row", "column")
                if probs.ndim == 4
                else ("slice", "row", "column")
            )
        else:
            labels = _coerce_label_map(raw_output, spatial_shape)
            if (
                np.issubdtype(labels.dtype, np.integer)
                and labels.size > 0
                and int(np.min(labels)) < 0
            ):
                raise InputError(
                    f"nnU-Net predicted labels must be non-negative, got min={int(np.min(labels))}."
                )
            masks_map[self._output_name] = np.asarray(labels != 0, dtype=np.bool_)
            max_label = int(np.max(labels)) if labels.size > 0 else 0
            n_cls = len(self._spec.class_names)
            if max_label > 1 or n_cls > 2:
                present_fg = {int(v) for v in np.unique(labels) if int(v) > 0}
                declared_fg = set(range(1, n_cls))
                for cls_idx in sorted(present_fg | declared_fg):
                    key = self._spec.class_names[cls_idx] if cls_idx < n_cls else f"class_{cls_idx}"
                    if key == self._output_name or key in masks_map:
                        key = f"class_{cls_idx}"
                        suffix = 2
                        while key == self._output_name or key in masks_map:
                            key = f"class_{cls_idx}_{suffix}"
                            suffix += 1
                    masks_map[key] = np.asarray(labels == cls_idx, dtype=np.bool_)
            output_axes = {k: ("slice", "row", "column") for k in masks_map}

        step = ProcessingStep(
            name="model.nnunet_v2",
            parameters={
                "model_name": self._spec.name,
                "adapter": self._spec.adapter,
                "input_mode": input_mode,
                "n_channels": int(arr.shape[0]),
                "spacing_mm": [float(spacing[0]), float(spacing[1]), float(spacing[2])],
                "tile_step_size": float(self._tile_step_size),
                "use_gaussian": bool(self._use_gaussian),
                "use_mirroring": bool(self._use_mirroring),
                "folds": _folds_json(self._folds),
                "return_probabilities": bool(self._return_probabilities),
                "checkpoint_sha256": self._spec.checkpoint_sha256,
                "predictor_class": type(self._predictor).__name__,
            },
        )
        return PredictionBundle(
            model_name=self._spec.name,
            task=self._spec.task,
            probabilities=probabilities_map,
            masks=masks_map,
            geometry=geometry,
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
        """Reject activation inspection because external nnU-Net predictors expose no hooks."""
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
        """Reject gradient requests because external nnU-Net predictors are black boxes."""
        del image, target, case_ref
        self._spec.require(ModelCapability.GRADIENTS)
        raise AssertionError("Unreachable")  # pragma: no cover
