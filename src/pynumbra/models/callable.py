# SPDX-License-Identifier: Apache-2.0
"""Prediction-only pure-Python/NumPy model adapter."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import JSONValue, ProcessingStep, SpatialImage
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.models._helpers import matching_output_geometry, parse_task
from pynumbra.models.contracts import (
    GradientResult,
    InspectionResult,
    ModelCapability,
    ModelSpec,
    ModelTask,
    PredictionBundle,
    TargetSpec,
)

__all__ = ["CallableModelAdapter"]

OutputKind = Literal["logits", "probabilities", "masks", "continuous_maps"]


class CallableModelAdapter:
    """Prediction-only adapter wrapping a pure-Python or NumPy callable.

    Demonstrates explicit capability negotiation: black-box callables support
    :meth:`predict` while explicitly rejecting :meth:`inspect` and
    :meth:`input_gradient` with :class:`~pynumbra.errors.CapabilityError`.

    Parameters
    ----------
    fn : Callable[[ndarray], ndarray | Mapping[str, ndarray]]
        Callable accepting a ``float32`` NumPy array matching ``input_axes``.
    name : str
        Pseudonymous model name.
    task : ModelTask | str
        Scientific task family.
    output_name : str, optional
        Output key used when ``fn`` returns a single array. Defaults to ``"output"``.
    output_kind : Literal["logits", "probabilities", "masks", "continuous_maps"], optional
        Semantic bucket in :class:`PredictionBundle` receiving outputs.
        Defaults to ``"logits"``.
    input_axes : tuple[str, ...], optional
        Expected array axes. Defaults to ``("slice", "row", "column")``.
    class_names : tuple[str, ...], optional
        Optional semantic class names.
    checkpoint_sha256 : str | None, optional
        Optional SHA-256 hex digest of underlying serialized weights.
    metadata : Mapping[str, JSONValue] | None, optional
        Optional non-sensitive metadata dictionary.
    """

    def __init__(
        self,
        fn: Callable[[NDArray[np.float32]], NDArray[Any] | Mapping[str, NDArray[Any]]],
        *,
        name: str,
        task: ModelTask | str,
        output_name: str = "output",
        output_kind: OutputKind = "logits",
        input_axes: tuple[str, ...] = ("slice", "row", "column"),
        class_names: tuple[str, ...] = (),
        checkpoint_sha256: str | None = None,
        metadata: Mapping[str, JSONValue] | None = None,
    ) -> None:
        if not callable(fn):
            raise InputError("CallableModelAdapter requires a callable 'fn'.")
        if output_kind not in ("logits", "probabilities", "masks", "continuous_maps"):
            raise ContractViolationError(f"Unsupported output_kind: {output_kind!r}.")

        caps: set[ModelCapability] = {ModelCapability.PREDICT}
        if output_kind == "logits":
            caps.add(ModelCapability.LOGITS)
        elif output_kind == "probabilities":
            caps.add(ModelCapability.PROBABILITIES)

        self._fn = fn
        self._output_name = output_name
        self._output_kind: OutputKind = output_kind
        self._spec = ModelSpec(
            name=name,
            adapter="callable",
            framework="python",
            task=parse_task(task),
            input_axes=tuple(input_axes),
            output_names=(output_name,),
            capabilities=frozenset(caps),
            class_names=tuple(class_names),
            checkpoint_sha256=checkpoint_sha256,
            metadata=dict(metadata) if metadata is not None else {},
        )

    @property
    def spec(self) -> ModelSpec:
        """Return the immutable model specification."""
        return self._spec

    def capabilities(self) -> frozenset[ModelCapability]:
        """Return declared capabilities supported by this callable adapter."""
        return self._spec.capabilities

    def predict(
        self,
        image: SpatialImage | NDArray[Any],
        *,
        case_ref: CaseRef | None = None,
    ) -> PredictionBundle:
        """Execute forward prediction on a :class:`SpatialImage` or compatible array."""
        geometry: SpatialGeometry | None = None
        lineage: list[ProcessingStep] = []
        if isinstance(image, SpatialImage):
            arr = np.asarray(image.array, dtype=np.float32)
            geometry = image.geometry
            lineage.extend(image.lineage)
        else:
            arr = np.asarray(image, dtype=np.float32)

        if arr.ndim != len(self._spec.input_axes):
            raise InputError(
                f"Model {self._spec.name!r} expects {len(self._spec.input_axes)}D input "
                f"{self._spec.input_axes}, got {arr.ndim}D shape {arr.shape}."
            )

        raw = self._fn(arr)
        if isinstance(raw, Mapping):
            outputs = {str(k): np.asarray(v) for k, v in raw.items()}
        else:
            outputs = {self._output_name: np.asarray(raw)}

        lineage.append(
            ProcessingStep(
                name="model.predict",
                parameters={
                    "model_name": self._spec.name,
                    "adapter": self._spec.adapter,
                    "output_kind": self._output_kind,
                },
            )
        )
        return PredictionBundle(
            model_name=self._spec.name,
            task=self._spec.task,
            logits=outputs if self._output_kind == "logits" else {},
            probabilities=outputs if self._output_kind == "probabilities" else {},
            masks=outputs if self._output_kind == "masks" else {},
            continuous_maps=outputs if self._output_kind == "continuous_maps" else {},
            geometry=matching_output_geometry(geometry, outputs),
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
        """Reject activation inspection because black-box callables lack layer hooks."""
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
        """Reject gradient requests because black-box callables lack autograd."""
        del image, target, case_ref
        self._spec.require(ModelCapability.GRADIENTS)
        raise AssertionError("Unreachable")  # pragma: no cover
