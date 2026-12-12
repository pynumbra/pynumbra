# SPDX-License-Identifier: Apache-2.0
"""Volumetric image and processing-lineage contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.geometry import SpatialGeometry
from pynumbra.errors import ContractViolationError

__all__ = ["JSONValue", "ProcessingStep", "SpatialImage"]

JSONValue: TypeAlias = str | int | float | bool | list["JSONValue"] | dict[str, "JSONValue"] | None


def _to_json_value(value: Any) -> JSONValue:
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        return {str(k): _to_json_value(v) for k, v in mapping.items()}
    if isinstance(value, list | tuple):
        seq = cast(Sequence[Any], value)
        return [_to_json_value(v) for v in seq]
    raise ContractViolationError(
        f"ProcessingStep parameter value of type {type(value).__name__} is not JSON-serializable."
    )


@dataclass(frozen=True)
class ProcessingStep:
    """Recorded transformation or preprocessing step in an image's lineage.

    Parameters
    ----------
    name : str
        Namespaced step identifier (e.g., ``"dicom.modality_rescale"``).
    parameters : Mapping[str, Any]
        JSON-serializable parameters describing the step.
    """

    name: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        """Validate step name and normalize parameters to JSON-safe structures."""
        if not self.name or type(self.name) is not str:
            raise ContractViolationError("ProcessingStep.name must be a non-empty string.")
        normalized = {str(k): _to_json_value(v) for k, v in self.parameters.items()}
        object.__setattr__(self, "parameters", normalized)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the processing step to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "parameters": _to_json_value(self.parameters),
        }


@dataclass(frozen=True, eq=False)
class SpatialImage:
    """3D volumetric array paired with explicit physical geometry and provenance.

    Parameters
    ----------
    array : array_like
        3D numeric array in ``geometry.axes`` order (typically ``("slice", "row", "column")``).
        Stored internally as a read-only view without mutating the caller's input flags.
    geometry : SpatialGeometry
        Explicit spatial geometry contract matching ``array.shape``.
    intensity_unit : str
        Physical unit of the voxel intensities (e.g., ``"HU"``).
    lineage : tuple[ProcessingStep, ...], optional
        Ordered processing steps applied to construct this image.
    """

    array: NDArray[Any]
    geometry: SpatialGeometry
    intensity_unit: str
    lineage: tuple[ProcessingStep, ...] = ()

    def __post_init__(self) -> None:
        """Validate 3D shape alignment and freeze an internal read-only array view."""
        if not isinstance(cast(Any, self.geometry), SpatialGeometry):
            raise ContractViolationError("geometry must be a SpatialGeometry instance.")
        if type(self.intensity_unit) is not str or not self.intensity_unit:
            raise ContractViolationError("intensity_unit must be a non-empty string.")

        arr = np.asarray(self.array)
        if arr.ndim != 3:
            raise ContractViolationError(
                f"SpatialImage requires a 3D array, got {arr.ndim}D with shape {arr.shape}."
            )
        if arr.shape != self.geometry.shape:
            raise ContractViolationError(
                f"Array shape {arr.shape} does not match geometry shape {self.geometry.shape}."
            )
        view = arr.view()
        view.flags.writeable = False
        object.__setattr__(self, "array", view)
        object.__setattr__(self, "lineage", tuple(self.lineage))
