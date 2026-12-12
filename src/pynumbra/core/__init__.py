# SPDX-License-Identifier: Apache-2.0
"""Core framework-independent data contracts for PyNumbra."""

from __future__ import annotations

from pynumbra.core.findings import Finding, FindingSeverity
from pynumbra.core.geometry import (
    CoordinateSystem,
    GeometryTolerance,
    SpatialGeometry,
    lps_to_ras_points,
)
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import JSONValue, ProcessingStep, SpatialImage

__all__ = [
    "CaseRef",
    "CoordinateSystem",
    "Finding",
    "FindingSeverity",
    "GeometryTolerance",
    "JSONValue",
    "ProcessingStep",
    "SpatialGeometry",
    "SpatialImage",
    "lps_to_ras_points",
]
