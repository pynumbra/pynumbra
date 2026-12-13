# SPDX-License-Identifier: Apache-2.0
"""Core framework-independent data contracts for PyNumbra."""

from __future__ import annotations

from pynumbra.core.dvh import DVHResult, compute_dvh
from pynumbra.core.findings import Finding, FindingSeverity
from pynumbra.core.geometry import (
    CoordinateSystem,
    GeometryTolerance,
    SpatialGeometry,
    lps_to_ras_points,
)
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import JSONValue, ProcessingStep, SpatialImage
from pynumbra.core.resampling import InterpolationMethod, resample_image
from pynumbra.core.splits import CaseRecord, SplitAssignment, group_split_cases
from pynumbra.core.tabular import FeatureTable, MultimodalCase
from pynumbra.core.transforms import AffineTransform

__all__ = [
    "AffineTransform",
    "CaseRecord",
    "CaseRef",
    "CoordinateSystem",
    "DVHResult",
    "FeatureTable",
    "Finding",
    "FindingSeverity",
    "GeometryTolerance",
    "InterpolationMethod",
    "JSONValue",
    "MultimodalCase",
    "ProcessingStep",
    "SpatialGeometry",
    "SpatialImage",
    "SplitAssignment",
    "compute_dvh",
    "group_split_cases",
    "lps_to_ras_points",
    "resample_image",
]
