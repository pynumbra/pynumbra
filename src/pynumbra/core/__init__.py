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
from pynumbra.core.longitudinal import (
    LongitudinalSeries,
    RegistrationQCResult,
    TimepointRecord,
    compute_displacement_jacobian,
    evaluate_registration_qc,
)
from pynumbra.core.resampling import InterpolationMethod, resample_image
from pynumbra.core.splits import CaseRecord, SplitAssignment, group_split_cases
from pynumbra.core.tabular import FeatureTable, MultimodalCase
from pynumbra.core.text import (
    ClaimValue,
    ClinicalDocument,
    EvidenceSpan,
    ExtractedClaim,
    ExtractionRecord,
)
from pynumbra.core.transforms import AffineTransform

__all__ = [
    "AffineTransform",
    "CaseRecord",
    "CaseRef",
    "ClaimValue",
    "ClinicalDocument",
    "CoordinateSystem",
    "DVHResult",
    "EvidenceSpan",
    "ExtractedClaim",
    "ExtractionRecord",
    "FeatureTable",
    "Finding",
    "FindingSeverity",
    "GeometryTolerance",
    "InterpolationMethod",
    "JSONValue",
    "LongitudinalSeries",
    "MultimodalCase",
    "ProcessingStep",
    "RegistrationQCResult",
    "SpatialGeometry",
    "SpatialImage",
    "SplitAssignment",
    "TimepointRecord",
    "compute_displacement_jacobian",
    "compute_dvh",
    "evaluate_registration_qc",
    "group_split_cases",
    "lps_to_ras_points",
    "resample_image",
]
