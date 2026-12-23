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
from pynumbra.core.nomenclature import (
    TG263AuditEntry,
    TG263AuditResult,
    audit_tg263_names,
    map_roi_names,
)
from pynumbra.core.radiobiology import (
    ConstraintEvaluation,
    ConstraintMetric,
    ConstraintOperator,
    DoseConstraint,
    accumulate_eqd2_doses,
    compute_bed,
    compute_eqd2,
    evaluate_dose_constraints,
)
from pynumbra.core.radiomics import RadiomicsResult, extract_radiomics_features
from pynumbra.core.resampling import InterpolationMethod, resample_image, warp_image_dvf
from pynumbra.core.splits import (
    CaseRecord,
    CrossValidationFold,
    CrossValidationPlan,
    SplitAssignment,
    group_kfold_cases,
    group_split_cases,
    leave_site_out_splits,
)
from pynumbra.core.tabular import CombatParameters, FeatureTable, MultimodalCase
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
    "CombatParameters",
    "ConstraintEvaluation",
    "ConstraintMetric",
    "ConstraintOperator",
    "CoordinateSystem",
    "CrossValidationFold",
    "CrossValidationPlan",
    "DVHResult",
    "DoseConstraint",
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
    "RadiomicsResult",
    "RegistrationQCResult",
    "SpatialGeometry",
    "SpatialImage",
    "SplitAssignment",
    "TG263AuditEntry",
    "TG263AuditResult",
    "TimepointRecord",
    "accumulate_eqd2_doses",
    "audit_tg263_names",
    "compute_bed",
    "compute_displacement_jacobian",
    "compute_dvh",
    "compute_eqd2",
    "evaluate_dose_constraints",
    "evaluate_registration_qc",
    "extract_radiomics_features",
    "group_kfold_cases",
    "group_split_cases",
    "leave_site_out_splits",
    "lps_to_ras_points",
    "map_roi_names",
    "resample_image",
    "warp_image_dvf",
]
