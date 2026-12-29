# SPDX-License-Identifier: Apache-2.0
"""Core framework-independent data contracts for PyNumbra."""

from __future__ import annotations

from pynumbra.core.cohort_audit import (
    CohortAuditResult,
    CohortRow,
    CovariateShiftSummary,
    CovariateSiteStats,
    LabelDiscordanceSummary,
    PatientCluster,
    audit_cohort_integrity,
)
from pynumbra.core.dvh import DVHResult, compute_dvh
from pynumbra.core.findings import Finding, FindingSeverity
from pynumbra.core.geometry import (
    CoordinateSystem,
    GeometryTolerance,
    SpatialGeometry,
    lps_to_ras_points,
)
from pynumbra.core.identity import CaseRef, sanitize_identifiers
from pynumbra.core.image import (
    BoundingBox3D,
    JSONValue,
    NormMethod,
    ProcessingStep,
    SpatialImage,
    compute_mask_bounding_box_mm,
    crop_spatial_image,
    crop_to_mask_mm,
    normalize_intensity,
)
from pynumbra.core.instances import (
    Connectivity,
    InstanceMorphometryResult,
    InstanceRecord,
    analyze_mask_instances,
    label_connected_components_3d,
)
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
from pynumbra.core.radiomics import (
    MultimodalRadiomicsResult,
    RadiomicsResult,
    build_radiomics_feature_table,
    extract_multimodal_radiomics,
    extract_radiomics_features,
)
from pynumbra.core.resampling import InterpolationMethod, resample_image, warp_image_dvf
from pynumbra.core.splits import (
    CaseRecord,
    CrossValidationFold,
    CrossValidationPlan,
    NestedSplitFold,
    NestedSplitPlan,
    SplitAssignment,
    group_kfold_cases,
    group_split_cases,
    leave_site_out_splits,
    nested_splits,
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
    "BoundingBox3D",
    "CaseRecord",
    "CaseRef",
    "ClaimValue",
    "ClinicalDocument",
    "CohortAuditResult",
    "CohortRow",
    "CombatParameters",
    "Connectivity",
    "ConstraintEvaluation",
    "ConstraintMetric",
    "ConstraintOperator",
    "CoordinateSystem",
    "CovariateShiftSummary",
    "CovariateSiteStats",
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
    "InstanceMorphometryResult",
    "InstanceRecord",
    "InterpolationMethod",
    "JSONValue",
    "LabelDiscordanceSummary",
    "LongitudinalSeries",
    "MultimodalCase",
    "MultimodalRadiomicsResult",
    "NestedSplitFold",
    "NestedSplitPlan",
    "NormMethod",
    "PatientCluster",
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
    "analyze_mask_instances",
    "audit_cohort_integrity",
    "audit_tg263_names",
    "build_radiomics_feature_table",
    "compute_bed",
    "compute_displacement_jacobian",
    "compute_dvh",
    "compute_eqd2",
    "compute_mask_bounding_box_mm",
    "crop_spatial_image",
    "crop_to_mask_mm",
    "evaluate_dose_constraints",
    "evaluate_registration_qc",
    "extract_multimodal_radiomics",
    "extract_radiomics_features",
    "group_kfold_cases",
    "group_split_cases",
    "label_connected_components_3d",
    "leave_site_out_splits",
    "lps_to_ras_points",
    "map_roi_names",
    "nested_splits",
    "normalize_intensity",
    "resample_image",
    "sanitize_identifiers",
    "warp_image_dvf",
]
