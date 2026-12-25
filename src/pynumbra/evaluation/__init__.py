# SPDX-License-Identifier: Apache-2.0
"""Task-aware evaluation metrics, spatial error maps, and patient-clustered cohort summaries."""

from __future__ import annotations

from pynumbra.evaluation.classification import (
    ClassificationCI,
    ClassificationCurves,
    ClassificationMetrics,
    bootstrap_classification_ci,
    compute_classification_curves,
    evaluate_classification,
)
from pynumbra.evaluation.cohort import (
    CaseMetricRecord,
    CohortResult,
    MetricSummary,
    aggregate_cohort_metrics,
)
from pynumbra.evaluation.decision import DecisionCurveResult, decision_curve_analysis
from pynumbra.evaluation.dose import (
    DoseEvaluationResult,
    GammaResult,
    ROIGridDoseError,
    build_dose_difference_map,
    compute_gamma_index,
    evaluate_dose_prediction,
)
from pynumbra.evaluation.external import (
    ExternalValidationReport,
    SiteClassificationSummary,
    SiteGeneralizationReport,
    SiteMetricComparison,
    evaluate_external_validation,
    evaluate_site_classification,
)
from pynumbra.evaluation.extraction import (
    ExtractionAuditResult,
    FieldAuditMetrics,
    InterRaterResult,
    compute_inter_rater_agreement,
    evaluate_structured_extraction,
)
from pynumbra.evaluation.instance_segmentation import (
    CohortInstanceSegmentationResult,
    InstanceMatchRecord,
    InstanceSegmentationResult,
    MatchCriterion,
    SizeBinInstanceMetrics,
    SizeMetric,
    aggregate_cohort_instance_segmentation,
    evaluate_instance_segmentation,
)
from pynumbra.evaluation.longitudinal import (
    LongitudinalChangeReport,
    ROIChangeSummary,
    evaluate_longitudinal_change,
)
from pynumbra.evaluation.segmentation import (
    EmptyCaseStatus,
    SegmentationMetrics,
    build_error_map,
    evaluate_segmentation,
    extract_surface_voxels,
)
from pynumbra.evaluation.survival import (
    CompetingRisksResult,
    KaplanMeierResult,
    SurvivalMetrics,
    compute_kaplan_meier,
    evaluate_competing_risks,
    evaluate_survival,
)

__all__ = [
    "CaseMetricRecord",
    "ClassificationCI",
    "ClassificationCurves",
    "ClassificationMetrics",
    "CohortInstanceSegmentationResult",
    "CohortResult",
    "CompetingRisksResult",
    "DecisionCurveResult",
    "DoseEvaluationResult",
    "EmptyCaseStatus",
    "ExternalValidationReport",
    "ExtractionAuditResult",
    "FieldAuditMetrics",
    "GammaResult",
    "InstanceMatchRecord",
    "InstanceSegmentationResult",
    "InterRaterResult",
    "KaplanMeierResult",
    "LongitudinalChangeReport",
    "MatchCriterion",
    "MetricSummary",
    "ROIChangeSummary",
    "ROIGridDoseError",
    "SegmentationMetrics",
    "SiteClassificationSummary",
    "SiteGeneralizationReport",
    "SiteMetricComparison",
    "SizeBinInstanceMetrics",
    "SizeMetric",
    "SurvivalMetrics",
    "aggregate_cohort_instance_segmentation",
    "aggregate_cohort_metrics",
    "bootstrap_classification_ci",
    "build_dose_difference_map",
    "build_error_map",
    "compute_classification_curves",
    "compute_gamma_index",
    "compute_inter_rater_agreement",
    "compute_kaplan_meier",
    "decision_curve_analysis",
    "evaluate_classification",
    "evaluate_competing_risks",
    "evaluate_dose_prediction",
    "evaluate_external_validation",
    "evaluate_instance_segmentation",
    "evaluate_longitudinal_change",
    "evaluate_segmentation",
    "evaluate_site_classification",
    "evaluate_structured_extraction",
    "evaluate_survival",
    "extract_surface_voxels",
]
