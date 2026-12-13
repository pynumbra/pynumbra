# SPDX-License-Identifier: Apache-2.0
"""Task-aware evaluation metrics, spatial error maps, and patient-clustered cohort summaries."""

from __future__ import annotations

from pynumbra.evaluation.classification import ClassificationMetrics, evaluate_classification
from pynumbra.evaluation.cohort import (
    CaseMetricRecord,
    CohortResult,
    MetricSummary,
    aggregate_cohort_metrics,
)
from pynumbra.evaluation.dose import (
    DoseEvaluationResult,
    ROIGridDoseError,
    build_dose_difference_map,
    evaluate_dose_prediction,
)
from pynumbra.evaluation.external import (
    ExternalValidationReport,
    SiteMetricComparison,
    evaluate_external_validation,
)
from pynumbra.evaluation.extraction import (
    ExtractionAuditResult,
    FieldAuditMetrics,
    evaluate_structured_extraction,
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
)
from pynumbra.evaluation.survival import SurvivalMetrics, evaluate_survival

__all__ = [
    "CaseMetricRecord",
    "ClassificationMetrics",
    "CohortResult",
    "DoseEvaluationResult",
    "EmptyCaseStatus",
    "ExternalValidationReport",
    "ExtractionAuditResult",
    "FieldAuditMetrics",
    "LongitudinalChangeReport",
    "MetricSummary",
    "ROIChangeSummary",
    "ROIGridDoseError",
    "SegmentationMetrics",
    "SiteMetricComparison",
    "SurvivalMetrics",
    "aggregate_cohort_metrics",
    "build_dose_difference_map",
    "build_error_map",
    "evaluate_classification",
    "evaluate_dose_prediction",
    "evaluate_external_validation",
    "evaluate_longitudinal_change",
    "evaluate_segmentation",
    "evaluate_structured_extraction",
    "evaluate_survival",
]
