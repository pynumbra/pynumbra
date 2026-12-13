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
    "EmptyCaseStatus",
    "MetricSummary",
    "SegmentationMetrics",
    "SurvivalMetrics",
    "aggregate_cohort_metrics",
    "build_error_map",
    "evaluate_classification",
    "evaluate_segmentation",
    "evaluate_survival",
]
