# SPDX-License-Identifier: Apache-2.0
"""Task-aware evaluation metrics, spatial error maps, and patient-clustered cohort summaries."""

from __future__ import annotations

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

__all__ = [
    "CaseMetricRecord",
    "CohortResult",
    "EmptyCaseStatus",
    "MetricSummary",
    "SegmentationMetrics",
    "aggregate_cohort_metrics",
    "build_error_map",
    "evaluate_segmentation",
]
