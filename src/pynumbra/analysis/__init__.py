# SPDX-License-Identifier: Apache-2.0
"""Capability-negotiated attribution, controlled interventions, and uncertainty analysis."""

from __future__ import annotations

from pynumbra.analysis.ablation import (
    ModalityAblationEntry,
    ModalityAblationResult,
    run_modality_ablation,
)
from pynumbra.analysis.attribution import IntegratedGradientsPlugin, integrated_gradients
from pynumbra.analysis.contracts import AnalysisPlugin, AnalysisRequest, AnalysisResult
from pynumbra.analysis.interventions import (
    OcclusionInterventionPlugin,
    run_occlusion_intervention,
)
from pynumbra.analysis.uncertainty import (
    CalibrationResult,
    EnsembleUncertainty,
    RiskCoverageResult,
    calibration_metrics,
    ensemble_uncertainty,
    predictive_entropy,
    risk_coverage_curve,
)

__all__ = [
    "AnalysisPlugin",
    "AnalysisRequest",
    "AnalysisResult",
    "CalibrationResult",
    "EnsembleUncertainty",
    "IntegratedGradientsPlugin",
    "ModalityAblationEntry",
    "ModalityAblationResult",
    "OcclusionInterventionPlugin",
    "RiskCoverageResult",
    "calibration_metrics",
    "ensemble_uncertainty",
    "integrated_gradients",
    "predictive_entropy",
    "risk_coverage_curve",
    "run_modality_ablation",
    "run_occlusion_intervention",
]
