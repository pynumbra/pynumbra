# SPDX-License-Identifier: Apache-2.0
"""Capability-negotiated attribution, controlled interventions, and uncertainty analysis."""

from __future__ import annotations

from pynumbra.analysis.ablation import (
    ModalityAblationEntry,
    ModalityAblationResult,
    run_modality_ablation,
)
from pynumbra.analysis.attribution import IntegratedGradientsPlugin, integrated_gradients
from pynumbra.analysis.channels import (
    ChannelAblationEntry,
    ChannelAblationResult,
    ChannelDiagnostic,
    ChannelDiagnosticsReport,
    LayerChannelDiagnostics,
    diagnose_layer_channels,
    run_channel_ablation,
)
from pynumbra.analysis.comparison import CheckpointComparisonResult, compare_model_adapters
from pynumbra.analysis.contracts import AnalysisPlugin, AnalysisRequest, AnalysisResult
from pynumbra.analysis.discovery import (
    FactorEnrichment,
    FailureCluster,
    FailureDiscoveryResult,
    adjusted_rand_index,
    discover_failure_modes,
)
from pynumbra.analysis.interventions import (
    OcclusionInterventionPlugin,
    run_occlusion_intervention,
)
from pynumbra.analysis.representation import (
    CKAResult,
    ReferencePCA,
    fit_reference_pca,
    linear_cka,
    rbf_cka,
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
    "CKAResult",
    "CalibrationResult",
    "ChannelAblationEntry",
    "ChannelAblationResult",
    "ChannelDiagnostic",
    "ChannelDiagnosticsReport",
    "CheckpointComparisonResult",
    "EnsembleUncertainty",
    "FactorEnrichment",
    "FailureCluster",
    "FailureDiscoveryResult",
    "IntegratedGradientsPlugin",
    "LayerChannelDiagnostics",
    "ModalityAblationEntry",
    "ModalityAblationResult",
    "OcclusionInterventionPlugin",
    "ReferencePCA",
    "RiskCoverageResult",
    "adjusted_rand_index",
    "calibration_metrics",
    "compare_model_adapters",
    "diagnose_layer_channels",
    "discover_failure_modes",
    "ensemble_uncertainty",
    "fit_reference_pca",
    "integrated_gradients",
    "linear_cka",
    "predictive_entropy",
    "rbf_cka",
    "risk_coverage_curve",
    "run_channel_ablation",
    "run_modality_ablation",
    "run_occlusion_intervention",
]
