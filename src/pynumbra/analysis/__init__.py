# SPDX-License-Identifier: Apache-2.0
"""Capability-negotiated attribution, controlled interventions, and uncertainty analysis."""

from __future__ import annotations

from pynumbra.analysis.ablation import (
    ModalityAblationEntry,
    ModalityAblationResult,
    run_modality_ablation,
)
from pynumbra.analysis.attribution import (
    AttributionSanityResult,
    DeletionFaithfulnessPoint,
    DeletionFaithfulnessResult,
    IntegratedGradientsPlugin,
    compare_attribution_randomization,
    evaluate_deletion_faithfulness,
    integrated_gradients,
)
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
from pynumbra.analysis.signal_audit import (
    FeatureSignalRecord,
    FitPredictFn,
    GroupSignalRecord,
    ShortcutTier,
    SignalAuditResult,
    audit_feature_signals,
    default_balanced_ridge_scorer,
    find_exact_duplicate_features,
)
from pynumbra.analysis.uncertainty import (
    CalibrationResult,
    EnsembleUncertainty,
    ProbabilityRecalibrator,
    RecalibrationMethod,
    RiskCoverageResult,
    SelectiveClassificationPoint,
    SelectiveClassificationResult,
    calibration_metrics,
    ensemble_uncertainty,
    fit_probability_recalibrator,
    predictive_entropy,
    risk_coverage_curve,
    selective_classification_curve,
)

__all__ = [
    "AnalysisPlugin",
    "AnalysisRequest",
    "AnalysisResult",
    "AttributionSanityResult",
    "CKAResult",
    "CalibrationResult",
    "ChannelAblationEntry",
    "ChannelAblationResult",
    "ChannelDiagnostic",
    "ChannelDiagnosticsReport",
    "CheckpointComparisonResult",
    "DeletionFaithfulnessPoint",
    "DeletionFaithfulnessResult",
    "EnsembleUncertainty",
    "FactorEnrichment",
    "FailureCluster",
    "FailureDiscoveryResult",
    "FeatureSignalRecord",
    "FitPredictFn",
    "GroupSignalRecord",
    "IntegratedGradientsPlugin",
    "LayerChannelDiagnostics",
    "ModalityAblationEntry",
    "ModalityAblationResult",
    "OcclusionInterventionPlugin",
    "ProbabilityRecalibrator",
    "RecalibrationMethod",
    "ReferencePCA",
    "RiskCoverageResult",
    "SelectiveClassificationPoint",
    "SelectiveClassificationResult",
    "ShortcutTier",
    "SignalAuditResult",
    "adjusted_rand_index",
    "audit_feature_signals",
    "calibration_metrics",
    "compare_attribution_randomization",
    "compare_model_adapters",
    "default_balanced_ridge_scorer",
    "diagnose_layer_channels",
    "discover_failure_modes",
    "ensemble_uncertainty",
    "evaluate_deletion_faithfulness",
    "find_exact_duplicate_features",
    "fit_probability_recalibrator",
    "fit_reference_pca",
    "integrated_gradients",
    "linear_cka",
    "predictive_entropy",
    "rbf_cka",
    "risk_coverage_curve",
    "run_channel_ablation",
    "run_modality_ablation",
    "run_occlusion_intervention",
    "selective_classification_curve",
]
