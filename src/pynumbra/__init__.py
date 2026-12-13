# SPDX-License-Identifier: Apache-2.0
"""PyNumbra: model-agnostic scientific infrastructure for biomedical AI research."""

from __future__ import annotations

from pynumbra import errors
from pynumbra.analysis import (
    AnalysisPlugin,
    AnalysisRequest,
    AnalysisResult,
    CalibrationResult,
    EnsembleUncertainty,
    IntegratedGradientsPlugin,
    ModalityAblationEntry,
    ModalityAblationResult,
    OcclusionInterventionPlugin,
    RiskCoverageResult,
    calibration_metrics,
    ensemble_uncertainty,
    integrated_gradients,
    predictive_entropy,
    risk_coverage_curve,
    run_modality_ablation,
    run_occlusion_intervention,
)
from pynumbra.artifacts.environment import package_version
from pynumbra.artifacts.manifest import write_manifest
from pynumbra.artifacts.run_manifest import RunManifest, build_run_manifest, write_run_manifest
from pynumbra.core.dvh import DVHResult, compute_dvh
from pynumbra.core.geometry import GeometryTolerance, SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import SpatialImage
from pynumbra.core.longitudinal import (
    LongitudinalSeries,
    RegistrationQCResult,
    TimepointRecord,
    compute_displacement_jacobian,
    evaluate_registration_qc,
)
from pynumbra.core.resampling import resample_image
from pynumbra.core.splits import CaseRecord, SplitAssignment, group_split_cases
from pynumbra.core.tabular import FeatureTable, MultimodalCase
from pynumbra.core.transforms import AffineTransform
from pynumbra.evaluation import (
    CaseMetricRecord,
    ClassificationMetrics,
    CohortResult,
    DoseEvaluationResult,
    LongitudinalChangeReport,
    MetricSummary,
    ROIChangeSummary,
    ROIGridDoseError,
    SegmentationMetrics,
    SurvivalMetrics,
    aggregate_cohort_metrics,
    build_dose_difference_map,
    build_error_map,
    evaluate_classification,
    evaluate_dose_prediction,
    evaluate_longitudinal_change,
    evaluate_segmentation,
    evaluate_survival,
)
from pynumbra.imaging.ct import CTSeries, build_case_manifest, load_ct_series
from pynumbra.imaging.dicom_discovery import discover_dicom_series
from pynumbra.imaging.nifti import load_nifti, save_nifti
from pynumbra.imaging.pipeline import AlignedRTCase, align_rt_case, export_for_slicer
from pynumbra.imaging.rt import (
    RTDose,
    RTPlan,
    RTStruct,
    load_rtdose,
    load_rtplan,
    load_rtstruct,
)
from pynumbra.imaging.tcia import TciaDownloadResult, download_tcia_manifest
from pynumbra.models import (
    ActivationSummary,
    CallableModelAdapter,
    GradientResult,
    InspectionResult,
    ModelAdapter,
    ModelCapability,
    ModelSpec,
    ModelTask,
    MonaiSlidingWindowAdapter,
    PredictionBundle,
    PyTorchModelAdapter,
    ScikitLearnModelAdapter,
    TargetSpec,
)

__version__ = package_version("pynumbra")

__all__ = [
    "ActivationSummary",
    "AffineTransform",
    "AlignedRTCase",
    "AnalysisPlugin",
    "AnalysisRequest",
    "AnalysisResult",
    "CTSeries",
    "CalibrationResult",
    "CallableModelAdapter",
    "CaseMetricRecord",
    "CaseRecord",
    "CaseRef",
    "ClassificationMetrics",
    "CohortResult",
    "DVHResult",
    "DoseEvaluationResult",
    "EnsembleUncertainty",
    "FeatureTable",
    "GeometryTolerance",
    "GradientResult",
    "InspectionResult",
    "IntegratedGradientsPlugin",
    "LongitudinalChangeReport",
    "LongitudinalSeries",
    "MetricSummary",
    "ModalityAblationEntry",
    "ModalityAblationResult",
    "ModelAdapter",
    "ModelCapability",
    "ModelSpec",
    "ModelTask",
    "MonaiSlidingWindowAdapter",
    "MultimodalCase",
    "OcclusionInterventionPlugin",
    "PredictionBundle",
    "PyTorchModelAdapter",
    "ROIChangeSummary",
    "ROIGridDoseError",
    "RTDose",
    "RTPlan",
    "RTStruct",
    "RegistrationQCResult",
    "RiskCoverageResult",
    "RunManifest",
    "ScikitLearnModelAdapter",
    "SegmentationMetrics",
    "SpatialGeometry",
    "SpatialImage",
    "SplitAssignment",
    "SurvivalMetrics",
    "TargetSpec",
    "TciaDownloadResult",
    "TimepointRecord",
    "__version__",
    "aggregate_cohort_metrics",
    "align_rt_case",
    "build_case_manifest",
    "build_dose_difference_map",
    "build_error_map",
    "build_run_manifest",
    "calibration_metrics",
    "compute_displacement_jacobian",
    "compute_dvh",
    "discover_dicom_series",
    "download_tcia_manifest",
    "ensemble_uncertainty",
    "errors",
    "evaluate_classification",
    "evaluate_dose_prediction",
    "evaluate_longitudinal_change",
    "evaluate_registration_qc",
    "evaluate_segmentation",
    "evaluate_survival",
    "export_for_slicer",
    "group_split_cases",
    "integrated_gradients",
    "load_ct_series",
    "load_nifti",
    "load_rtdose",
    "load_rtplan",
    "load_rtstruct",
    "predictive_entropy",
    "resample_image",
    "risk_coverage_curve",
    "run_modality_ablation",
    "run_occlusion_intervention",
    "save_nifti",
    "write_manifest",
    "write_run_manifest",
]
