# SPDX-License-Identifier: Apache-2.0
"""PyNumbra: model-agnostic scientific infrastructure for biomedical AI research."""

from __future__ import annotations

from pynumbra import errors
from pynumbra.artifacts.environment import package_version
from pynumbra.artifacts.manifest import write_manifest
from pynumbra.core.dvh import DVHResult, compute_dvh
from pynumbra.core.geometry import GeometryTolerance, SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import SpatialImage
from pynumbra.core.resampling import resample_image
from pynumbra.core.splits import CaseRecord, SplitAssignment, group_split_cases
from pynumbra.core.transforms import AffineTransform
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
    PredictionBundle,
    PyTorchModelAdapter,
    TargetSpec,
)

__version__ = package_version("pynumbra")

__all__ = [
    "ActivationSummary",
    "AffineTransform",
    "AlignedRTCase",
    "CTSeries",
    "CallableModelAdapter",
    "CaseRecord",
    "CaseRef",
    "DVHResult",
    "GeometryTolerance",
    "GradientResult",
    "InspectionResult",
    "ModelAdapter",
    "ModelCapability",
    "ModelSpec",
    "ModelTask",
    "PredictionBundle",
    "PyTorchModelAdapter",
    "RTDose",
    "RTPlan",
    "RTStruct",
    "SpatialGeometry",
    "SpatialImage",
    "SplitAssignment",
    "TargetSpec",
    "TciaDownloadResult",
    "__version__",
    "align_rt_case",
    "build_case_manifest",
    "compute_dvh",
    "discover_dicom_series",
    "download_tcia_manifest",
    "errors",
    "export_for_slicer",
    "group_split_cases",
    "load_ct_series",
    "load_nifti",
    "load_rtdose",
    "load_rtplan",
    "load_rtstruct",
    "resample_image",
    "save_nifti",
    "write_manifest",
]
