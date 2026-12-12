# SPDX-License-Identifier: Apache-2.0
"""PyNumbra: model-agnostic scientific infrastructure for biomedical AI research."""

from __future__ import annotations

from pynumbra import errors
from pynumbra.artifacts.environment import package_version
from pynumbra.artifacts.manifest import write_manifest
from pynumbra.core.geometry import GeometryTolerance, SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import SpatialImage
from pynumbra.imaging.ct import CTSeries, build_case_manifest, load_ct_series
from pynumbra.imaging.dicom_discovery import discover_dicom_series
from pynumbra.imaging.tcia import TciaDownloadResult, download_tcia_manifest

__version__ = package_version("pynumbra")

__all__ = [
    "CTSeries",
    "CaseRef",
    "GeometryTolerance",
    "SpatialGeometry",
    "SpatialImage",
    "TciaDownloadResult",
    "__version__",
    "build_case_manifest",
    "discover_dicom_series",
    "download_tcia_manifest",
    "errors",
    "load_ct_series",
    "write_manifest",
]
