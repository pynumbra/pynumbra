# SPDX-License-Identifier: Apache-2.0
"""Medical imaging ingestion, geometry, and synthetic test phantoms."""

from __future__ import annotations

from pynumbra.imaging.ct import CTSeries, build_case_manifest, load_ct_series
from pynumbra.imaging.dicom_discovery import (
    CT_IMAGE_STORAGE_UID,
    DicomSeriesSummary,
    SeriesDiscovery,
    discover_dicom_series,
)
from pynumbra.imaging.dicom_geometry import (
    slice_normal,
    sort_and_validate_positions,
    stack_affine,
    validate_orientation,
)
from pynumbra.imaging.synthetic import (
    SyntheticCTSpec,
    build_synthetic_ct_datasets,
    phantom_stored_values,
    write_synthetic_ct_series,
)

__all__ = [
    "CT_IMAGE_STORAGE_UID",
    "CTSeries",
    "DicomSeriesSummary",
    "SeriesDiscovery",
    "SyntheticCTSpec",
    "build_case_manifest",
    "build_synthetic_ct_datasets",
    "discover_dicom_series",
    "load_ct_series",
    "phantom_stored_values",
    "slice_normal",
    "sort_and_validate_positions",
    "stack_affine",
    "validate_orientation",
    "write_synthetic_ct_series",
]
