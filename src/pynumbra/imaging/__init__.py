# SPDX-License-Identifier: Apache-2.0
"""Medical imaging ingestion, geometry, and synthetic test phantoms."""

from __future__ import annotations

from pynumbra.imaging.ct import CTSeries, build_case_manifest, load_ct_series
from pynumbra.imaging.datasets import (
    CBioportalCohort,
    OpenKBPCase,
    TabularCohort,
    load_cbioportal_study_json,
    load_cohort_csv,
    load_openkbp_case_csv,
)
from pynumbra.imaging.deid import DicomDeidResult, deidentify_dicom_directory
from pynumbra.imaging.dicom_discovery import (
    CT_IMAGE_STORAGE_UID,
    MR_IMAGE_STORAGE_UID,
    PT_IMAGE_STORAGE_UID,
    SEG_STORAGE_UID,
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
from pynumbra.imaging.dicom_series import (
    DicomVolumeSeries,
    load_cbct_series,
    load_mr_series,
    load_pet_series,
)
from pynumbra.imaging.nifti import load_nifti, save_nifti
from pynumbra.imaging.pipeline import (
    AlignedRTCase,
    AlignedRTVolume,
    align_rt_case,
    align_rt_volume,
    export_for_slicer,
)
from pynumbra.imaging.rt import (
    RTDOSE_SOP_CLASS_UID,
    RTPLAN_SOP_CLASS_UID,
    RTSTRUCT_SOP_CLASS_UID,
    RTBeamSummary,
    RTContour,
    RTDose,
    RTPlan,
    RTStruct,
    RTStructure,
    load_rtdose,
    load_rtplan,
    load_rtstruct,
)
from pynumbra.imaging.seg import DicomSegment, DicomSegmentation, load_dicom_seg
from pynumbra.imaging.synthetic import (
    SyntheticCTSpec,
    build_synthetic_ct_datasets,
    phantom_stored_values,
    write_synthetic_ct_series,
)
from pynumbra.imaging.tcia import (
    TCIA_DATA_POLICY_URL,
    TciaDirectoryMode,
    TciaDownloadResult,
    TciaProgressMode,
    download_tcia_manifest,
    is_tcia_manifest,
)

__all__ = [
    "CT_IMAGE_STORAGE_UID",
    "MR_IMAGE_STORAGE_UID",
    "PT_IMAGE_STORAGE_UID",
    "RTDOSE_SOP_CLASS_UID",
    "RTPLAN_SOP_CLASS_UID",
    "RTSTRUCT_SOP_CLASS_UID",
    "SEG_STORAGE_UID",
    "TCIA_DATA_POLICY_URL",
    "AlignedRTCase",
    "AlignedRTVolume",
    "CBioportalCohort",
    "CTSeries",
    "DicomDeidResult",
    "DicomSegment",
    "DicomSegmentation",
    "DicomSeriesSummary",
    "DicomVolumeSeries",
    "OpenKBPCase",
    "RTBeamSummary",
    "RTContour",
    "RTDose",
    "RTPlan",
    "RTStruct",
    "RTStructure",
    "SeriesDiscovery",
    "SyntheticCTSpec",
    "TabularCohort",
    "TciaDirectoryMode",
    "TciaDownloadResult",
    "TciaProgressMode",
    "align_rt_case",
    "align_rt_volume",
    "build_case_manifest",
    "build_synthetic_ct_datasets",
    "deidentify_dicom_directory",
    "discover_dicom_series",
    "download_tcia_manifest",
    "export_for_slicer",
    "is_tcia_manifest",
    "load_cbct_series",
    "load_cbioportal_study_json",
    "load_cohort_csv",
    "load_ct_series",
    "load_dicom_seg",
    "load_mr_series",
    "load_nifti",
    "load_openkbp_case_csv",
    "load_pet_series",
    "load_rtdose",
    "load_rtplan",
    "load_rtstruct",
    "phantom_stored_values",
    "save_nifti",
    "slice_normal",
    "sort_and_validate_positions",
    "stack_affine",
    "validate_orientation",
    "write_synthetic_ct_series",
]
