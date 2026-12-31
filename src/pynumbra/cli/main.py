# SPDX-License-Identifier: Apache-2.0
"""Command-line interface for PyNumbra.

Exit codes
----------
0 : Success.
2 : Argument or usage error (raised by argparse).
3 : Domain or input validation error (:class:`~pynumbra.errors.PyNumbraError`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import numbers
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.artifacts.deid import (
    DeidPolicy,
    PseudonymRegistry,
    TabularDeidConfig,
    TabularDeidResult,
    build_deid_receipt,
    deidentify_tabular_csv,
    validate_vault_path,
    write_deid_receipt,
)
from pynumbra.artifacts.environment import package_version
from pynumbra.artifacts.hashing import sha256_file
from pynumbra.artifacts.manifest import CaseManifest, write_json_atomic, write_manifest
from pynumbra.artifacts.privacy_gate import PrivacyGateConfig
from pynumbra.artifacts.publish import publish_audit_bundle
from pynumbra.artifacts.report import (
    AuditReport,
    build_audit_report,
    write_audit_report_csv_dir,
    write_audit_report_json,
    write_audit_report_markdown,
)
from pynumbra.artifacts.run_manifest import build_run_manifest
from pynumbra.core.cohort_audit import CohortRow, audit_cohort_integrity
from pynumbra.core.dvh import compute_dvh
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import GeometryTolerance
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import SpatialImage
from pynumbra.core.splits import CaseRecord, leave_site_out_splits
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import (
    ContractViolationError,
    GeometryError,
    InputError,
    PyNumbraError,
    SeriesSelectionError,
    UnsupportedInputError,
)
from pynumbra.evaluation.classification import (
    ClassificationCurves,
    ClassificationMetrics,
    compute_classification_curves,
    evaluate_classification,
)
from pynumbra.evaluation.decision import (
    DecisionCurveResult,
    decision_curve_analysis,
    survival_decision_curve_analysis,
)
from pynumbra.evaluation.external import evaluate_site_survival
from pynumbra.evaluation.survival import (
    KaplanMeierResult,
    SurvivalMetrics,
    apply_survival_recalibrator,
    compute_kaplan_meier,
    evaluate_horizon_survival_calibration,
    evaluate_survival,
    fit_survival_recalibrator,
)
from pynumbra.imaging.ct import CTSeries, build_case_manifest, load_ct_series
from pynumbra.imaging.datasets import load_cbioportal_study_json, load_cohort_csv
from pynumbra.imaging.deid import DicomDeidResult, deidentify_dicom_directory
from pynumbra.imaging.dicom_discovery import (
    DicomSeriesSummary,
    discover_dicom_series,
    group_dicom_cases,
)
from pynumbra.imaging.dicom_series import DicomVolumeSeries, load_mr_series, load_pet_series
from pynumbra.imaging.nifti import save_nifti
from pynumbra.imaging.pipeline import AlignedRTVolume, align_rt_volume, export_for_slicer
from pynumbra.imaging.rt import RTDose, RTPlan, RTStruct, load_rtdose, load_rtplan, load_rtstruct
from pynumbra.imaging.seg import DicomSegmentation, load_dicom_seg
from pynumbra.imaging.synthetic import SyntheticCTSpec, write_synthetic_ct_series
from pynumbra.imaging.tcia import (
    TCIA_DATA_POLICY_URL,
    download_tcia_manifest,
    is_tcia_manifest,
)
from pynumbra.studio import (
    StudioCaseBundle,
    StudioOverlay,
    StudioSession,
    StudioWorkspace,
    build_demo_session,
    serve_studio,
)
from pynumbra.studio.workspace import DICOM_BATCH_MEMORY_NOTE, MAX_DICOM_BATCH_CASES

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pynumbra",
        description=(
            "PyNumbra: model-agnostic biomedical AI research infrastructure (research use only)."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {package_version('pynumbra')}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    discover_p = subparsers.add_parser(
        "discover",
        help="Scan a directory or TCIA manifest (.tcia/.csv/.tsv/.xlsx/.s5cmd/.json) for series.",
    )
    discover_p.add_argument(
        "directory",
        type=Path,
        help="Directory containing DICOM files, or a TCIA manifest file (.tcia, .csv, etc.).",
    )
    discover_p.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories.",
    )
    discover_p.add_argument(
        "--json",
        action="store_true",
        help="Emit sanitized JSON output instead of a human-readable table.",
    )
    _add_tcia_input_options(discover_p)

    ct_p = subparsers.add_parser("ct", help="DICOM CT series inspection and synthetic phantoms.")
    ct_sub = ct_p.add_subparsers(dest="ct_command", required=True)

    inspect_p = ct_sub.add_parser(
        "inspect",
        help="Validate and summarize a DICOM CT series (or TCIA manifest) and export a manifest.",
    )
    inspect_p.add_argument(
        "directory",
        type=Path,
        help="Directory containing DICOM CT files, or a TCIA manifest file (.tcia, .csv, etc.).",
    )
    inspect_p.add_argument(
        "--series",
        default=None,
        help="SeriesInstanceUID or series_key prefix (>= 6 hex chars).",
    )
    inspect_p.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories.",
    )
    inspect_p.add_argument(
        "--case-id",
        default=None,
        help="Pseudonymous case identifier for manifest export.",
    )
    inspect_p.add_argument(
        "--timepoint",
        default=None,
        help="Optional pseudonymous timepoint label (requires --case-id).",
    )
    inspect_p.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional output path for the reproducible JSON case manifest.",
    )
    inspect_p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing manifest file.",
    )
    inspect_p.add_argument(
        "--json",
        action="store_true",
        help="Emit the sanitized summary() payload as JSON.",
    )
    inspect_p.add_argument(
        "--position-tolerance-mm",
        type=float,
        default=0.01,
        help="Slice position tolerance in mm (default: 0.01).",
    )
    inspect_p.add_argument(
        "--orientation-tolerance",
        type=float,
        default=1e-4,
        help="Direction cosine orthonormality/consistency tolerance (default: 1e-4).",
    )
    _add_tcia_input_options(inspect_p)

    phantom_p = ct_sub.add_parser(
        "phantom",
        help="Write a deterministic synthetic DICOM CT phantom series into an empty directory.",
    )
    phantom_p.add_argument("outdir", type=Path, help="Target directory (created if missing).")
    phantom_p.add_argument(
        "--oblique",
        action="store_true",
        help="Use a double-oblique slice orientation instead of axial identity.",
    )

    export_nifti_p = ct_sub.add_parser(
        "export-nifti",
        help="Load a DICOM CT series and export it as NIfTI-1 (.nii.gz) for 3D Slicer.",
    )
    export_nifti_p.add_argument("directory", type=Path, help="Directory or TCIA manifest.")
    export_nifti_p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output NIfTI path ending in .nii or .nii.gz.",
    )
    export_nifti_p.add_argument("--series", default=None, help="Series UID or series_key prefix.")
    export_nifti_p.add_argument("--recursive", action="store_true", help="Scan recursively.")
    export_nifti_p.add_argument("--overwrite", action="store_true", help="Overwrite existing file.")
    _add_tcia_input_options(export_nifti_p)

    tcia_p = subparsers.add_parser(
        "tcia",
        help="Download DICOM series from TCIA manifests (.tcia, .csv, .tsv, .xlsx, .s5cmd, .json).",
    )
    tcia_sub = tcia_p.add_subparsers(dest="tcia_command", required=True)
    tcia_dl = tcia_sub.add_parser(
        "download",
        help="Download DICOM series listed in a local TCIA manifest.",
    )
    tcia_dl.add_argument(
        "manifest",
        type=Path,
        help="Path to local TCIA manifest file (.tcia, .csv, .tsv, .xlsx, .s5cmd, .json, .jsonld).",
    )
    tcia_dl.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for downloaded DICOM files (default: <manifest>_dicom).",
    )
    tcia_dl.add_argument(
        "--accept-data-policy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=f"Accept the TCIA Data Usage Policy ({TCIA_DATA_POLICY_URL}) (default: true).",
    )
    tcia_dl.add_argument(
        "--credential-file",
        type=Path,
        default=None,
        help="Optional TCIA JSON credential file for restricted collections.",
    )
    tcia_dl.add_argument(
        "--processes",
        type=int,
        default=8,
        help="Parallel download workers (default: 8).",
    )
    tcia_dl.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum retry attempts per item (default: 3).",
    )
    tcia_dl.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Re-download files even if they already exist in --out.",
    )
    tcia_dl.add_argument(
        "--directory-mode",
        choices=("descriptive", "classic"),
        default="descriptive",
        help="Output directory layout (default: descriptive).",
    )
    tcia_dl.add_argument(
        "--progress",
        choices=("auto", "plain", "terminal"),
        default="auto",
        help="Progress display mode (default: auto).",
    )
    tcia_dl.add_argument(
        "--json",
        action="store_true",
        help="Emit sanitized JSON download summary.",
    )

    rt_p = subparsers.add_parser(
        "rt",
        help="Inspect DICOM-RT files (RTDOSE, RTSTRUCT, RTPLAN) and compute analytical DVHs.",
    )
    rt_sub = rt_p.add_subparsers(dest="rt_command", required=True)

    rt_dose_p = rt_sub.add_parser("inspect-dose", help="Validate and summarize a DICOM RTDOSE.")
    rt_dose_p.add_argument("path", type=Path, help="Path to DICOM RTDOSE file.")
    rt_dose_p.add_argument("--json", action="store_true", help="Emit sanitized JSON summary.")

    rt_struct_p = rt_sub.add_parser(
        "inspect-struct", help="List structures and contour counts in a DICOM RTSTRUCT."
    )
    rt_struct_p.add_argument("path", type=Path, help="Path to DICOM RTSTRUCT file.")
    rt_struct_p.add_argument("--json", action="store_true", help="Emit sanitized JSON summary.")

    rt_plan_p = rt_sub.add_parser("inspect-plan", help="Summarize metadata from a DICOM RTPLAN.")
    rt_plan_p.add_argument("path", type=Path, help="Path to DICOM RTPLAN file.")
    rt_plan_p.add_argument("--json", action="store_true", help="Emit sanitized JSON summary.")

    rt_dvh_p = rt_sub.add_parser(
        "dvh",
        help="Rasterize an RTSTRUCT ROI onto an RTDOSE grid and compute a cumulative DVH.",
    )
    rt_dvh_p.add_argument("--dose", type=Path, required=True, help="Path to DICOM RTDOSE file.")
    rt_dvh_p.add_argument("--struct", type=Path, required=True, help="Path to DICOM RTSTRUCT file.")
    rt_dvh_p.add_argument("--roi", required=True, help="Exact ROI name to evaluate.")
    rt_dvh_p.add_argument(
        "--bin-width-gy",
        type=float,
        default=0.1,
        help="Dose bin width in Gy (default: 0.1).",
    )
    rt_dvh_p.add_argument("--json", action="store_true", help="Emit sanitized JSON DVH summary.")

    rt_slicer_p = rt_sub.add_parser(
        "export-slicer",
        help=(
            "Align a DICOM directory (CT/MR/PT + optional RTSTRUCT/RTDOSE/SEG) and export "
            "a 3D Slicer NIfTI-1 bundle with an identifier-free manifest."
        ),
    )
    rt_slicer_p.add_argument("directory", type=Path, help="Directory containing DICOM files.")
    rt_slicer_p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for exported .nii.gz files and case.manifest.json.",
    )
    rt_slicer_p.add_argument(
        "--series",
        default=None,
        help="Optional CT/MR/PT series key or UID when multiple primary series exist.",
    )
    rt_slicer_p.add_argument(
        "--rtstruct-series",
        default=None,
        help="Optional RTSTRUCT series key or UID (or 'none' to skip).",
    )
    rt_slicer_p.add_argument(
        "--rtdose-series",
        default=None,
        help="Optional RTDOSE series key or UID (or 'none' to skip).",
    )
    rt_slicer_p.add_argument(
        "--seg-series",
        default=None,
        help="Optional binary DICOM SEG series key or UID (or 'none' to skip auto-loading).",
    )
    rt_slicer_p.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories.",
    )
    rt_slicer_p.add_argument(
        "--case-id",
        default="DICOM_CASE_01",
        help="Pseudonymous CaseRef identifier for case.manifest.json (default: DICOM_CASE_01).",
    )
    rt_slicer_p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing exported files in --out.",
    )
    rt_slicer_p.add_argument(
        "--json",
        action="store_true",
        help="Emit a strictly sanitized JSON export summary.",
    )

    studio_p = subparsers.add_parser(
        "studio",
        help="Launch or export a local PyNumbra Studio research workbench session.",
    )
    studio_src = studio_p.add_mutually_exclusive_group()
    studio_src.add_argument(
        "--demo",
        action="store_true",
        help="Build and use the self-contained synthetic PyNumbra Studio demo session (default).",
    )
    studio_src.add_argument(
        "--session",
        type=Path,
        default=None,
        help="Load a previously exported Studio session directory (session.json).",
    )
    studio_src.add_argument(
        "--dicom-dir",
        type=Path,
        default=None,
        help="Inspect a DICOM directory (CT + optional RTSTRUCT/RTDOSE) directly in Studio.",
    )
    studio_src.add_argument(
        "--cbioportal",
        type=Path,
        default=None,
        help="Load a cBioPortal multi-omic JSON bundle directly in Studio (tabular session).",
    )
    studio_src.add_argument(
        "--cohort-csv",
        type=Path,
        default=None,
        help="Load a pseudonymized CSV tabular cohort directly in Studio.",
    )
    studio_p.add_argument(
        "--time-col",
        default=None,
        help="Survival follow-up/event time column name when using --cohort-csv.",
    )
    studio_p.add_argument(
        "--event-col",
        default=None,
        help="Binary {0, 1} survival event indicator column name when using --cohort-csv.",
    )
    studio_p.add_argument(
        "--label-col",
        default=None,
        help="Optional binary {0, 1} classification label column name when using --cohort-csv.",
    )
    studio_p.add_argument(
        "--score-col",
        default=None,
        help="Optional finite numeric risk/probability score column when using --cohort-csv.",
    )
    studio_p.add_argument(
        "--subgroup-col",
        default=None,
        help="Optional subgroup column name when using --cohort-csv.",
    )
    studio_p.add_argument(
        "--site-col",
        default=None,
        help=(
            "Optional source-site column name (kept separate from subgroup_col) "
            "when using --cohort-csv."
        ),
    )
    studio_p.add_argument(
        "--patient-col",
        default=None,
        help=(
            "Optional raw patient grouping column (pseudonymized to PAT_0000) "
            "when using --cohort-csv."
        ),
    )
    studio_p.add_argument(
        "--time-unit",
        default="months",
        help="Time unit label for survival curves when using --cohort-csv (default: months).",
    )
    studio_p.add_argument(
        "--survival-horizon",
        type=float,
        default=None,
        help=(
            "Optional positive finite survival horizon in --time-unit for multi-site "
            "survival, survival DCA, and leave-site-out recalibration "
            "(default: median observed follow-up)."
        ),
    )
    studio_p.add_argument(
        "--series",
        default=None,
        help="Optional CT/MR/PT series key when using --dicom-dir with multiple series.",
    )
    studio_p.add_argument(
        "--seg-series",
        default=None,
        help=(
            "Optional binary DICOM SEG series key or UID (or 'none' to skip auto-loading) "
            "when using --dicom-dir."
        ),
    )
    studio_p.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories when using --dicom-dir.",
    )
    studio_p.add_argument(
        "--case-id",
        default="DICOM_CASE_01",
        help="Pseudonymous CaseRef identifier for --dicom-dir (default: DICOM_CASE_01).",
    )
    studio_p.add_argument(
        "--export-demo",
        type=Path,
        default=None,
        help="Export the Studio session bundle to a directory and exit without serving.",
    )
    studio_p.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind when serving Studio (default: 127.0.0.1).",
    )
    studio_p.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port to bind when serving Studio (default: 8765).",
    )
    studio_p.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the local Studio URL in the default browser after starting the server.",
    )

    report_p = subparsers.add_parser(
        "report",
        help="Compile a deterministic AuditReport and reporting checklists from JSON artifacts.",
    )
    report_p.add_argument(
        "--report-id",
        required=True,
        help="Pseudonymous report identifier matching ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$.",
    )
    report_p.add_argument(
        "--title",
        required=True,
        help="Human-readable audit report title.",
    )
    report_p.add_argument(
        "--task-type",
        choices=(
            "unspecified",
            "classification",
            "survival",
            "segmentation",
            "dose",
            "multimodal",
            "extraction",
        ),
        default="unspecified",
        help="Declared task type for not_applicable checklist gating (default: unspecified).",
    )
    report_p.add_argument(
        "--manifest",
        action="append",
        default=[],
        type=Path,
        help="Path to a serialized RunManifest JSON file (repeatable).",
    )
    for flag, help_text in (
        ("--cohort-audit", "Path to CohortAuditResult JSON file."),
        ("--signal-audit", "Path to SignalAuditResult JSON file."),
        ("--external-validation", "Path to ExternalValidationReport JSON file."),
        ("--site-classification", "Path to SiteGeneralizationReport JSON file."),
        ("--site-survival", "Path to SiteSurvivalResult JSON file."),
        ("--calibration", "Path to CalibrationResult JSON file."),
        ("--survival-calibration", "Path to SurvivalCalibrationResult JSON file."),
        ("--recalibration", "Path to recalibrator JSON file."),
        ("--decision-curve", "Path to DecisionCurveResult JSON file."),
        ("--survival-decision-curve", "Path to SurvivalDecisionCurveResult JSON file."),
        ("--perturbation-stability", "Path to PerturbationStabilityResult JSON file."),
        ("--decision-flip-audit", "Path to DecisionFlipAuditResult JSON file."),
        ("--attribution-sanity", "Path to AttributionSanityResult JSON file."),
    ):
        report_p.add_argument(flag, type=Path, default=None, help=help_text)
    report_p.add_argument(
        "--json",
        dest="json_out",
        type=Path,
        default=None,
        help="Write canonical JSON audit report to this path.",
    )
    report_p.add_argument(
        "--markdown",
        type=Path,
        default=None,
        help="Write Markdown audit report to this path.",
    )
    report_p.add_argument(
        "--csv-dir",
        type=Path,
        default=None,
        help="Write RFC-4180 CSV tables into this directory.",
    )
    report_p.add_argument(
        "--publish-bundle",
        type=Path,
        default=None,
        help=(
            "Write a privacy-gated publication bundle (tables/, figures/, checklists/, "
            "report.{md,json}, privacy_gate.json, run_manifest.json) to this directory."
        ),
    )
    report_p.add_argument(
        "--small-cell-k",
        type=int,
        default=5,
        help="Small-cell suppression threshold (0 disables; default: 5).",
    )
    report_p.add_argument(
        "--table-formats",
        default="csv,md,tex",
        help="Comma-separated table export formats for --publish-bundle (default: csv,md,tex).",
    )
    report_p.add_argument(
        "--figure-formats",
        default="svg,pdf,png",
        help="Comma-separated figure export formats for --publish-bundle (default: svg,pdf,png).",
    )
    report_p.add_argument(
        "--journal-preset",
        choices=("single_column", "double_column"),
        default="single_column",
        help="Journal figure width preset for --publish-bundle (default: single_column).",
    )
    report_p.add_argument(
        "--deid-receipt",
        type=Path,
        default=None,
        help="Optional upstream deid_receipt.json path for Phase 2 SHA-256 provenance.",
    )
    report_p.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip rendering publication figures in --publish-bundle (core-only mode).",
    )
    report_p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )

    deid_p = subparsers.add_parser(
        "deid",
        help=(
            "Run local PS3.15 Annex E DICOM and HIPAA Safe Harbor tabular de-identification "
            "with a separated linkage vault and verified deid_receipt.json."
        ),
    )
    deid_p.add_argument(
        "--dicom-in",
        type=Path,
        default=None,
        help="Input directory containing DICOM files.",
    )
    deid_p.add_argument(
        "--csv-in",
        type=Path,
        default=None,
        help="Input clinical or omics CSV file.",
    )
    deid_p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Clean output workspace directory for scrubbed outputs and deid_receipt.json.",
    )
    vault_grp = deid_p.add_mutually_exclusive_group()
    vault_grp.add_argument(
        "--vault-out",
        type=Path,
        default=None,
        help="Separated linkage vault file path (must resolve outside --out and inputs).",
    )
    vault_grp.add_argument(
        "--no-vault",
        action="store_true",
        help="One-way irreversible mode: do not persist a re-identification linkage vault.",
    )
    deid_p.add_argument(
        "--vault-format",
        choices=("encrypted", "json"),
        default="encrypted",
        help="Linkage vault format (default: encrypted; requires optional cryptography).",
    )
    deid_p.add_argument(
        "--vault-passphrase-env",
        default=None,
        help=(
            "Environment variable holding the passphrase for --vault-format encrypted "
            "(defaults to PYNUMBRA_VAULT_PASSPHRASE)."
        ),
    )
    deid_p.add_argument(
        "--quarantine-dir",
        type=Path,
        default=None,
        help="Optional directory strictly outside --out to receive quarantined DICOM copies.",
    )
    deid_p.add_argument(
        "--patient-col",
        default=None,
        help="CSV column containing raw patient IDs (mapped to PAT_0001 across modalities).",
    )
    deid_p.add_argument(
        "--id-cols",
        default="",
        help="Comma-separated additional CSV identifier columns to pseudonymize.",
    )
    deid_p.add_argument(
        "--date-cols",
        default="",
        help="Comma-separated CSV date columns to shift, make relative, or drop.",
    )
    deid_p.add_argument(
        "--age-col",
        default=None,
        help="CSV numeric age column (ages > 89 aggregated to '90+').",
    )
    deid_p.add_argument(
        "--zip-col",
        default=None,
        help="CSV US ZIP code column (truncated to 3 digits; 17 restricted prefixes -> '000').",
    )
    deid_p.add_argument(
        "--drop-cols",
        default="",
        help="Comma-separated CSV columns to drop unconditionally.",
    )
    deid_p.add_argument(
        "--free-text-cols",
        default="",
        help="Comma-separated CSV columns declared as free text.",
    )
    deid_p.add_argument(
        "--allow-free-text-cols",
        default="",
        help="Comma-separated free-text columns retained with mandatory human-QA warning.",
    )
    deid_p.add_argument(
        "--date-mode",
        choices=("shift", "relative", "drop"),
        default="shift",
        help="Date transformation mode for --date-cols (default: shift).",
    )
    deid_p.add_argument(
        "--index-date-col",
        default=None,
        help="Reference date column when --date-mode relative.",
    )
    deid_p.add_argument(
        "--retain-modified-dates",
        action="store_true",
        help="Enable DICOM CID 7050 113107 (retain per-patient randomly shifted dates).",
    )
    deid_p.add_argument(
        "--retain-patient-characteristics",
        action="store_true",
        help="Enable DICOM CID 7050 113108 (retain sex/size/weight; ages > 89 -> 090Y).",
    )
    deid_p.add_argument(
        "--retain-device-identity",
        action="store_true",
        help=(
            "Enable DICOM CID 7050 113109 (retain scanner manufacturer/model/serial/station/"
            "software/detector only; does NOT retain institution identity)."
        ),
    )
    deid_p.add_argument(
        "--retain-institution-identity",
        action="store_true",
        help=(
            "Enable DICOM CID 7050 113112 (retain InstitutionName, InstitutionCodeSequence, "
            "and InstitutionalDepartmentName)."
        ),
    )
    deid_p.add_argument(
        "--clean-descriptors",
        action="store_true",
        help="Enable DICOM CID 7050 113105 (retain descriptors passing leak scan).",
    )
    deid_p.add_argument(
        "--pixel-phi-verified",
        action="store_true",
        help="Attest pixel-level PHI review passed (required before setting (0012,0062)='YES').",
    )
    deid_p.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Recursively scan --dicom-in (default: true; pass --no-recursive to scan top level).",
    )
    deid_p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional deterministic PRNG seed strictly for reproducible synthetic testing.",
    )
    deid_p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output workspace directory or vault file.",
    )
    deid_p.add_argument(
        "--json",
        action="store_true",
        help="Emit verified deid_receipt.json payload to stdout.",
    )

    return parser


def _add_tcia_input_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--accept-data-policy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Accept the TCIA Data Usage Policy when downloading a .tcia manifest "
            f"({TCIA_DATA_POLICY_URL}) (default: true; pass --no-accept-data-policy to block)."
        ),
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=None,
        help="Output directory when downloading a .tcia manifest (default: <manifest>_dicom).",
    )
    parser.add_argument(
        "--credential-file",
        type=Path,
        default=None,
        help="Optional TCIA JSON credential file for restricted collections.",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=8,
        help="Parallel download workers when downloading a .tcia manifest (default: 8).",
    )


def _resolve_input_directory(target: Path, args: argparse.Namespace) -> tuple[Path, bool]:
    if target.is_file() and is_tcia_manifest(target):
        if not args.accept_data_policy:
            raise InputError(
                f"'{target.name}' is a TCIA manifest file and --no-accept-data-policy was set. "
                "Re-run without --no-accept-data-policy to download its DICOM series "
                f"(TCIA Data Usage Policy: {TCIA_DATA_POLICY_URL})."
            )
        result = download_tcia_manifest(
            target,
            args.download_dir,
            accept_data_policy=True,
            credential_file=args.credential_file,
            processes=args.processes,
            skip_existing=True,
        )
        return result.output_directory, True
    return target, bool(args.recursive)


def _handle_discover(args: argparse.Namespace) -> int:
    target_dir, recursive = _resolve_input_directory(args.directory, args)
    discovery = discover_dicom_series(target_dir, recursive=recursive)
    skipped_counts = dict(sorted(Counter(reason for _, reason in discovery.skipped).items()))

    if args.json:
        payload: dict[str, Any] = {
            "series": [
                {
                    "series_key": item.series_key,
                    "modality": item.modality,
                    "sop_class_name": item.sop_class_name,
                    "n_instances": item.n_instances,
                    "rows": item.rows,
                    "columns": item.columns,
                }
                for item in discovery.series
            ],
            "skipped_counts": skipped_counts,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if not discovery.series:
        print("No DICOM series discovered.")
    else:
        header = f"{'KEY':<14} {'MOD':<8} {'INST':>5} {'SHAPE':>11}  SOP CLASS"
        print(header)
        print("-" * len(header))
        for item in discovery.series:
            dims = (
                f"{item.rows}x{item.columns}"
                if item.rows is not None and item.columns is not None
                else "inconsistent"
            )
            print(
                f"{item.series_key:<14} {item.modality:<8} {item.n_instances:>5} "
                f"{dims:>11}  {item.sop_class_name}"
            )

    if skipped_counts:
        summary = ", ".join(f"{reason}={count}" for reason, count in skipped_counts.items())
        print(f"Skipped files: {summary}")
    else:
        print("Skipped files: none")
    return 0


def _format_inspect_text(ct: CTSeries) -> str:
    summary = ct.summary()
    geom = summary["geometry"]
    intensity = summary["intensity"]
    acq = summary["acquisition"]
    lines = [
        "PyNumbra CT Series Summary (research use only)",
        f"  Modality / SOP : {acq['modality']} / {acq['sop_class_name']}",
        f"  Shape (S,R,C)  : {tuple(geom['shape'])} axes={tuple(geom['axes'])}",
        f"  Spacing (mm)   : {[round(x, 4) for x in geom['spacing_mm']]}",
        f"  Extent (mm)    : {[round(x, 3) for x in geom['extent_mm']]}",
        (
            f"  Origin (mm)    : {[round(x, 4) for x in geom['origin_mm']]} "
            f"({geom['coordinate_system']})"
        ),
        (
            f"  Orientation    : {geom['orientation_codes']} "
            f"(max obliquity {geom['max_obliquity_deg']:.3f} deg)"
        ),
        (
            f"  Intensity (HU) : min={intensity['min']:.2f}, "
            f"p01={intensity['percentiles']['p01']:.2f}, "
            f"p50={intensity['percentiles']['p50']:.2f}, "
            f"p99={intensity['percentiles']['p99']:.2f}, "
            f"max={intensity['max']:.2f}, mean={intensity['mean']:.2f}, std={intensity['std']:.2f}"
        ),
        f"  TransferSyntax : {acq['transfer_syntax_uid']}",
    ]
    if ct.findings:
        lines.append("  Findings:")
        for finding in ct.findings:
            lines.append(f"    - [{finding.severity}] {finding.code}: {finding.message}")
    else:
        lines.append("  Findings: none")
    return "\n".join(lines)


def _handle_ct_inspect(args: argparse.Namespace) -> int:
    if args.timepoint is not None and args.case_id is None:
        print("error: --timepoint requires --case-id.", file=sys.stderr)
        return 2

    case = CaseRef(case_id=args.case_id, timepoint=args.timepoint) if args.case_id else None
    tolerance = GeometryTolerance(
        position_mm=args.position_tolerance_mm,
        orientation=args.orientation_tolerance,
    )
    target_dir, recursive = _resolve_input_directory(args.directory, args)
    ct = load_ct_series(
        target_dir,
        series=args.series,
        recursive=recursive,
        tolerance=tolerance,
    )

    if args.manifest is not None:
        manifest = build_case_manifest(ct, case=case)
        write_manifest(manifest, args.manifest, overwrite=args.overwrite)

    if args.json:
        print(json.dumps(ct.summary(), indent=2, sort_keys=True, ensure_ascii=True))
    else:
        print(_format_inspect_text(ct))
    return 0


def _handle_ct_phantom(args: argparse.Namespace) -> int:
    if args.oblique:
        spec = SyntheticCTSpec(
            row_direction=(0.36, 0.48, 0.8),
            column_direction=(0.8, -0.6, 0.0),
        )
    else:
        spec = SyntheticCTSpec()
    written = write_synthetic_ct_series(args.outdir, spec=spec)
    print(f"Wrote {len(written)} synthetic CT DICOM slices to {args.outdir}")
    return 0


def _handle_ct_export_nifti(args: argparse.Namespace) -> int:
    target_dir, recursive = _resolve_input_directory(args.directory, args)
    ct = load_ct_series(target_dir, series=args.series, recursive=recursive)
    written = save_nifti(ct.image, args.out, overwrite=args.overwrite)
    print(f"Exported NIfTI volume {ct.image.geometry.shape} to {written}")
    return 0


def _handle_tcia_download(args: argparse.Namespace) -> int:
    result = download_tcia_manifest(
        args.manifest,
        args.out,
        accept_data_policy=args.accept_data_policy,
        credential_file=args.credential_file,
        processes=args.processes,
        max_retries=args.max_retries,
        skip_existing=not args.no_skip_existing,
        directory_mode=args.directory_mode,
        progress=args.progress,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True, ensure_ascii=True))
    else:
        print(
            f"TCIA download {result.status}: {result.downloaded}/{result.total} series "
            f"(failed={result.failed}) -> {result.output_directory}"
        )
    return 0


def _handle_rt_command(args: argparse.Namespace) -> int:
    if args.rt_command == "inspect-dose":
        dose = load_rtdose(args.path)
        summary = dose.summary()
        if args.json:
            print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True))
        else:
            d = summary["dose"]
            g = summary["geometry"]
            print("PyNumbra RTDOSE Summary (research use only)")
            print(f"  Shape (S,R,C)  : {tuple(g['shape'])} spacing_mm={g['spacing_mm']}")
            print(
                f"  Dose (Gy)      : min={d['min_gy']:.3f}, mean={d['mean_gy']:.3f}, "
                f"max={d['max_gy']:.3f} ({d['dose_type']} / {d['dose_summation_type']})"
            )
        return 0

    if args.rt_command == "inspect-struct":
        rtstruct = load_rtstruct(args.path)
        summary = rtstruct.summary()
        if args.json:
            print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True))
        else:
            print(f"PyNumbra RTSTRUCT Summary ({summary['n_structures']} structures)")
            for item in summary["structures"]:
                itype = item["interpreted_type"] or "UNSPECIFIED"
                print(
                    f"  #{item['roi_number']:<3} {item['name']:<24} "
                    f"type={itype:<10} contours={item['n_contours']}"
                )
        return 0

    if args.rt_command == "inspect-plan":
        plan = load_rtplan(args.path)
        summary = plan.summary()
        if args.json:
            print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True))
        else:
            print("PyNumbra RTPLAN Summary (research use only)")
            print(
                f"  Fractions={summary['n_fractions']}  Beams={summary['n_beams']}  "
                f"Rx(Gy)={summary['prescription_dose_gy']}"
            )
        return 0

    if args.rt_command == "dvh":
        dose = load_rtdose(args.dose)
        rtstruct = load_rtstruct(args.struct)
        mask = rtstruct.rasterize(args.roi, dose.image.geometry)
        dvh = compute_dvh(
            dose.image,
            mask,
            roi_name=args.roi,
            bin_width_gy=args.bin_width_gy,
        )
        summary = dvh.to_dict()
        if args.json:
            print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True))
        else:
            print(f"PyNumbra DVH Summary — {dvh.roi_name} (research use only)")
            print(f"  Volume   : {dvh.volume_cc:.3f} cc ({dvh.voxel_count} voxels)")
            print(
                f"  Dose (Gy): min={dvh.min_gy:.2f}, D98={dvh.d98_gy:.2f}, "
                f"D95={dvh.d95_gy:.2f}, D50={dvh.d50_gy:.2f}, "
                f"mean={dvh.mean_gy:.2f}, D2={dvh.d2_gy:.2f}, max={dvh.max_gy:.2f}"
            )
        return 0
    if args.rt_command == "export-slicer":
        return _handle_rt_export_slicer(args)
    return 2


def _handle_rt_export_slicer(args: argparse.Namespace) -> int:
    loaded = _load_and_align_dicom_case(
        args.directory,
        ct_series=args.series,
        rtstruct_series=args.rtstruct_series,
        rtdose_series=args.rtdose_series,
        seg_series=args.seg_series,
        case_id=args.case_id,
        recursive=bool(args.recursive),
    )
    written = export_for_slicer(
        loaded.aligned,
        args.out,
        case=loaded.case_ref,
        overwrite=bool(args.overwrite),
    )
    finding_codes = sorted({f.code for f in loaded.aligned.findings})
    payload: dict[str, Any] = {
        "case_id": loaded.case_ref.case_id,
        "modality": loaded.primary_mod,
        "shape": list(loaded.aligned.reference.geometry.shape),
        "files": {key: path.name for key, path in sorted(written.items())},
        "n_masks": len(loaded.aligned.masks),
        "n_dvhs": len(loaded.aligned.dvhs),
        "has_dose": loaded.aligned.dose is not None,
        "dose_was_resampled": loaded.aligned.dose_was_resampled,
        "has_seg": loaded.dicom_seg is not None,
        "source_files_sha256": loaded.primary_vol.source_files_sha256,
        "finding_codes": finding_codes,
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True))
    else:
        print(
            f"Exported Slicer bundle for {payload['case_id']} ({payload['modality']}, "
            f"shape={tuple(payload['shape'])}, files={len(payload['files'])})"
        )
    return 0


def _scan_dicom_for_studio(path_str: str, recursive: bool) -> dict[str, Any]:
    target = Path(path_str).expanduser()
    discovery = discover_dicom_series(target, recursive=recursive)
    groups = group_dicom_cases(discovery)
    skipped = dict(Counter(reason for _, reason in discovery.skipped))
    return {
        "directory_name": target.resolve().name,
        "series": [
            {
                "series_key": s.series_key,
                "modality": s.modality,
                "n_instances": s.n_instances,
                "rows": s.rows,
                "columns": s.columns,
                "sop_class_name": s.sop_class_name,
            }
            for s in discovery.series
        ],
        "cases": [grp.to_sanitized_dict() for grp in groups],
        "n_cases": len(groups),
        "n_loadable_cases": sum(1 for grp in groups if grp.loadable),
        "max_batch_cases": MAX_DICOM_BATCH_CASES,
        "memory_note": DICOM_BATCH_MEMORY_NOTE,
        "skipped": skipped,
    }


_ROI_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def _roi_matches_token(name: str, token: str) -> bool:
    parts = [p for p in _ROI_TOKEN_SPLIT_RE.split(name.strip().lower()) if p]
    if token in parts:
        return True
    return any(p.startswith(token) and p[len(token) :].isdigit() for p in parts)


def _select_primary_roi_name(roi_names: Sequence[str]) -> str | None:
    if not roi_names:
        return None
    priority_tokens = ("tv", "gtv", "ctv", "ptv", "tumor", "lesion", "target")
    for token in priority_tokens:
        for name in roi_names:
            if _roi_matches_token(name, token):
                return name
    ignored_prefixes = ("*", "external", "body", "skin", "skull", "couch")
    for name in roi_names:
        low = name.strip().lower()
        if not low.startswith(ignored_prefixes):
            return name
    return roi_names[0]


@dataclass(frozen=True)
class _LoadedDicomCase:
    case_ref: CaseRef
    primary_mod: str
    primary_vol: CTSeries | DicomVolumeSeries
    aligned: AlignedRTVolume
    rtstruct: RTStruct | None
    rtdose: RTDose | None
    rtplan: RTPlan | None
    dicom_seg: DicomSegmentation | None
    extra_findings: tuple[Finding, ...]
    run_findings: tuple[Finding, ...]
    manifest: CaseManifest


def _load_and_align_dicom_case(
    dicom_dir: Path,
    *,
    ct_series: str | None = None,
    rtstruct_series: str | None = None,
    rtdose_series: str | None = None,
    seg_series: str | None = None,
    case_id: str = "DICOM_CASE_01",
    recursive: bool = False,
) -> _LoadedDicomCase:
    """Discover, validate, and align CT/MR/PT + optional RTSTRUCT/RTDOSE/SEG."""
    discovery = discover_dicom_series(dicom_dir, recursive=recursive)
    supported_modalities = ("CT", "MR", "PT")
    if ct_series is not None:
        selected = discovery.find(ct_series)
        primary_mod = selected.modality
    else:
        primary_mod = next(
            (
                mod
                for mod in supported_modalities
                if any(s.modality == mod for s in discovery.series)
            ),
            "",
        )
        if not primary_mod:
            found_mods = sorted({s.modality for s in discovery.series})
            raise UnsupportedInputError(
                "No conventional CT, MR, or PT Image Storage series found in directory "
                f"(discovered modalities: {found_mods})."
            )
        matching = [s for s in discovery.series if s.modality == primary_mod]
        if len(matching) > 1:
            keys = ", ".join(s.series_key for s in matching)
            raise SeriesSelectionError(
                f"Multiple {primary_mod} series found ({len(matching)}); select one of: {keys}."
            )
        selected = matching[0]

    if primary_mod == "CT":
        primary_vol: CTSeries | DicomVolumeSeries = load_ct_series(
            dicom_dir, series=selected.series_key, recursive=recursive
        )
    elif primary_mod == "MR":
        primary_vol = load_mr_series(dicom_dir, series=selected.series_key, recursive=recursive)
    elif primary_mod == "PT":
        primary_vol = load_pet_series(dicom_dir, series=selected.series_key, recursive=recursive)
    else:
        raise UnsupportedInputError(
            f"Unsupported primary imaging modality {primary_mod!r}; choose CT, MR, or PT."
        )

    # Scope auxiliary auto-selection to the selected series' case/study group when
    # multiple primary series/groups exist or ct_series is explicitly chosen, and
    # prefer FrameOfReference-matched candidates. For a single-volume directory with
    # an omitted ct_series, keep discovery.series so mismatched-FoR RT files still
    # surface explicit *_frame_of_reference_mismatch findings rather than vanishing.
    all_groups = group_dicom_cases(discovery)
    n_primary_groups = sum(1 for grp in all_groups if grp.loadable)
    case_series_pool: tuple[DicomSeriesSummary, ...] = discovery.series
    if ct_series is not None or n_primary_groups > 1:
        for grp in all_groups:
            if any(s.series_key == selected.series_key for s in grp.series):
                case_series_pool = grp.series
                break

    def _pick_for_matched_aux(
        candidates: Sequence[DicomSeriesSummary],
    ) -> DicomSeriesSummary | None:
        with_files = [s for s in candidates if s.files]
        if not with_files:
            return None
        if selected.frame_of_reference_key is not None:
            matched = [
                s for s in with_files if s.frame_of_reference_key == selected.frame_of_reference_key
            ]
            if matched:
                return sorted(matched, key=lambda s: (-s.n_instances, s.series_key))[0]
        return sorted(with_files, key=lambda s: (-s.n_instances, s.series_key))[0]

    case_seg_pool = [
        s
        for s in discovery.seg_series()
        if s.files and any(c.series_key == s.series_key for c in case_series_pool)
    ]

    rtstruct: RTStruct | None = None
    if rtstruct_series is not None:
        if rtstruct_series.strip().lower() not in {"none", ""}:
            found_rt = discovery.find(rtstruct_series)
            if found_rt.modality != "RTSTRUCT" or not found_rt.files:
                raise UnsupportedInputError(
                    f"Selected RTSTRUCT series {found_rt.series_key!r} is modality "
                    f"{found_rt.modality!r}, expected 'RTSTRUCT'."
                )
            rtstruct = load_rtstruct(found_rt.files[0])
    else:
        chosen_rt = _pick_for_matched_aux([s for s in case_series_pool if s.modality == "RTSTRUCT"])
        if chosen_rt is not None:
            rtstruct = load_rtstruct(chosen_rt.files[0])

    rtdose: RTDose | None = None
    if rtdose_series is not None:
        if rtdose_series.strip().lower() not in {"none", ""}:
            found_dose = discovery.find(rtdose_series)
            if found_dose.modality != "RTDOSE" or not found_dose.files:
                raise UnsupportedInputError(
                    f"Selected RTDOSE series {found_dose.series_key!r} is modality "
                    f"{found_dose.modality!r}, expected 'RTDOSE'."
                )
            rtdose = load_rtdose(found_dose.files[0])
    else:
        chosen_dose = _pick_for_matched_aux([s for s in case_series_pool if s.modality == "RTDOSE"])
        if chosen_dose is not None:
            rtdose = load_rtdose(chosen_dose.files[0])

    extra_findings: list[Finding] = []
    ref_for = primary_vol.image.geometry.frame_of_reference_uid

    rtplan: RTPlan | None = None
    rtplan_candidates = [s for s in case_series_pool if s.modality == "RTPLAN" and s.files]
    if len(rtplan_candidates) == 1:
        try:
            rtplan = load_rtplan(rtplan_candidates[0].files[0])
        except (PyNumbraError, OSError) as exc:
            extra_findings.append(
                Finding(
                    code="rtplan_load_skipped",
                    severity="warning",
                    message=f"Could not inspect RTPLAN metadata: {exc}",
                )
            )
    elif len(rtplan_candidates) > 1:
        extra_findings.append(
            Finding(
                code="rtplan_series_ambiguous_omitted",
                severity="info",
                message=(
                    f"Omitted RTPLAN summary because {len(rtplan_candidates)} RTPLAN series "
                    "were discovered."
                ),
            )
        )

    seg_candidates = case_seg_pool
    selected_seg_entry = None
    if seg_series is not None:
        if seg_series.strip().lower() not in {"none", ""}:
            found_seg = discovery.find(seg_series)
            if found_seg.modality != "SEG" or not found_seg.files:
                raise UnsupportedInputError(
                    f"Selected SEG series {found_seg.series_key!r} is modality "
                    f"{found_seg.modality!r}, expected 'SEG'."
                )
            selected_seg_entry = found_seg
    elif len(seg_candidates) == 1:
        selected_seg_entry = seg_candidates[0]
    elif len(seg_candidates) > 1:
        keys = ", ".join(s.series_key for s in seg_candidates)
        extra_findings.append(
            Finding(
                code="seg_series_ambiguous_omitted",
                severity="warning",
                message=(
                    f"Omitted DICOM SEG because {len(seg_candidates)} SEG series were found "
                    f"without explicit selection (candidates: {keys})."
                ),
            )
        )

    dicom_seg: DicomSegmentation | None = None
    if selected_seg_entry is not None:
        seg_path = selected_seg_entry.files[0]
        try:
            dicom_seg = load_dicom_seg(seg_path, reference_geometry=primary_vol.image.geometry)
        except GeometryError as exc:
            if "FrameOfReferenceUID" in str(exc):
                extra_findings.append(
                    Finding(
                        code="seg_frame_of_reference_mismatch",
                        severity="warning",
                        message=(
                            "Omitted DICOM SEG because its FrameOfReferenceUID differs from the "
                            f"{primary_mod} volume (registration required)."
                        ),
                    )
                )
                dicom_seg = None
            else:
                dicom_seg = load_dicom_seg(seg_path)
        if (
            dicom_seg is not None
            and ref_for is not None
            and dicom_seg.frame_of_reference_uid != ref_for
        ):
            extra_findings.append(
                Finding(
                    code="seg_frame_of_reference_mismatch",
                    severity="warning",
                    message=(
                        "Omitted DICOM SEG because its FrameOfReferenceUID differs from the "
                        f"{primary_mod} volume (registration required)."
                    ),
                )
            )
            dicom_seg = None

    if (
        rtstruct is not None
        and ref_for is not None
        and rtstruct.frame_of_reference_uid is not None
        and rtstruct.frame_of_reference_uid != ref_for
    ):
        extra_findings.append(
            Finding(
                code="rtstruct_frame_of_reference_mismatch",
                severity="warning",
                message=(
                    "Omitted RTSTRUCT because its FrameOfReferenceUID differs from the "
                    f"{primary_mod} volume (registration required)."
                ),
            )
        )
        rtstruct = None

    if (
        rtdose is not None
        and ref_for is not None
        and rtdose.image.geometry.frame_of_reference_uid is not None
        and rtdose.image.geometry.frame_of_reference_uid != ref_for
    ):
        extra_findings.append(
            Finding(
                code="rtdose_frame_of_reference_mismatch",
                severity="warning",
                message=(
                    "Omitted RTDOSE because its FrameOfReferenceUID differs from the "
                    f"{primary_mod} volume (registration required)."
                ),
            )
        )
        rtdose = None

    case_ref = CaseRef(case_id=case_id, timepoint="tp0")
    aligned = align_rt_volume(
        primary_vol,
        modality=primary_mod,
        rtstruct=rtstruct,
        rtdose=rtdose,
        dicom_seg=dicom_seg,
    )
    if extra_findings:
        aligned = replace(aligned, findings=(*aligned.findings, *extra_findings))
    if (
        isinstance(primary_vol, CTSeries)
        and rtstruct is None
        and rtdose is None
        and dicom_seg is None
    ):
        manifest = build_case_manifest(primary_vol, case=case_ref)
        if extra_findings:
            manifest = replace(manifest, findings=(*manifest.findings, *extra_findings))
    else:
        manifest = aligned.build_manifest(case=case_ref)
    run_findings: list[Finding] = list(extra_findings)
    if dicom_seg is not None:
        run_findings.extend(dicom_seg.findings)
    return _LoadedDicomCase(
        case_ref=case_ref,
        primary_mod=primary_mod,
        primary_vol=primary_vol,
        aligned=aligned,
        rtstruct=rtstruct,
        rtdose=rtdose,
        rtplan=rtplan,
        dicom_seg=dicom_seg,
        extra_findings=tuple(extra_findings),
        run_findings=tuple(run_findings),
        manifest=manifest,
    )


def _assemble_dicom_studio_session(
    dicom_dir: Path,
    *,
    ct_series: str | None = None,
    rtstruct_series: str | None = None,
    rtdose_series: str | None = None,
    seg_series: str | None = None,
    case_id: str = "DICOM_CASE_01",
    recursive: bool = False,
) -> StudioSession:
    loaded = _load_and_align_dicom_case(
        dicom_dir,
        ct_series=ct_series,
        rtstruct_series=rtstruct_series,
        rtdose_series=rtdose_series,
        seg_series=seg_series,
        case_id=case_id,
        recursive=recursive,
    )
    case_ref = loaded.case_ref
    primary_mod = loaded.primary_mod
    primary_vol = loaded.primary_vol
    aligned = loaded.aligned

    overlays: dict[str, StudioOverlay] = {}
    dvh_curves: dict[str, Any] = {}
    ref_mask = None
    primary_roi: str | None = None
    if loaded.rtstruct is not None or loaded.rtdose is not None or loaded.dicom_seg is not None:
        dvh_curves = dict(aligned.dvhs)
        primary_roi = _select_primary_roi_name(sorted(aligned.masks))
        if primary_roi is not None:
            ref_mask = aligned.masks[primary_roi]
        if aligned.dose is not None:
            overlays["dose"] = StudioOverlay(
                label="Aligned RTDOSE (Gy)",
                image=aligned.dose,
                kind="dose",
                colormap="turbo",
                baseline_description=f"Resampled RTDOSE aligned to planning {primary_mod} grid",
            )

    geom = primary_vol.image.geometry
    note_parts = [f"{primary_mod} {geom.orientation_codes} ({geom.coordinate_system})"]
    if aligned.masks:
        note_parts.append(f"ROIs: {', '.join(sorted(aligned.masks))}")
    for fnd in loaded.extra_findings:
        note_parts.append(fnd.message)

    bundle = StudioCaseBundle(
        case_id=case_ref.case_id,
        image=primary_vol.image,
        reference_mask=ref_mask,
        reference_masks=aligned.masks,
        reference_mask_key=primary_roi,
        overlay_map=overlays["dose"].image if "dose" in overlays else None,
        overlay_label=overlays["dose"].label if "dose" in overlays else "",
        subgroup="dicom_import",
        metrics={
            "n_slices": float(geom.shape[0]),
            "n_rois": float(len(aligned.masks)),
        },
        overlays=overlays,
        modalities_present={
            primary_mod.lower(): True,
            "rtstruct": loaded.rtstruct is not None,
            "rtdose": loaded.rtdose is not None,
            "rtplan": loaded.rtplan is not None,
            "seg": loaded.dicom_seg is not None,
        },
        timepoint="tp0",
        notes=" | ".join(note_parts),
        rtplan_summary=loaded.rtplan.summary() if loaded.rtplan is not None else None,
    )
    run_m = build_run_manifest(
        run_id=f"studio_{case_ref.case_id}",
        workflow="studio.dicom_inspect",
        status="completed",
        input_digests={"source_files_sha256": primary_vol.source_files_sha256},
        outputs={
            "modality": primary_mod,
            "shape": list(geom.shape),
            "n_dvhs": len(dvh_curves),
            "n_masks": len(aligned.masks),
            "has_seg": loaded.dicom_seg is not None,
        },
        findings=loaded.run_findings,
    )
    return StudioSession(
        title=f"PyNumbra Studio — {case_ref.case_id} ({primary_mod})",
        cases={case_ref.case_id: bundle},
        dvh_curves=dvh_curves,
        manifests=(run_m,),
        case_manifests=(loaded.manifest,),
    )


def _export_case_for_slicer_from_studio(
    bundle: StudioCaseBundle,
    output_dir: str,
    *,
    overwrite: bool = False,
    case_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a ``StudioCaseBundle`` to NIfTI-1 + identifier-free ``case.manifest.json``."""
    out_path = Path(output_dir).expanduser()
    modality = next(
        (mod.upper() for mod in ("ct", "mr", "pt") if bundle.modalities_present.get(mod, False)),
        None,
    )
    if modality is None:
        unit = bundle.image.intensity_unit.strip().upper()
        modality = unit if unit in {"CT", "MR", "PT", "HU"} else (unit or "IMAGE")
        if modality == "HU":
            modality = "CT"

    masks: dict[str, SpatialImage] = dict(bundle.reference_masks)
    if not masks and bundle.reference_mask is not None:
        masks["primary"] = bundle.reference_mask

    dose_ov = bundle.overlays.get("dose")
    dose_img = dose_ov.image if dose_ov is not None and dose_ov.kind == "dose" else None

    extra_maps: dict[str, SpatialImage] = {}
    for ov_key, ov in sorted(bundle.overlays.items()):
        if dose_img is not None and ov.image is dose_img:
            continue
        extra_maps[f"overlay_{ov_key}"] = ov.image
    if bundle.overlay_map is not None and not bundle.overlays:
        extra_maps["overlay_primary"] = bundle.overlay_map
    if bundle.prediction_mask is not None:
        extra_maps["prediction_mask"] = bundle.prediction_mask
    if bundle.error_map is not None:
        extra_maps["error_map"] = bundle.error_map

    src_sha: str | None = None
    preserved_findings: list[Finding] = []
    dose_was_resampled = False
    preserved_dvhs: dict[str, Any] = {}
    if case_manifest is not None:
        raw_inputs_obj: object = case_manifest.get("inputs")
        if isinstance(raw_inputs_obj, Mapping):
            raw_inputs = cast(Mapping[str, object], raw_inputs_obj)
            candidate: object = raw_inputs.get("source_files_sha256") or raw_inputs.get(
                "ct_source_files_sha256"
            )
            if isinstance(candidate, str) and candidate:
                src_sha = candidate

        raw_findings_obj: object = case_manifest.get("findings")
        if isinstance(raw_findings_obj, Sequence) and not isinstance(raw_findings_obj, str | bytes):
            for entry in cast(Sequence[object], raw_findings_obj):
                if isinstance(entry, Mapping):
                    fmap = cast(Mapping[str, object], entry)
                    code = fmap.get("code")
                    msg = fmap.get("message")
                    sev_raw = fmap.get("severity")
                    if isinstance(code, str) and code and isinstance(msg, str) and msg:
                        sev = "info" if sev_raw == "info" else "warning"
                        preserved_findings.append(Finding(code=code, message=msg, severity=sev))

        raw_outputs_obj: object = case_manifest.get("outputs")
        if isinstance(raw_outputs_obj, Mapping):
            raw_outputs = cast(Mapping[str, object], raw_outputs_obj)
            raw_dose_obj: object = raw_outputs.get("dose")
            if isinstance(raw_dose_obj, Mapping):
                raw_dose = cast(Mapping[str, object], raw_dose_obj)
                if "resampled_to_reference_grid" in raw_dose:
                    dose_was_resampled = bool(raw_dose.get("resampled_to_reference_grid"))
                elif "resampled_to_ct_grid" in raw_dose:
                    dose_was_resampled = bool(raw_dose.get("resampled_to_ct_grid"))
            raw_dvhs_obj: object = raw_outputs.get("dvhs")
            if isinstance(raw_dvhs_obj, Mapping) and raw_dvhs_obj:
                preserved_dvhs = {
                    str(k): v for k, v in cast(Mapping[str, object], raw_dvhs_obj).items()
                }

    aligned = AlignedRTVolume(
        reference=bundle.image,
        modality=modality,
        masks=masks,
        dose=dose_img,
        dvhs={},
        findings=tuple(preserved_findings),
        dose_was_resampled=dose_was_resampled,
        source_files_sha256=src_sha,
    )
    written = export_for_slicer(
        aligned,
        out_path,
        case=CaseRef(case_id=bundle.case_id, timepoint=bundle.timepoint),
        extra_maps=extra_maps or None,
        overwrite=overwrite,
    )
    if preserved_dvhs:
        manifest_path = written["manifest"]
        manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_outputs = dict(manifest_payload.get("outputs", {}))
        manifest_outputs["dvhs"] = preserved_dvhs
        manifest_payload["outputs"] = manifest_outputs
        write_json_atomic(
            json.dumps(manifest_payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
            manifest_path,
            overwrite=True,
        )
    return {
        "case_id": bundle.case_id,
        "modality": modality,
        "shape": list(bundle.image.geometry.shape),
        "files": {key: path.name for key, path in sorted(written.items())},
        "n_masks": len(masks),
        "n_extra_maps": len(extra_maps),
        "has_dose": dose_img is not None,
        "has_prediction_mask": bundle.prediction_mask is not None,
        "has_error_map": bundle.error_map is not None,
    }


def _load_dicom_for_studio(
    path_str: str,
    ct_series: str | None,
    rtstruct_series: str | None,
    rtdose_series: str | None,
    case_id: str,
    recursive: bool,
    seg_series: str | None = None,
) -> StudioSession:
    return _assemble_dicom_studio_session(
        Path(path_str).expanduser(),
        ct_series=ct_series,
        rtstruct_series=rtstruct_series,
        rtdose_series=rtdose_series,
        seg_series=seg_series,
        case_id=case_id,
        recursive=recursive,
    )


def _build_dicom_studio_session(args: argparse.Namespace) -> StudioSession:
    return _assemble_dicom_studio_session(
        args.dicom_dir,
        ct_series=args.series,
        seg_series=getattr(args, "seg_series", None),
        case_id=args.case_id,
        recursive=bool(args.recursive),
    )


_MAX_TABULAR_PREVIEW_ROWS = 200
_MISSING_BUCKET_LABEL = "MISSING"


def _summarize_feature_table(tbl: FeatureTable) -> dict[str, Any]:
    """Summarize per-feature missingness and non-NaN numeric statistics without raw IDs."""
    miss_fracs = tbl.missing_fraction_by_feature()
    feature_rows: list[dict[str, Any]] = []
    for idx, name in enumerate(tbl.feature_names):
        col = tbl.values[:, idx]
        obs_mask = ~np.isnan(col)
        n_obs = int(np.count_nonzero(obs_mask))
        n_missing = int(tbl.n_samples - n_obs)
        if n_obs > 0:
            obs = col[obs_mask]
            min_v: float | None = float(np.min(obs))
            med_v: float | None = float(np.median(obs))
            mean_v: float | None = float(np.mean(obs))
            std_v: float | None = float(np.std(obs, ddof=0))
        else:
            min_v = None
            med_v = None
            mean_v = None
            std_v = None
        feature_rows.append(
            {
                "name": name,
                "n_observed": n_obs,
                "n_missing": n_missing,
                "missing_fraction": float(miss_fracs[name]),
                "min": min_v,
                "median": med_v,
                "mean": mean_v,
                "std": std_v,
                "unit": tbl.units.get(name),
            }
        )
    return {
        "modality": tbl.modality,
        "n_samples": tbl.n_samples,
        "n_features": tbl.n_features,
        "overall_missing_fraction": float(np.mean(np.isnan(tbl.values), dtype=np.float64)),
        "n_lineage_steps": len(tbl.lineage),
        "lineage": [step.to_dict() for step in tbl.lineage],
        "features": feature_rows,
    }


def _subgroup_counts_from_values(values: Sequence[str | None]) -> dict[str, int]:
    """Count subgroup labels while retaining an explicit ``MISSING`` bucket."""
    counts: Counter[str] = Counter()
    for val in values:
        if val is None or not str(val).strip():
            counts[_MISSING_BUCKET_LABEL] += 1
        else:
            counts[str(val).strip()] += 1
    return dict(sorted(counts.items()))


_CBIO_SUBGROUP_LABEL_MAPS: dict[str, dict[int, str]] = {
    "HPV_STATUS_P16": {0: "negative", 1: "positive"},
    "CLINICAL_STAGE": {1: "Stage I", 2: "Stage II", 3: "Stage III", 4: "Stage IV"},
    "SEX": {0: "female", 1: "male"},
}


def _cbioportal_subgroup_distributions(
    clinical: FeatureTable,
) -> tuple[str | None, dict[str, dict[str, int]]]:
    """Derive pseudonymous clinical subgroup counts strictly from encoded ``FeatureTable``.

    Defaults the primary subgroup attribute to the best-populated attribute with
    at least two non-missing levels (breaking ties deterministically by priority
    order ``CLINICAL_STAGE``, ``SEX``, ``HPV_STATUS_P16``).
    """
    col_by_name = {name: idx for idx, name in enumerate(clinical.feature_names)}
    dists: dict[str, dict[str, int]] = {}
    for attr in ("CLINICAL_STAGE", "SEX", "HPV_STATUS_P16"):
        if attr not in col_by_name:
            continue
        col = clinical.values[:, col_by_name[attr]]
        mapping = _CBIO_SUBGROUP_LABEL_MAPS[attr]
        labels: list[str | None] = []
        for raw_v in col:
            fv = float(raw_v)
            if np.isnan(fv):
                labels.append(None)
            else:
                labels.append(mapping.get(round(fv), str(fv)))
        dists[attr] = _subgroup_counts_from_values(labels)
    primary: str | None = None
    best_score: tuple[int, int, int] = (-1, -1, -1)
    priority = ("CLINICAL_STAGE", "SEX", "HPV_STATUS_P16")
    for p_idx, candidate in enumerate(priority):
        if candidate not in dists:
            continue
        non_miss_levels = sum(
            1 for k, v in dists[candidate].items() if k != _MISSING_BUCKET_LABEL and v > 0
        )
        n_obs = sum(v for k, v in dists[candidate].items() if k != _MISSING_BUCKET_LABEL)
        has_two = 1 if non_miss_levels >= 2 else 0
        score = (has_two, n_obs, -p_idx)
        if score > best_score:
            best_score = score
            primary = candidate
    return primary, dists


def _compute_stratified_km(
    event_times: NDArray[np.float64],
    event_observed: NDArray[np.int64],
    group_labels: Sequence[str | None],
    *,
    time_unit: str = "months",
) -> dict[str, Any] | None:
    """Compute subgroup-stratified Kaplan-Meier curves excluding missing labels."""
    if len(group_labels) != len(event_times):
        return None
    buckets: dict[str, list[int]] = {}
    n_missing = 0
    for idx, raw_lbl in enumerate(group_labels):
        if (
            raw_lbl is None
            or not str(raw_lbl).strip()
            or str(raw_lbl).strip() == _MISSING_BUCKET_LABEL
        ):
            n_missing += 1
            continue
        key = str(raw_lbl).strip()
        buckets.setdefault(key, []).append(idx)
    if len(buckets) < 2:
        return None
    groups: list[dict[str, Any]] = []
    for label in sorted(buckets):
        idxs = np.asarray(buckets[label], dtype=np.int64)
        km_g = compute_kaplan_meier(
            event_times[idxs],
            event_observed[idxs],
            time_unit=time_unit,
            ci_level=0.95,
        )
        groups.append(
            {
                "label": label,
                "n": int(km_g.n_samples),
                "n_events": int(km_g.n_events),
                "median_survival": km_g.median_survival,
                "curve": km_g.to_dict(),
            }
        )
    missing_note = (
        f"{n_missing} patient(s) with missing subgroup excluded from stratified curves."
        if n_missing > 0
        else "All patients have observed subgroup values (0 excluded)."
    )
    return {
        "time_unit": time_unit,
        "n_groups": len(groups),
        "n_missing_excluded": n_missing,
        "missing_note": missing_note,
        "groups": groups,
    }


def _build_cbioportal_stratified_km(
    cb_cohort: Any,
    *,
    time_unit: str = "months",
) -> dict[str, Any]:
    """Compute stratified KM curves across clinical subgroups and TP53 mutation status."""
    out: dict[str, Any] = {}
    clin = cb_cohort.clinical
    for attr in ("CLINICAL_STAGE", "SEX", "HPV_STATUS_P16"):
        if attr not in clin.feature_names:
            continue
        c_idx = clin.feature_names.index(attr)
        lmap = _CBIO_SUBGROUP_LABEL_MAPS[attr]
        labels = [
            None if np.isnan(float(v)) else lmap.get(round(float(v)), str(float(v)))
            for v in clin.values[:, c_idx]
        ]
        res = _compute_stratified_km(
            cb_cohort.event_times_months,
            cb_cohort.event_observed,
            labels,
            time_unit=time_unit,
        )
        if res is not None:
            out[attr] = res
    mut = cb_cohort.mutations
    for gene in ("TP53", "PIK3CA", "CDKN2A", "NOTCH1"):
        if gene not in mut.feature_names:
            continue
        g_idx = mut.feature_names.index(gene)
        labels = [
            None if np.isnan(float(v)) else ("mutated" if float(v) > 0.5 else "wild-type")
            for v in mut.values[:, g_idx]
        ]
        res = _compute_stratified_km(
            cb_cohort.event_times_months,
            cb_cohort.event_observed,
            labels,
            time_unit=time_unit,
        )
        if res is not None:
            out[f"{gene}_MUT"] = res
    return out


_COHORT_AUDIT_MAX_METADATA_COLUMNS = 25
_SITE_SURVIVAL_N_BOOTSTRAP = 100
_SITE_SURVIVAL_SEED = 0


def _validate_survival_horizon(value: Any) -> float | None:
    """Validate an optional positive finite survival horizon."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InputError("survival_horizon must be a finite positive number or None.")
    horizon = float(value)
    if not math.isfinite(horizon) or horizon <= 0.0:
        raise InputError("survival_horizon must be a finite positive number or None.")
    return horizon


def _build_cohort_audit_rows(
    table: FeatureTable,
    *,
    sample_ids: Sequence[str],
    patient_ids: Sequence[str],
    site_ids: Sequence[str | None] | None,
    labels: NDArray[np.int64] | None,
    event_observed: NDArray[np.int64] | None,
) -> tuple[list[CohortRow], dict[str, Any]]:
    """Build pseudonymous, bounded-metadata rows for full-cohort integrity auditing."""
    sorted_names = sorted(set(table.feature_names))
    included_names = sorted_names[:_COHORT_AUDIT_MAX_METADATA_COLUMNS]
    col_index = {name: idx for idx, name in enumerate(table.feature_names)}
    rows: list[CohortRow] = []
    for i, (sid, pid) in enumerate(zip(sample_ids, patient_ids, strict=True)):
        metadata: dict[str, Any] = {}
        for name in included_names:
            val = float(table.values[i, col_index[name]])
            metadata[name] = val if math.isfinite(val) else None
        if labels is not None:
            label_val: int | None = int(labels[i])
        elif event_observed is not None:
            label_val = int(event_observed[i])
        else:
            label_val = None
        rows.append(
            CohortRow(
                case_id=sid,
                patient_id=pid,
                site_id=(site_ids[i] if site_ids is not None else None),
                label=label_val,
                metadata=metadata,
            )
        )
    audit_meta: dict[str, Any] = {
        "n_metadata_columns_total": len(sorted_names),
        "n_metadata_columns_included": len(included_names),
        "metadata_columns": list(included_names),
        "metadata_columns_truncated": len(sorted_names) > _COHORT_AUDIT_MAX_METADATA_COLUMNS,
    }
    return rows, audit_meta


def _resolve_site_ids(
    site_ids: Sequence[str | None] | None,
) -> tuple[list[str] | None, str | None, str | None]:
    """Return complete site labels plus skip reason metadata when unusable."""
    if site_ids is None:
        return None, "no_site_col", "site_col was not supplied"
    missing = sum(1 for site in site_ids if site is None or not str(site).strip())
    if missing > 0:
        return None, "missing_site_values", f"site_col has {missing} row(s) with missing values"
    distinct = sorted({str(site).strip() for site in site_ids})
    if len(distinct) < 2:
        return (
            None,
            "insufficient_sites",
            f"site_col provides {len(distinct)} distinct site(s); at least 2 are required",
        )
    return [str(site).strip() for site in site_ids], None, None


def _skip_track_b_finding(findings: list[Finding], *, code: str, message: str) -> None:
    """Append an explicit info finding when a Track B analysis is skipped."""
    findings.append(Finding(code=code, severity="info", message=message))


def _compute_track_b_survival_payloads(
    *,
    sample_ids: Sequence[str],
    patient_ids: Sequence[str],
    times: NDArray[np.float64],
    events: NDArray[np.int64],
    scores: NDArray[np.float64] | None,
    site_ids: Sequence[str | None] | None,
    survival_horizon: float | None,
) -> tuple[
    dict[str, Any] | None,
    dict[str, Any] | None,
    dict[str, Any] | None,
    dict[str, Any],
    list[Finding],
]:
    """Compute read-only multi-site survival, survival DCA, and leave-site-out recalibration."""
    n_samples = int(times.shape[0])
    skip_findings: list[Finding] = []
    horizon: float | None
    horizon_source: str | None
    if survival_horizon is not None:
        horizon = float(survival_horizon)
        horizon_source = "explicit"
    else:
        median_time = float(np.median(times))
        if math.isfinite(median_time) and median_time > 0.0:
            horizon = median_time
            horizon_source = "median_followup_default"
        else:
            horizon = None
            horizon_source = None
    horizon_info: dict[str, Any] = {"horizon_time": horizon, "horizon_source": horizon_source}
    if horizon is None:
        for prefix, label in (
            ("site_survival", "Multi-site survival evaluation"),
            ("survival_dca", "Survival decision curve analysis"),
            ("survival_recalibration", "Leave-site-out survival recalibration"),
        ):
            _skip_track_b_finding(
                skip_findings,
                code=f"{prefix}_skipped_invalid_horizon",
                message=(
                    f"{label} skipped because the default median follow-up time is not "
                    "positive; supply an explicit positive survival_horizon."
                ),
            )
        return None, None, None, horizon_info, skip_findings

    scores_arr = None if scores is None else np.asarray(scores, dtype=np.float64)
    in_unit = bool(
        scores_arr is not None
        and bool(np.all(np.isfinite(scores_arr)))
        and bool(np.all((scores_arr >= 0.0) & (scores_arr <= 1.0)))
    )
    resolved_sites, site_reason_code, site_reason_text = _resolve_site_ids(site_ids)

    # 1. Strictly out-of-sample leave-site-out recalibration.
    survival_recalibration: dict[str, Any] | None = None
    recalibrated_survival: NDArray[np.float64] | None = None
    if resolved_sites is None:
        reason_code = site_reason_code or "missing_site_values"
        reason_text = site_reason_text or "site metadata is unavailable"
        _skip_track_b_finding(
            skip_findings,
            code=f"survival_recalibration_skipped_{reason_code}",
            message=f"Leave-site-out survival recalibration skipped because {reason_text}.",
        )
    elif scores_arr is None:
        _skip_track_b_finding(
            skip_findings,
            code="survival_recalibration_skipped_missing_scores",
            message=(
                "Leave-site-out survival recalibration skipped because risk scores are "
                "required (supply score_col)."
            ),
        )
    else:
        splitting = False
        try:
            records = tuple(
                CaseRecord(
                    case_id=sample_ids[i],
                    patient_id=patient_ids[i],
                    site_id=resolved_sites[i],
                )
                for i in range(n_samples)
            )
            splitting = True
            lso_plan = leave_site_out_splits(records)
            splitting = False
            index_by_case_id = {sid: i for i, sid in enumerate(sample_ids)}
            s_cal_all = np.full(n_samples, np.nan, dtype=np.float64)
            fold_payloads: list[dict[str, Any]] = []
            fold_findings: list[Finding] = []
            for fold in lso_plan.folds:
                train_idx = np.asarray(
                    [index_by_case_id[rec.case_id] for rec in fold.train], dtype=np.int64
                )
                test_idx = np.asarray(
                    [index_by_case_id[rec.case_id] for rec in fold.test], dtype=np.int64
                )
                recalibrator = fit_survival_recalibrator(
                    times[train_idx],
                    events[train_idx],
                    scores_arr[train_idx],
                    horizon_time=horizon,
                    method="slope_intercept",
                )
                s_cal_test = apply_survival_recalibrator(recalibrator, scores_arr[test_idx])
                s_cal_all[test_idx] = s_cal_test
                held_out_cal = evaluate_horizon_survival_calibration(
                    times[test_idx],
                    events[test_idx],
                    s_cal_test,
                    horizon_time=horizon,
                )
                raw_cal = (
                    evaluate_horizon_survival_calibration(
                        times[test_idx],
                        events[test_idx],
                        1.0 - scores_arr[test_idx],
                        horizon_time=horizon,
                    )
                    if in_unit
                    else None
                )
                fold_payloads.append(
                    {
                        "fold_id": fold.fold_id,
                        "held_out_site": fold.held_out_site,
                        "n_train": len(fold.train),
                        "n_test": len(fold.test),
                        "train_sites": sorted(
                            {str(rec.site_id) for rec in fold.train if rec.site_id is not None}
                        ),
                        "recalibrator": recalibrator.to_dict(),
                        "calibration": held_out_cal.to_dict(),
                        "raw_calibration": raw_cal.to_dict() if raw_cal is not None else None,
                    }
                )
                fold_findings.extend(held_out_cal.findings)
                if raw_cal is not None:
                    fold_findings.extend(raw_cal.findings)
            if not bool(np.all(np.isfinite(s_cal_all))):
                raise InputError(
                    "Leave-site-out folds did not cover every row with an out-of-sample prediction."
                )
            pooled_recal = evaluate_horizon_survival_calibration(
                times, events, s_cal_all, horizon_time=horizon
            )
            pooled_raw = (
                evaluate_horizon_survival_calibration(
                    times, events, 1.0 - scores_arr, horizon_time=horizon
                )
                if in_unit
                else None
            )
            unique_findings: list[Finding] = []
            seen_finding_keys: set[tuple[str, str]] = set()
            all_fold_findings: list[Finding] = [*fold_findings, *pooled_recal.findings]
            if pooled_raw is not None:
                all_fold_findings.extend(pooled_raw.findings)
            for finding in all_fold_findings:
                finding_key = (finding.code, finding.message)
                if finding_key not in seen_finding_keys:
                    seen_finding_keys.add(finding_key)
                    unique_findings.append(finding)
            survival_recalibration = {
                "evaluation_mode": "leave_site_out_oof",
                "method": "slope_intercept",
                "horizon_time": horizon,
                "horizon_source": horizon_source,
                "n_sites": len(fold_payloads),
                "n_samples": n_samples,
                "n_events": int(np.count_nonzero(events == 1)),
                "folds": fold_payloads,
                "recalibrated_calibration": pooled_recal.to_dict(),
                "raw_calibration": pooled_raw.to_dict() if pooled_raw is not None else None,
                "findings": [finding.to_dict() for finding in unique_findings],
            }
            recalibrated_survival = s_cal_all
        except PyNumbraError as exc:
            survival_recalibration = None
            recalibrated_survival = None
            if splitting and isinstance(exc, ContractViolationError):
                _skip_track_b_finding(
                    skip_findings,
                    code="survival_recalibration_skipped_patient_site_leakage",
                    message=(
                        "Leave-site-out survival recalibration skipped because patient IDs "
                        f"must not span multiple sites: {exc}"
                    ),
                )
            else:
                _skip_track_b_finding(
                    skip_findings,
                    code="survival_recalibration_skipped_fold_fit_failed",
                    message=(
                        "Leave-site-out survival recalibration skipped because a fold could not "
                        f"be fit out of sample: {exc}"
                    ),
                )

    # 2. Multi-site survival evaluation.
    site_survival: dict[str, Any] | None = None
    if resolved_sites is None:
        reason_code = site_reason_code or "missing_site_values"
        reason_text = site_reason_text or "site metadata is unavailable"
        _skip_track_b_finding(
            skip_findings,
            code=f"site_survival_skipped_{reason_code}",
            message=f"Multi-site survival evaluation skipped because {reason_text}.",
        )
    elif scores_arr is None:
        _skip_track_b_finding(
            skip_findings,
            code="site_survival_skipped_missing_scores",
            message=(
                "Multi-site survival evaluation skipped because finite risk scores are "
                "required (supply score_col)."
            ),
        )
    else:
        try:
            site_result = evaluate_site_survival(
                times,
                events,
                scores_arr,
                resolved_sites,
                patient_ids=tuple(patient_ids),
                predicted_survival=recalibrated_survival,
                horizon_time=horizon,
                n_bootstrap=_SITE_SURVIVAL_N_BOOTSTRAP,
                seed=_SITE_SURVIVAL_SEED,
            )
            site_survival = {
                **site_result.to_dict(),
                "horizon_source": horizon_source,
                "n_bootstrap": _SITE_SURVIVAL_N_BOOTSTRAP,
                "seed": _SITE_SURVIVAL_SEED,
                "predicted_survival_source": (
                    "lso_recalibrated_out_of_sample" if recalibrated_survival is not None else None
                ),
            }
        except PyNumbraError as exc:
            site_survival = None
            _skip_track_b_finding(
                skip_findings,
                code="site_survival_skipped_insufficient_data",
                message=f"Multi-site survival evaluation skipped: {exc}",
            )

    # 3. Vickers survival decision curve analysis.
    survival_dca: dict[str, Any] | None = None
    if scores_arr is None:
        _skip_track_b_finding(
            skip_findings,
            code="survival_dca_skipped_missing_scores",
            message=(
                "Survival decision curve analysis skipped because risk scores are required "
                "unless out-of-sample recalibrated probabilities exist (supply score_col)."
            ),
        )
    else:
        dca_event_risk: NDArray[np.float64] | None
        risk_source = ""
        if in_unit:
            dca_event_risk = scores_arr
            risk_source = "score_col_probability"
        elif recalibrated_survival is not None:
            dca_event_risk = 1.0 - recalibrated_survival
            risk_source = "lso_recalibrated_event_risk"
        else:
            dca_event_risk = None
            _skip_track_b_finding(
                skip_findings,
                code="survival_dca_skipped_scores_out_of_unit_interval",
                message=(
                    "Survival decision curve analysis skipped because score_col values lie "
                    "outside [0, 1] and no out-of-sample recalibrated event risk is "
                    "available."
                ),
            )
        if dca_event_risk is not None:
            try:
                dca_result = survival_decision_curve_analysis(
                    times,
                    events,
                    dca_event_risk,
                    horizon_time=horizon,
                )
                survival_dca = {
                    **dca_result.to_dict(),
                    "horizon_source": horizon_source,
                    "risk_source": risk_source,
                }
            except PyNumbraError as exc:
                survival_dca = None
                _skip_track_b_finding(
                    skip_findings,
                    code="survival_dca_skipped_insufficient_data",
                    message=f"Survival decision curve analysis skipped: {exc}",
                )
    return site_survival, survival_dca, survival_recalibration, horizon_info, skip_findings


def _build_tabular_rows_preview(
    tables: Sequence[FeatureTable],
    *,
    sample_ids: Sequence[str],
    patient_ids: Sequence[str],
    event_times: NDArray[np.float64] | None,
    event_observed: NDArray[np.int64] | None,
    labels: NDArray[np.int64] | None,
    scores: NDArray[np.float64] | None,
    subgroups: Sequence[str | None] | None,
    max_rows: int = _MAX_TABULAR_PREVIEW_ROWS,
) -> list[dict[str, Any]]:
    """Build pseudonymous per-sample missingness and outcome preview rows for Tab 4."""
    n_total_features = sum(t.n_features for t in tables)
    limit = min(len(sample_ids), max_rows)
    rows: list[dict[str, Any]] = []
    for i in range(limit):
        mod_missing: dict[str, int] = {}
        n_miss_total = 0
        for tbl in tables:
            n_m = int(np.count_nonzero(np.isnan(tbl.values[i, :])))
            mod_missing[tbl.modality] = n_m
            n_miss_total += n_m
        miss_frac = float(n_miss_total / n_total_features) if n_total_features > 0 else 0.0
        sg_raw = subgroups[i] if subgroups is not None else None
        sg_val = (
            sg_raw
            if (sg_raw is not None and str(sg_raw).strip())
            else (_MISSING_BUCKET_LABEL if subgroups is not None else None)
        )
        rows.append(
            {
                "case_id": sample_ids[i],
                "patient_id": patient_ids[i],
                "subgroup": sg_val,
                "event_time": float(event_times[i]) if event_times is not None else None,
                "event_observed": int(event_observed[i]) if event_observed is not None else None,
                "label": int(labels[i]) if labels is not None else None,
                "score": float(scores[i]) if scores is not None else None,
                "n_missing_features": n_miss_total,
                "n_total_features": n_total_features,
                "missing_fraction": miss_frac,
                "modality_missing": mod_missing,
            }
        )
    return rows


def _assemble_tabular_studio_session(
    path: Path,
    *,
    fmt: str = "auto",
    time_col: str | None = None,
    event_col: str | None = None,
    label_col: str | None = None,
    score_col: str | None = None,
    subgroup_col: str | None = None,
    site_col: str | None = None,
    patient_col: str | None = None,
    time_unit: str = "months",
    survival_horizon: float | None = None,
) -> StudioSession:
    """Load a cBioPortal JSON or CSV cohort into a tabular-only :class:`StudioSession`."""
    resolved_horizon = _validate_survival_horizon(survival_horizon)
    resolved_site_col: str | None = None
    if site_col is not None:
        if type(site_col) is not str or not site_col.strip():
            raise InputError("site_col must be a non-empty string or None.")
        resolved_site_col = site_col.strip()
    target = path.expanduser()
    if not target.exists() or not target.is_file():
        raise InputError(f"Tabular cohort file does not exist: {target.name}")

    norm_fmt = fmt.strip().lower()
    if norm_fmt == "auto":
        suffix = target.suffix.lower()
        if suffix == ".json":
            norm_fmt = "cbioportal"
        elif suffix == ".csv":
            norm_fmt = "csv"
        else:
            raise UnsupportedInputError(
                f"Cannot infer tabular format from extension {suffix!r}; "
                "specify 'cbioportal' or 'csv'."
            )
    elif norm_fmt not in {"cbioportal", "csv"}:
        raise InputError(f"Unsupported tabular format {fmt!r}; choose auto, cbioportal, or csv.")
    if norm_fmt != "csv" and resolved_site_col is not None:
        raise InputError("site_col is only supported for CSV cohorts.")

    source_sha256 = sha256_file(target)
    findings: list[Finding] = []
    km_res: KaplanMeierResult | None = None
    surv_res: SurvivalMetrics | None = None
    cls_res: ClassificationMetrics | None = None
    cls_curves: ClassificationCurves | None = None
    dca_res: DecisionCurveResult | None = None

    stratified_km_map: dict[str, Any] = {}
    survival_endpoints_map: dict[str, Any] = {}
    cohort_sample_ids: tuple[str, ...]
    cohort_patient_ids: tuple[str, ...]
    audit_profile: FeatureTable
    audit_labels: NDArray[np.int64] | None
    audit_event_observed: NDArray[np.int64] | None
    track_b_times: NDArray[np.float64] | None = None
    track_b_events: NDArray[np.int64] | None = None
    track_b_scores: NDArray[np.float64] | None = None
    track_b_site_ids: tuple[str | None, ...] | None = None

    if norm_fmt == "cbioportal":
        from pynumbra.studio.session import (
            _summarize_km_at_risk,  # pyright: ignore[reportPrivateUsage]  # shared binned KM summary helper
        )

        cb_cohort = load_cbioportal_study_json(target)
        findings.extend(cb_cohort.findings)
        tables = (cb_cohort.clinical, cb_cohort.mutations, cb_cohort.transcriptomics)
        cohort_sample_ids = cb_cohort.sample_ids
        cohort_patient_ids = cb_cohort.patient_ids
        audit_profile = cb_cohort.clinical
        audit_labels = None
        audit_event_observed = cb_cohort.event_observed
        track_b_times = cb_cohort.event_times_months
        track_b_events = cb_cohort.event_observed
        track_b_scores = None
        track_b_site_ids = None
        modalities = [_summarize_feature_table(t) for t in tables]
        n_samples = len(cb_cohort.sample_ids)
        n_patients = len(set(cb_cohort.patient_ids))
        n_events = int(np.count_nonzero(cb_cohort.event_observed == 1))
        n_censored = int(np.count_nonzero(cb_cohort.event_observed == 0))
        km_res = compute_kaplan_meier(
            cb_cohort.event_times_months,
            cb_cohort.event_observed,
            time_unit="months",
            ci_level=0.95,
        )
        os_km_dict = km_res.to_dict()
        findings.extend(km_res.findings)
        stratified_km_map = _build_cbioportal_stratified_km(cb_cohort, time_unit="months")
        survival_endpoints_map["OS"] = {
            "label": "Overall Survival (OS)",
            "time_unit": "months",
            "n_samples": n_samples,
            "n_events": n_events,
            "n_censored": n_censored,
            "kaplan_meier": os_km_dict,
            "kaplan_meier_at_risk_summary": _summarize_km_at_risk(os_km_dict),
            "stratified_km": stratified_km_map,
        }
        # Optional DFS endpoint when present in the cBioPortal JSON bundle.
        try:
            dfs_cohort = load_cbioportal_study_json(
                target,
                survival_time_attr="DFS_MONTHS",
                survival_status_attr="DFS_STATUS",
            )
            dfs_km = compute_kaplan_meier(
                dfs_cohort.event_times_months,
                dfs_cohort.event_observed,
                time_unit="months",
                ci_level=0.95,
            )
            dfs_km_dict = dfs_km.to_dict()
            survival_endpoints_map["DFS"] = {
                "label": "Disease-Free Survival (DFS)",
                "time_unit": "months",
                "n_samples": len(dfs_cohort.sample_ids),
                "n_events": int(np.count_nonzero(dfs_cohort.event_observed == 1)),
                "n_censored": int(np.count_nonzero(dfs_cohort.event_observed == 0)),
                "kaplan_meier": dfs_km_dict,
                "kaplan_meier_at_risk_summary": _summarize_km_at_risk(dfs_km_dict),
                "stratified_km": _build_cbioportal_stratified_km(dfs_cohort, time_unit="months"),
            }
        except InputError:
            pass
        primary_sg_col, sg_dists = _cbioportal_subgroup_distributions(cb_cohort.clinical)
        primary_sg_values: list[str | None] | None = None
        if primary_sg_col is not None:
            p_idx = cb_cohort.clinical.feature_names.index(primary_sg_col)
            lmap = _CBIO_SUBGROUP_LABEL_MAPS[primary_sg_col]
            primary_sg_values = [
                None if np.isnan(float(v)) else lmap.get(round(float(v)), str(float(v)))
                for v in cb_cohort.clinical.values[:, p_idx]
            ]
        rows_preview = _build_tabular_rows_preview(
            tables,
            sample_ids=cb_cohort.sample_ids,
            patient_ids=cb_cohort.patient_ids,
            event_times=cb_cohort.event_times_months,
            event_observed=cb_cohort.event_observed,
            labels=None,
            scores=None,
            subgroups=primary_sg_values,
        )
        cohort_name = cb_cohort.study_id
        resolved_time_unit: str | None = "months"
        has_survival = True
        has_labels = False
        has_scores = False
        lineage_list = [s.to_dict() for s in cb_cohort.clinical.lineage]
        title = f"PyNumbra Studio — {cohort_name} (cBioPortal Multi-Omic)"
        manifest_params: dict[str, Any] = {
            "format": "cbioportal",
            "cohort_name": cohort_name,
            "n_samples": n_samples,
            "time_unit": "months",
        }
    else:
        csv_cohort = load_cohort_csv(
            target,
            time_col=time_col,
            event_col=event_col,
            label_col=label_col,
            score_col=score_col,
            subgroup_col=subgroup_col,
            site_col=resolved_site_col,
            patient_col=patient_col,
            time_unit=time_unit,
        )
        tables = (csv_cohort.features,)
        cohort_sample_ids = csv_cohort.sample_ids
        cohort_patient_ids = csv_cohort.patient_ids
        audit_profile = csv_cohort.features
        audit_labels = csv_cohort.labels
        audit_event_observed = csv_cohort.event_observed
        track_b_times = csv_cohort.event_times
        track_b_events = csv_cohort.event_observed
        track_b_scores = csv_cohort.scores
        track_b_site_ids = csv_cohort.site_ids
        modalities = [_summarize_feature_table(csv_cohort.features)]
        n_samples = len(csv_cohort.sample_ids)
        n_patients = len(set(csv_cohort.patient_ids))
        has_survival = csv_cohort.event_times is not None and csv_cohort.event_observed is not None
        has_labels = csv_cohort.labels is not None
        has_scores = csv_cohort.scores is not None
        resolved_time_unit = csv_cohort.time_unit if has_survival else None
        n_events = (
            int(np.count_nonzero(csv_cohort.event_observed == 1))
            if csv_cohort.event_observed is not None
            else None
        )
        n_censored = (
            int(np.count_nonzero(csv_cohort.event_observed == 0))
            if csv_cohort.event_observed is not None
            else None
        )
        if csv_cohort.event_times is not None and csv_cohort.event_observed is not None:
            km_res = compute_kaplan_meier(
                csv_cohort.event_times,
                csv_cohort.event_observed,
                time_unit=csv_cohort.time_unit or time_unit,
                ci_level=0.95,
            )
            findings.extend(km_res.findings)
            if csv_cohort.scores is not None:
                surv_res = evaluate_survival(
                    csv_cohort.event_times,
                    csv_cohort.event_observed,
                    csv_cohort.scores,
                )
                findings.extend(surv_res.findings)
        if csv_cohort.labels is not None and csv_cohort.scores is not None:
            cls_res = evaluate_classification(
                csv_cohort.labels,
                csv_cohort.scores,
                threshold=0.5,
                probabilities_calibrated=False,
            )
            cls_curves = compute_classification_curves(
                csv_cohort.labels,
                csv_cohort.scores,
                threshold=0.5,
            )
            findings.extend(cls_res.findings)
            in_unit = bool(np.all((csv_cohort.scores >= 0.0) & (csv_cohort.scores <= 1.0)))
            both_classes = bool(np.any(csv_cohort.labels == 0) and np.any(csv_cohort.labels == 1))
            if in_unit and both_classes:
                dca_res = decision_curve_analysis(csv_cohort.labels, csv_cohort.scores)
                findings.extend(dca_res.findings)
            elif not in_unit:
                findings.append(
                    Finding(
                        code="dca_skipped_scores_out_of_unit_interval",
                        severity="info",
                        message=(
                            "Skipped Decision Curve Analysis because score_col values lie "
                            "outside [0, 1] (raw scores are not calibrated probabilities)."
                        ),
                    )
                )

        sg_dists = {}
        primary_sg_col = None
        if csv_cohort.subgroups is not None:
            primary_sg_col = subgroup_col or "subgroup"
            sg_dists[primary_sg_col] = _subgroup_counts_from_values(csv_cohort.subgroups)
            if csv_cohort.event_times is not None and csv_cohort.event_observed is not None:
                csv_strat = _compute_stratified_km(
                    csv_cohort.event_times,
                    csv_cohort.event_observed,
                    csv_cohort.subgroups,
                    time_unit=csv_cohort.time_unit or time_unit,
                )
                if csv_strat is not None:
                    stratified_km_map[primary_sg_col] = csv_strat

        rows_preview = _build_tabular_rows_preview(
            tables,
            sample_ids=csv_cohort.sample_ids,
            patient_ids=csv_cohort.patient_ids,
            event_times=csv_cohort.event_times,
            event_observed=csv_cohort.event_observed,
            labels=csv_cohort.labels,
            scores=csv_cohort.scores,
            subgroups=csv_cohort.subgroups,
        )
        cohort_name = csv_cohort.cohort_name
        lineage_list = [s.to_dict() for s in csv_cohort.lineage]
        title = f"PyNumbra Studio — {cohort_name} (Tabular CSV)"
        manifest_params = {
            "format": "csv",
            "cohort_name": cohort_name,
            "n_samples": n_samples,
            "time_col": time_col,
            "event_col": event_col,
            "label_col": label_col,
            "score_col": score_col,
            "subgroup_col": subgroup_col,
            "time_unit": resolved_time_unit,
        }

    audit_rows, audit_meta = _build_cohort_audit_rows(
        audit_profile,
        sample_ids=cohort_sample_ids,
        patient_ids=cohort_patient_ids,
        site_ids=track_b_site_ids,
        labels=audit_labels,
        event_observed=audit_event_observed,
    )
    cohort_audit_result = audit_cohort_integrity(audit_rows)
    if audit_meta["metadata_columns_truncated"]:
        findings.append(
            Finding(
                code="cohort_audit_metadata_truncated",
                severity="info",
                message=(
                    "Cohort audit metadata was capped at "
                    f"{_COHORT_AUDIT_MAX_METADATA_COLUMNS} of "
                    f"{audit_meta['n_metadata_columns_total']} sorted feature columns; "
                    "remaining columns are excluded from cohort_audit."
                ),
            )
        )

    horizon_info: dict[str, Any] = {"horizon_time": None, "horizon_source": None}
    site_survival_payload: dict[str, Any] | None = None
    survival_dca_payload: dict[str, Any] | None = None
    survival_recalibration_payload: dict[str, Any] | None = None
    if has_survival and track_b_times is not None and track_b_events is not None:
        (
            site_survival_payload,
            survival_dca_payload,
            survival_recalibration_payload,
            horizon_info,
            track_b_findings,
        ) = _compute_track_b_survival_payloads(
            sample_ids=cohort_sample_ids,
            patient_ids=cohort_patient_ids,
            times=track_b_times,
            events=track_b_events,
            scores=track_b_scores,
            site_ids=track_b_site_ids,
            survival_horizon=resolved_horizon,
        )
        findings.extend(track_b_findings)

    n_features_total = sum(int(m["n_features"]) for m in modalities)
    tabular_payload: dict[str, Any] = {
        "format": norm_fmt,
        "cohort_name": cohort_name,
        "n_samples": n_samples,
        "n_patients": n_patients,
        "n_features_total": n_features_total,
        "has_survival": has_survival,
        "time_unit": resolved_time_unit,
        "n_events": n_events,
        "n_censored": n_censored,
        "has_labels": has_labels,
        "has_scores": has_scores,
        "source_sha256": source_sha256,
        "modalities": modalities,
        "subgroup_column": primary_sg_col,
        "subgroup_counts": sg_dists.get(primary_sg_col, {}) if primary_sg_col else {},
        "subgroup_distributions": sg_dists,
        "rows_truncated": n_samples > len(rows_preview),
        "n_rows_shown": len(rows_preview),
        "rows": rows_preview,
        "lineage": lineage_list,
        "cohort_audit": cohort_audit_result.to_dict(),
        "cohort_audit_meta": audit_meta,
        "survival_horizon": horizon_info["horizon_time"],
        "horizon_source": horizon_info["horizon_source"],
        "findings": [f.to_dict() for f in findings],
    }
    manifest_params["site_col"] = resolved_site_col
    manifest_params["survival_horizon"] = resolved_horizon
    run_m = build_run_manifest(
        run_id=f"studio_tabular_{source_sha256[:8]}",
        workflow="studio.tabular_load",
        status="completed",
        input_digests={"source_file_sha256": source_sha256},
        parameters=manifest_params,
        outputs={
            "n_patients": n_patients,
            "n_events": n_events,
            "n_censored": n_censored,
            "n_modalities": len(modalities),
            "n_features_total": n_features_total,
            "has_kaplan_meier": km_res is not None,
            "has_survival_c_index": surv_res is not None,
            "has_classification": cls_res is not None,
            "has_decision_curve": dca_res is not None,
            "has_cohort_audit": True,
            "has_site_survival": site_survival_payload is not None,
            "has_survival_dca": survival_dca_payload is not None,
            "has_survival_recalibration": survival_recalibration_payload is not None,
        },
        findings=tuple(findings),
    )
    return StudioSession(
        title=title,
        cases={},
        tabular_cohort=tabular_payload,
        kaplan_meier=km_res,
        survival=surv_res,
        classification=cls_res,
        classification_curves=cls_curves,
        decision_curve=dca_res,
        manifests=(run_m,),
        is_synthetic_demo=False,
        stratified_km=stratified_km_map,
        survival_endpoints=survival_endpoints_map,
        site_survival=site_survival_payload,
        survival_dca=survival_dca_payload,
        survival_recalibration=survival_recalibration_payload,
    )


def _load_tabular_for_studio(
    path: str,
    *,
    fmt: str = "auto",
    time_col: str | None = None,
    event_col: str | None = None,
    label_col: str | None = None,
    score_col: str | None = None,
    subgroup_col: str | None = None,
    site_col: str | None = None,
    patient_col: str | None = None,
    time_unit: str = "months",
    survival_horizon: float | None = None,
) -> StudioSession:
    return _assemble_tabular_studio_session(
        Path(path),
        fmt=fmt,
        time_col=time_col,
        event_col=event_col,
        label_col=label_col,
        score_col=score_col,
        subgroup_col=subgroup_col,
        site_col=site_col,
        patient_col=patient_col,
        time_unit=time_unit,
        survival_horizon=survival_horizon,
    )


def _handle_studio(args: argparse.Namespace) -> int:
    if args.dicom_dir is not None:
        session = _build_dicom_studio_session(args)
        preset_key = "dicom_study"
    elif args.cbioportal is not None:
        session = _assemble_tabular_studio_session(
            args.cbioportal,
            fmt="cbioportal",
            time_unit=str(args.time_unit),
            site_col=args.site_col,
            survival_horizon=args.survival_horizon,
        )
        preset_key = "tabular_cohort"
    elif args.cohort_csv is not None:
        session = _assemble_tabular_studio_session(
            args.cohort_csv,
            fmt="csv",
            time_col=args.time_col,
            event_col=args.event_col,
            label_col=args.label_col,
            score_col=args.score_col,
            subgroup_col=args.subgroup_col,
            site_col=args.site_col,
            patient_col=args.patient_col,
            time_unit=str(args.time_unit),
            survival_horizon=args.survival_horizon,
        )
        preset_key = "tabular_cohort"
    elif args.session is not None:
        session = StudioSession.load(args.session)
        preset_key = "saved_session"
    else:
        session = build_demo_session()
        preset_key = "rt_demo"
    if args.export_demo is not None:
        out_dir = session.save(args.export_demo)
        print(f"Exported PyNumbra Studio session to {out_dir}")
        return 0
    workspace = StudioWorkspace(
        session,
        preset_key=preset_key,
        dicom_scanner=_scan_dicom_for_studio,
        dicom_loader=_load_dicom_for_studio,
        slicer_exporter=_export_case_for_slicer_from_studio,
        tabular_loader=_load_tabular_for_studio,
    )
    serve_studio(
        workspace,
        host=args.host,
        port=args.port,
        open_browser=bool(args.open_browser),
    )
    return 0


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    """Read a JSON object from ``path`` without leaking raw paths into reports."""
    if not path.exists():
        raise InputError(f"Input JSON file for {label} does not exist.")
    if path.is_dir():
        raise InputError(f"Input JSON path for {label} is a directory.")
    try:
        raw_text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise InputError(f"Input file for {label} is not valid UTF-8 text.") from exc
    except OSError as exc:
        detail = exc.strerror or type(exc).__name__
        raise InputError(f"Could not read JSON file for {label}: {detail}.") from exc
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise InputError(f"Invalid JSON in input for {label}: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise InputError(f"Input JSON for {label} must be a JSON object.")
    return cast(dict[str, Any], payload)


def _render_report_figures(
    figures_dir: Path,
    report: AuditReport,
    ctx: dict[str, Any],
) -> dict[str, Path]:
    """Render journal-ready publication figures for sections present in ``report``."""
    from pynumbra.artifacts.privacy_gate import audit_export_privacy
    from pynumbra.viz.publication import (
        plot_calibration_publication,
        plot_decision_curve_publication,
        plot_risk_coverage_publication,
        plot_signal_audit_dotplot,
    )

    formats = tuple(ctx.get("figure_formats", ("svg", "pdf", "png")))
    preset = str(ctx.get("journal_preset", "single_column"))
    small_cell_k = int(ctx.get("small_cell_k", 5))
    raw_privacy_cfg = ctx.get("privacy_config")
    privacy_cfg = raw_privacy_cfg if isinstance(raw_privacy_cfg, PrivacyGateConfig) else None

    def _privacy_checker(texts: Sequence[str]) -> None:
        audit_export_privacy(
            strings=texts,
            config=privacy_cfg,
            strict=privacy_cfg.strict if privacy_cfg is not None else True,
        )

    written: dict[str, Path] = {}

    if "calibration" in report.sections:
        plot_calibration_publication(
            report.sections["calibration"],
            preset=preset,
            small_cell_k=small_cell_k,
            privacy_checker=_privacy_checker,
            output_dir=figures_dir,
            name="calibration",
            formats=formats,
            overwrite=True,
        )
        for fmt in formats:
            written[f"calibration.{fmt}"] = figures_dir / f"calibration.{fmt}"
    if "survival_calibration" in report.sections:
        plot_calibration_publication(
            report.sections["survival_calibration"],
            preset=preset,
            small_cell_k=small_cell_k,
            privacy_checker=_privacy_checker,
            output_dir=figures_dir,
            name="survival_calibration",
            formats=formats,
            overwrite=True,
        )
        for fmt in formats:
            written[f"survival_calibration.{fmt}"] = figures_dir / f"survival_calibration.{fmt}"
    if "decision_curve" in report.sections:
        plot_decision_curve_publication(
            report.sections["decision_curve"],
            preset=preset,
            privacy_checker=_privacy_checker,
            output_dir=figures_dir,
            name="decision_curve",
            formats=formats,
            overwrite=True,
        )
        for fmt in formats:
            written[f"decision_curve.{fmt}"] = figures_dir / f"decision_curve.{fmt}"
    if "survival_decision_curve" in report.sections:
        plot_decision_curve_publication(
            report.sections["survival_decision_curve"],
            preset=preset,
            privacy_checker=_privacy_checker,
            output_dir=figures_dir,
            name="survival_decision_curve",
            formats=formats,
            overwrite=True,
        )
        for fmt in formats:
            written[f"survival_decision_curve.{fmt}"] = (
                figures_dir / f"survival_decision_curve.{fmt}"
            )
    if "signal_audit" in report.sections and report.sections["signal_audit"].get("feature_reports"):
        plot_signal_audit_dotplot(
            report.sections["signal_audit"],
            preset=preset,
            privacy_checker=_privacy_checker,
            output_dir=figures_dir,
            name="signal_audit",
            formats=formats,
            overwrite=True,
        )
        for fmt in formats:
            written[f"signal_audit.{fmt}"] = figures_dir / f"signal_audit.{fmt}"
    if "risk_coverage" in report.sections:
        plot_risk_coverage_publication(
            report.sections["risk_coverage"],
            preset=preset,
            privacy_checker=_privacy_checker,
            output_dir=figures_dir,
            name="risk_coverage",
            formats=formats,
            overwrite=True,
        )
        for fmt in formats:
            written[f"risk_coverage.{fmt}"] = figures_dir / f"risk_coverage.{fmt}"
    return written


def _parse_csv_formats(raw: str) -> tuple[str, ...]:
    items = tuple(part.strip().lower() for part in raw.split(",") if part.strip())
    if not items:
        raise InputError("Format list must contain at least one comma-separated format.")
    return items


def _handle_report(args: argparse.Namespace) -> int:
    manifests = [
        _load_json_object(manifest_path, f"--manifest[{idx}]")
        for idx, manifest_path in enumerate(cast(list[Path], args.manifest))
    ]

    def _opt(attr: str, flag: str) -> dict[str, Any] | None:
        path = cast(Path | None, getattr(args, attr))
        return _load_json_object(path, flag) if path is not None else None

    report = build_audit_report(
        report_id=str(args.report_id),
        title=str(args.title),
        task_type=str(args.task_type),
        run_manifests=manifests,
        cohort_audit=_opt("cohort_audit", "--cohort-audit"),
        signal_audit=_opt("signal_audit", "--signal-audit"),
        external_validation=_opt("external_validation", "--external-validation"),
        site_classification=_opt("site_classification", "--site-classification"),
        site_survival=_opt("site_survival", "--site-survival"),
        calibration=_opt("calibration", "--calibration"),
        survival_calibration=_opt("survival_calibration", "--survival-calibration"),
        recalibration=_opt("recalibration", "--recalibration"),
        decision_curve=_opt("decision_curve", "--decision-curve"),
        survival_decision_curve=_opt("survival_decision_curve", "--survival-decision-curve"),
        perturbation_stability=_opt("perturbation_stability", "--perturbation-stability"),
        decision_flip_audit=_opt("decision_flip_audit", "--decision-flip-audit"),
        attribution_sanity=_opt("attribution_sanity", "--attribution-sanity"),
    )

    wrote_any = False
    if args.json_out is not None:
        write_audit_report_json(report, args.json_out, overwrite=bool(args.overwrite))
        wrote_any = True
    if args.markdown is not None:
        write_audit_report_markdown(report, args.markdown, overwrite=bool(args.overwrite))
        wrote_any = True
    if args.csv_dir is not None:
        write_audit_report_csv_dir(report, args.csv_dir, overwrite=bool(args.overwrite))
        wrote_any = True
    if args.publish_bundle is not None:
        small_cell_k = int(args.small_cell_k)
        table_formats = _parse_csv_formats(str(args.table_formats))
        figure_formats = _parse_csv_formats(str(args.figure_formats))
        privacy_cfg = PrivacyGateConfig(small_cell_k=small_cell_k, strict=True)
        publish_audit_bundle(
            report,
            args.publish_bundle,
            table_formats=table_formats,
            figure_formats=figure_formats,
            journal_preset=str(args.journal_preset),
            small_cell_k=small_cell_k,
            skip_figures=bool(args.skip_figures),
            figure_renderer=_render_report_figures,
            privacy_config=privacy_cfg,
            deid_receipt=args.deid_receipt,
            overwrite=bool(args.overwrite),
        )
        wrote_any = True

    if not wrote_any:
        sys.stdout.write(report.to_json())
    return 0


def _parse_optional_col_list(raw: str) -> tuple[str, ...]:
    if not raw.strip():
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _handle_deid(args: argparse.Namespace) -> int:
    if args.dicom_in is None and args.csv_in is None:
        raise InputError("pynumbra deid requires at least one of --dicom-in or --csv-in.")

    if not args.no_vault and args.vault_out is None:
        raise InputError(
            "Explicit linkage vault choice required: pass --vault-out PATH or --no-vault "
            "(one-way irreversible mode)."
        )

    out_root = Path(args.out).resolve(strict=False)
    if out_root.exists():
        if not out_root.is_dir():
            raise InputError("Output destination exists and is not a directory.")
        if not args.overwrite:
            raise InputError("Output directory already exists (pass --overwrite).")

    input_boundaries: list[Path] = []
    if args.dicom_in is not None:
        input_boundaries.append(Path(args.dicom_in))
    if args.csv_in is not None:
        input_boundaries.append(Path(args.csv_in))

    # Reject --out equal to, inside, or an ancestor of any input path (prevents
    # overwrite=True from deleting raw source data during backup cleanup).
    for inp in input_boundaries:
        inp_res = inp.resolve(strict=False)
        if (
            out_root == inp_res
            or out_root.is_relative_to(inp_res)
            or inp_res.is_relative_to(out_root)
        ):
            raise ContractViolationError(
                "--out must be strictly separated from input paths "
                "(cannot be equal to, inside, or an ancestor of an input)."
            )

    q_dir: Path | None = None
    if args.quarantine_dir is not None:
        q_dir = Path(args.quarantine_dir).resolve(strict=False)
        if q_dir == out_root or q_dir.is_relative_to(out_root) or out_root.is_relative_to(q_dir):
            raise ContractViolationError(
                "--quarantine-dir must be strictly separated outside --out."
            )
        for inp in input_boundaries:
            inp_res = inp.resolve(strict=False)
            if inp_res.exists() and inp_res.is_file():
                if q_dir == inp_res or inp_res.is_relative_to(q_dir):
                    raise ContractViolationError(
                        "--quarantine-dir must be strictly separated from input files."
                    )
            elif q_dir == inp_res or q_dir.is_relative_to(inp_res) or inp_res.is_relative_to(q_dir):
                raise ContractViolationError(
                    "--quarantine-dir must be strictly separated outside input paths."
                )

    vault_target: Path | None = None
    passphrase: str | None = None
    if args.vault_out is not None:
        vault_target = validate_vault_path(
            args.vault_out,
            input_dirs=input_boundaries,
            output_dir=out_root,
            quarantine_dir=q_dir,
        )
        if vault_target.exists() and not args.overwrite:
            raise InputError("Linkage vault already exists (pass --overwrite).")
        if args.vault_format == "encrypted":
            env_name = str(args.vault_passphrase_env or "PYNUMBRA_VAULT_PASSPHRASE")
            passphrase = os.environ.get(env_name)
            if not passphrase or not passphrase.strip():
                raise InputError(
                    f"Encrypted vault passphrase not found in environment variable '{env_name}'. "
                    "Set it or use explicit opt-in --vault-format json / --no-vault."
                )
            # Fail fast before staging if optional cryptography is unavailable.
            import importlib

            try:
                importlib.import_module("cryptography.hazmat.primitives.ciphers.aead")
            except ModuleNotFoundError as exc:
                raise UnsupportedInputError(
                    "Encrypted linkage vault format requires optional 'cryptography' "
                    '(install with `pip install "pynumbra[deid]"`).'
                ) from exc

    policy = DeidPolicy(
        retain_modified_dates=bool(args.retain_modified_dates),
        retain_patient_characteristics=bool(args.retain_patient_characteristics),
        retain_device_identity=bool(args.retain_device_identity),
        retain_institution_identity=bool(args.retain_institution_identity),
        clean_descriptors=bool(args.clean_descriptors),
        pixel_phi_verified=bool(args.pixel_phi_verified),
    )
    registry = PseudonymRegistry(
        date_shift_min_days=policy.date_shift_min_days,
        date_shift_max_days=policy.date_shift_max_days,
        seed=args.seed,
    )

    out_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=".pynumbra_deid_", dir=out_root.parent))
    staged_vault_path: Path | None = None
    vault_backup_path: Path | None = None
    out_backup_path: Path | None = None
    out_committed = False
    vault_committed = False
    # Snapshot --quarantine-dir so files newly copied during this run can be removed
    # if any later step (tabular, vault, receipt, commit) fails.
    q_dir_existed = q_dir is not None and q_dir.exists()
    q_preexisting: frozenset[Path] = (
        frozenset(q_dir.iterdir()) if q_dir is not None and q_dir_existed else frozenset()
    )

    try:
        emitted_files: dict[str, str] = {}
        all_findings: list[Finding] = []
        extra_canaries: list[str] = []
        dicom_res: DicomDeidResult | None = None
        tabular_summaries: list[TabularDeidResult] = []

        if args.dicom_in is not None:
            dicom_out = staging_root / "dicom"
            dicom_res = deidentify_dicom_directory(
                args.dicom_in,
                dicom_out,
                registry=registry,
                policy=policy,
                quarantine_dir=q_dir,
                recursive=bool(args.recursive),
                overwrite=True,
            )
            for rel_name, digest in dicom_res.emitted_files.items():
                emitted_files[f"dicom/{rel_name}"] = digest
            all_findings.extend(dicom_res.findings)
            extra_canaries.extend(dicom_res.raw_canary_tokens)

        if args.csv_in is not None:
            tab_out_dir = staging_root / "tabular"
            tab_out_dir.mkdir(parents=True, exist_ok=True)
            tab_out_file = tab_out_dir / "table_01.csv"
            tab_cfg = TabularDeidConfig(
                patient_col=args.patient_col,
                id_cols=_parse_optional_col_list(str(args.id_cols)),
                date_cols=_parse_optional_col_list(str(args.date_cols)),
                age_col=args.age_col,
                zip_col=args.zip_col,
                drop_cols=_parse_optional_col_list(str(args.drop_cols)),
                free_text_cols=_parse_optional_col_list(str(args.free_text_cols)),
                allow_free_text_cols=_parse_optional_col_list(str(args.allow_free_text_cols)),
                date_mode=args.date_mode,
                index_date_col=args.index_date_col,
            )
            tab_res = deidentify_tabular_csv(
                args.csv_in,
                tab_out_file,
                registry=registry,
                config=tab_cfg,
                overwrite=True,
            )
            tabular_summaries.append(tab_res)
            emitted_files["tabular/table_01.csv"] = tab_res.sha256
            all_findings.extend(tab_res.findings)

        vault_mode: str = "none"
        vault_digest: str | None = None
        if vault_target is not None:
            vault_mode = str(args.vault_format)
            vault_target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_v = tempfile.mkstemp(
                dir=vault_target.parent,
                prefix=f".{vault_target.name}.",
                suffix=".tmp",
            )
            os.close(fd)
            staged_vault_path = Path(tmp_v)
            staged_vault_path.unlink(missing_ok=True)
            staged_vault_path, vault_digest, vault_findings = registry.save_vault(
                staged_vault_path,
                vault_format=args.vault_format,
                passphrase=passphrase,
                input_dirs=input_boundaries,
                output_dir=out_root,
                quarantine_dir=q_dir,
                overwrite=True,
            )
            all_findings.extend(vault_findings)

        receipt = build_deid_receipt(
            policy=policy,
            registry=registry,
            emitted_files=emitted_files,
            n_cases=dicom_res.n_cases if dicom_res is not None else 0,
            n_series=dicom_res.n_series if dicom_res is not None else 0,
            tags_stripped=dicom_res.tags_stripped if dicom_res is not None else 0,
            tags_remapped=dicom_res.tags_remapped if dicom_res is not None else 0,
            private_tags_stripped=(dicom_res.private_tags_stripped if dicom_res is not None else 0),
            overlay_groups_stripped=(
                dicom_res.overlay_groups_stripped if dicom_res is not None else 0
            ),
            curve_groups_stripped=(dicom_res.curve_groups_stripped if dicom_res is not None else 0),
            quarantined_items=dicom_res.quarantined_items if dicom_res is not None else (),
            tabular_summaries=tabular_summaries,
            vault_mode=cast(Any, vault_mode),
            vault_digest=vault_digest,
            findings=all_findings,
            extra_forbidden_terms=extra_canaries,
            patient_identity_removed=(
                dicom_res.patient_identity_removed if dicom_res is not None else None
            ),
        )
        write_deid_receipt(receipt, staging_root / "deid_receipt.json", overwrite=True)

        # Two-phase atomic commit: back up existing out_root & vault_target first,
        # commit both only after receipt verification succeeded, and roll back both
        # if either swap fails.
        if out_root.exists():
            out_backup_path = Path(
                tempfile.mkdtemp(prefix=f".{out_root.name}.bak.", dir=out_root.parent)
            )
            out_backup_path.rmdir()
            out_root.rename(out_backup_path)
        staging_root.rename(out_root)
        out_committed = True

        if vault_target is not None and staged_vault_path is not None:
            if vault_target.exists():
                fd_b, bak_v = tempfile.mkstemp(
                    dir=vault_target.parent,
                    prefix=f".{vault_target.name}.bak.",
                    suffix=".tmp",
                )
                os.close(fd_b)
                vault_backup_path = Path(bak_v)
                vault_backup_path.unlink(missing_ok=True)
                vault_target.rename(vault_backup_path)
            os.replace(staged_vault_path, vault_target)
            vault_committed = True

        if out_backup_path is not None and out_backup_path.exists():
            shutil.rmtree(out_backup_path, ignore_errors=True)
        if vault_backup_path is not None and vault_backup_path.exists():
            vault_backup_path.unlink(missing_ok=True)
    except Exception:
        if q_dir is not None and q_dir.is_dir():
            for q_item in q_dir.iterdir():
                if q_item not in q_preexisting and q_item.is_file():
                    q_item.unlink(missing_ok=True)
            if not q_dir_existed:
                with contextlib.suppress(OSError):
                    q_dir.rmdir()
        if staging_root.exists():
            shutil.rmtree(staging_root, ignore_errors=True)
        if staged_vault_path is not None and staged_vault_path.exists():
            staged_vault_path.unlink(missing_ok=True)
        if vault_committed and vault_target is not None:
            if vault_backup_path is not None and vault_backup_path.exists():
                os.replace(vault_backup_path, vault_target)
            else:
                vault_target.unlink(missing_ok=True)
        elif (
            vault_backup_path is not None
            and vault_backup_path.exists()
            and vault_target is not None
            and not vault_target.exists()
        ):
            vault_backup_path.rename(vault_target)
        if out_committed and out_root.exists():
            shutil.rmtree(out_root, ignore_errors=True)
        if out_backup_path is not None and out_backup_path.exists() and not out_root.exists():
            out_backup_path.rename(out_root)
        raise

    if args.json:
        sys.stdout.write(receipt.to_json())
    else:
        print(
            f"De-identification {receipt.status}: patients={receipt.n_patients}, "
            f"cases={receipt.n_cases}, series={receipt.n_series}, files={receipt.n_files}, "
            f"quarantined={len(receipt.quarantined_items)}, "
            f"(0012,0062)={receipt.patient_identity_removed}, vault_mode={receipt.vault_mode}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the PyNumbra command-line interface and return an integer exit status."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "discover":
            return _handle_discover(args)
        if args.command == "ct":
            if args.ct_command == "inspect":
                return _handle_ct_inspect(args)
            if args.ct_command == "phantom":
                return _handle_ct_phantom(args)
            if args.ct_command == "export-nifti":
                return _handle_ct_export_nifti(args)
        if args.command == "tcia" and args.tcia_command == "download":
            return _handle_tcia_download(args)
        if args.command == "rt":
            return _handle_rt_command(args)
        if args.command == "studio":
            return _handle_studio(args)
        if args.command == "report":
            return _handle_report(args)
        if args.command == "deid":
            return _handle_deid(args)
    except PyNumbraError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    return 2
