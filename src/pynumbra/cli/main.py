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
import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.artifacts.environment import package_version
from pynumbra.artifacts.hashing import sha256_file
from pynumbra.artifacts.manifest import CaseManifest, write_json_atomic, write_manifest
from pynumbra.artifacts.run_manifest import build_run_manifest
from pynumbra.core.dvh import compute_dvh
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import GeometryTolerance
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import SpatialImage
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import (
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
from pynumbra.evaluation.decision import DecisionCurveResult, decision_curve_analysis
from pynumbra.evaluation.survival import (
    KaplanMeierResult,
    SurvivalMetrics,
    compute_kaplan_meier,
    evaluate_survival,
)
from pynumbra.imaging.ct import CTSeries, build_case_manifest, load_ct_series
from pynumbra.imaging.datasets import load_cbioportal_study_json, load_cohort_csv
from pynumbra.imaging.dicom_discovery import discover_dicom_series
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
        help="Launch or export a read-only PyNumbra Studio research workbench session.",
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

    audit_p = subparsers.add_parser(
        "audit",
        help="Reproducible multi-site audits: signal, calibration, cohort integrity, and reports.",
    )
    audit_sub = audit_p.add_subparsers(dest="audit_command", required=True)

    sig_p = audit_sub.add_parser(
        "signal",
        help="Run label-conditioned ADR-0022 signal vs. site-shortcut audit with BH-FDR.",
    )
    sig_p.add_argument(
        "--demo",
        action="store_true",
        help="Run against a deterministic synthetic multi-site fixture.",
    )
    sig_p.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to pseudonymized cohort CSV file (alternative to --demo).",
    )
    sig_p.add_argument(
        "--site-col",
        type=str,
        default=None,
        help="CSV column containing site identifiers (>= 2 distinct sites required).",
    )
    sig_p.add_argument(
        "--label-col",
        type=str,
        default=None,
        help="CSV column containing binary outcome labels (0/1).",
    )
    sig_p.add_argument(
        "--patient-col",
        type=str,
        default=None,
        help="Optional CSV column for patient clustering (pseudonymized before output).",
    )
    sig_p.add_argument(
        "--feature-cols",
        type=str,
        default=None,
        help="Optional comma-separated numeric feature columns (defaults to remaining numeric).",
    )
    sig_p.add_argument(
        "--bootstrap",
        type=int,
        default=400,
        help="Paired bootstrap resamples per feature for delta-AUROC CIs/p-values (default: 400).",
    )
    sig_p.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    sig_p.add_argument("--out", type=Path, default=None, help="Optional output JSON path.")

    cal_p = audit_sub.add_parser(
        "calibration",
        help="Run ADR-0023 TRIPOD+AI calibration, recalibration, and selective abstention audit.",
    )
    cal_p.add_argument(
        "--demo",
        action="store_true",
        help="Run against a deterministic synthetic classification fixture.",
    )
    cal_p.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to pseudonymized prediction CSV file (alternative to --demo).",
    )
    cal_p.add_argument(
        "--label-col",
        type=str,
        default=None,
        help="CSV column containing binary outcome labels (0/1).",
    )
    cal_p.add_argument(
        "--prob-col",
        type=str,
        default=None,
        help="CSV column containing predicted probabilities in [0, 1].",
    )
    cal_p.add_argument(
        "--patient-col",
        type=str,
        default=None,
        help=(
            "Optional CSV column for patient-grouped recalibration splitting "
            "(prevents patient leakage across fit/eval; pseudonymized before output)."
        ),
    )
    cal_p.add_argument(
        "--fit-mask-col",
        type=str,
        default=None,
        help="Optional CSV column marking recalibration fit (1/fit) vs eval (0/eval) rows.",
    )
    cal_p.add_argument(
        "--n-bins",
        type=int,
        default=4,
        help="Number of reliability bins (default: 4).",
    )
    cal_p.add_argument(
        "--method",
        choices=("intercept", "platt", "temperature"),
        default="platt",
        help="Out-of-sample recalibration method (default: platt).",
    )
    cal_p.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    cal_p.add_argument("--out", type=Path, default=None, help="Optional output JSON path.")

    coh_p = audit_sub.add_parser(
        "cohort",
        help="Run pre-modeling cohort, ID-collapse, missingness, and label-discordance audit.",
    )
    coh_p.add_argument(
        "--demo",
        action="store_true",
        help="Run against a deterministic synthetic multi-site cohort fixture.",
    )
    coh_p.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to cohort CSV file (patient IDs are pseudonymized before output).",
    )
    coh_p.add_argument(
        "--patient-col",
        type=str,
        default=None,
        help="CSV column containing patient identifiers (required with --csv).",
    )
    coh_p.add_argument(
        "--site-col",
        type=str,
        default=None,
        help="Optional CSV column containing site identifiers.",
    )
    coh_p.add_argument(
        "--timepoint-col",
        type=str,
        default=None,
        help="Optional CSV column containing visit/timepoint identifiers.",
    )
    coh_p.add_argument(
        "--label-col",
        type=str,
        default=None,
        help="Optional CSV column containing binary outcome labels (0/1).",
    )
    coh_p.add_argument(
        "--feature-cols",
        type=str,
        default=None,
        help="Optional comma-separated feature columns (defaults to remaining non-ID columns).",
    )
    coh_p.add_argument(
        "--label-source-cols",
        type=str,
        default=None,
        help="Optional comma-separated binary label-source columns for discordance auditing.",
    )
    coh_p.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format (default: json).",
    )
    coh_p.add_argument("--out", type=Path, default=None, help="Optional output file path.")

    rep_p = audit_sub.add_parser(
        "report",
        help="Export deterministic TRIPOD+AI / CLAIM / FUTURE-AI AuditReport (JSON/MD/CSV).",
    )
    rep_p.add_argument(
        "--demo",
        action="store_true",
        help="Build a deterministic synthetic AuditReport demonstrating all checklists.",
    )
    rep_p.add_argument(
        "--cohort-csv",
        type=Path,
        default=None,
        help="Optional pseudonymized cohort CSV to audit (alternative to --demo).",
    )
    rep_p.add_argument(
        "--run-manifest",
        type=Path,
        action="append",
        default=[],
        help="Optional RunManifest JSON file(s) to link via SHA-256 digest (repeatable).",
    )
    rep_p.add_argument("--patient-col", type=str, default=None, help="Patient ID CSV column.")
    rep_p.add_argument("--site-col", type=str, default=None, help="Site ID CSV column.")
    rep_p.add_argument("--timepoint-col", type=str, default=None, help="Timepoint CSV column.")
    rep_p.add_argument("--label-col", type=str, default=None, help="Binary label CSV column.")
    rep_p.add_argument("--prob-col", type=str, default=None, help="Probability [0,1] CSV column.")
    rep_p.add_argument("--time-col", type=str, default=None, help="Survival time CSV column.")
    rep_p.add_argument("--event-col", type=str, default=None, help="Survival event CSV column.")
    rep_p.add_argument(
        "--survival-prob-cols",
        type=str,
        default=None,
        help=(
            "Optional comma-separated horizon-labeled survival probability columns "
            "formatted as 'tau:col,...' (e.g., '12:surv_12m,24:surv_24m')."
        ),
    )
    rep_p.add_argument(
        "--feature-cols",
        type=str,
        default=None,
        help="Optional comma-separated feature columns for signal/integrity checks.",
    )
    rep_p.add_argument(
        "--label-source-cols",
        type=str,
        default=None,
        help="Optional comma-separated binary label-source columns for discordance auditing.",
    )
    rep_p.add_argument(
        "--split-digest",
        type=str,
        default=None,
        help="Optional SHA-256 split digest (64 hex characters).",
    )
    rep_p.add_argument(
        "--title",
        type=str,
        default=None,
        help="Optional report title.",
    )
    rep_p.add_argument(
        "--bootstrap",
        type=int,
        default=400,
        help="Bootstrap resamples for signal audit when running on --cohort-csv (default: 400).",
    )
    rep_p.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    rep_p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to write audit_report.{json,md,csv} atomically.",
    )
    rep_p.add_argument(
        "--format",
        choices=("json", "markdown", "csv"),
        default="markdown",
        help="Stdout format when --out-dir is omitted (default: markdown).",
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
                    "n_frames": item.n_frames,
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
        non_pixel_modalities = {"RTSTRUCT", "RTPLAN", "REG", "SR", "PR", "KO"}
        for item in discovery.series:
            if item.rows is not None and item.columns is not None:
                if item.n_frames is not None and item.n_frames > 1:
                    dims = f"{item.n_frames}x{item.rows}x{item.columns}"
                else:
                    dims = f"{item.rows}x{item.columns}"
            elif item.modality.upper() in non_pixel_modalities:
                dims = "—"
            else:
                dims = "inconsistent"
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
    skipped = dict(Counter(reason for _, reason in discovery.skipped))
    return {
        "directory": str(target.resolve()),
        "series": [
            {
                "series_key": s.series_key,
                "modality": s.modality,
                "n_instances": s.n_instances,
                "rows": s.rows,
                "columns": s.columns,
                "n_frames": s.n_frames,
                "sop_class_name": s.sop_class_name,
            }
            for s in discovery.series
        ],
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
        for s in discovery.series:
            if s.modality == "RTSTRUCT" and s.files:
                rtstruct = load_rtstruct(s.files[0])
                break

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
        for s in discovery.series:
            if s.modality == "RTDOSE" and s.files:
                rtdose = load_rtdose(s.files[0])
                break

    extra_findings: list[Finding] = []
    ref_for = primary_vol.image.geometry.frame_of_reference_uid

    rtplan: RTPlan | None = None
    rtplan_candidates = [s for s in discovery.series if s.modality == "RTPLAN" and s.files]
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

    seg_candidates = [s for s in discovery.seg_series() if s.files]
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
    patient_col: str | None = None,
    time_unit: str = "months",
) -> StudioSession:
    """Load a cBioPortal JSON or CSV cohort into a tabular-only :class:`StudioSession`."""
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

    source_sha256 = sha256_file(target)
    findings: list[Finding] = []
    km_res: KaplanMeierResult | None = None
    surv_res: SurvivalMetrics | None = None
    cls_res: ClassificationMetrics | None = None
    cls_curves: ClassificationCurves | None = None
    dca_res: DecisionCurveResult | None = None

    stratified_km_map: dict[str, Any] = {}
    survival_endpoints_map: dict[str, Any] = {}

    if norm_fmt == "cbioportal":
        from pynumbra.studio.session import (
            _summarize_km_at_risk,  # pyright: ignore[reportPrivateUsage]  # shared binned KM summary helper
        )

        cb_cohort = load_cbioportal_study_json(target)
        findings.extend(cb_cohort.findings)
        tables = (cb_cohort.clinical, cb_cohort.mutations, cb_cohort.transcriptomics)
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
        cb_feat_tbl = cb_cohort.clinical
        n_cb_features = len(cb_feat_tbl.feature_names)
        n_audit_rows = min(n_samples, 2000)
        n_audit_cols = min(n_cb_features, 40)
        audit_data: dict[str, Any] = {
            "patient_ids": list(cb_cohort.patient_ids[:n_audit_rows]),
            # Do not conflate clinical subgroup (e.g. CLINICAL_STAGE) with acquisition site.
            "site_ids": None,
            "labels": None,
            "scores": None,
            "event_times": [float(v) for v in cb_cohort.event_times_months[:n_audit_rows]],
            "event_observed": [int(v) for v in cb_cohort.event_observed[:n_audit_rows]],
            "feature_names": list(cb_feat_tbl.feature_names[:n_audit_cols]),
            "feature_values": [
                [
                    None if not math.isfinite(float(val)) else float(val)
                    for val in cb_feat_tbl.values[r_idx, :n_audit_cols]
                ]
                for r_idx in range(n_audit_rows)
            ],
            "rows_truncated": n_samples > n_audit_rows,
            "features_truncated": n_cb_features > n_audit_cols,
            "n_rows_total": n_samples,
            "n_rows_audited": n_audit_rows,
            "n_features_total": n_cb_features,
            "n_features_audited": n_audit_cols,
        }
    else:
        csv_cohort = load_cohort_csv(
            target,
            time_col=time_col,
            event_col=event_col,
            label_col=label_col,
            score_col=score_col,
            subgroup_col=subgroup_col,
            patient_col=patient_col,
            time_unit=time_unit,
        )
        tables = (csv_cohort.features,)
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
        csv_feat_tbl = csv_cohort.features
        n_csv_features = len(csv_feat_tbl.feature_names)
        n_audit_rows = min(n_samples, 2000)
        n_audit_cols = min(n_csv_features, 40)
        audit_data = {
            "patient_ids": list(csv_cohort.patient_ids[:n_audit_rows]),
            # Do not conflate generic clinical subgroup_col with acquisition site_ids.
            "site_ids": None,
            "labels": (
                [int(v) for v in csv_cohort.labels[:n_audit_rows]]
                if csv_cohort.labels is not None
                else None
            ),
            "scores": (
                [float(v) for v in csv_cohort.scores[:n_audit_rows]]
                if csv_cohort.scores is not None
                else None
            ),
            "event_times": (
                [float(v) for v in csv_cohort.event_times[:n_audit_rows]]
                if csv_cohort.event_times is not None
                else None
            ),
            "event_observed": (
                [int(v) for v in csv_cohort.event_observed[:n_audit_rows]]
                if csv_cohort.event_observed is not None
                else None
            ),
            "feature_names": list(csv_feat_tbl.feature_names[:n_audit_cols]),
            "feature_values": [
                [
                    None if not math.isfinite(float(val)) else float(val)
                    for val in csv_feat_tbl.values[r_idx, :n_audit_cols]
                ]
                for r_idx in range(n_audit_rows)
            ],
            "rows_truncated": n_samples > n_audit_rows,
            "features_truncated": n_csv_features > n_audit_cols,
            "n_rows_total": n_samples,
            "n_rows_audited": n_audit_rows,
            "n_features_total": n_csv_features,
            "n_features_audited": n_audit_cols,
        }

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
        "audit_data": audit_data,
        "lineage": lineage_list,
        "findings": [f.to_dict() for f in findings],
    }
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
    patient_col: str | None = None,
    time_unit: str = "months",
) -> StudioSession:
    return _assemble_tabular_studio_session(
        Path(path),
        fmt=fmt,
        time_col=time_col,
        event_col=event_col,
        label_col=label_col,
        score_col=score_col,
        subgroup_col=subgroup_col,
        patient_col=patient_col,
        time_unit=time_unit,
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
            patient_col=args.patient_col,
            time_unit=str(args.time_unit),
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
        if args.command == "audit":
            return _handle_audit(args)
    except PyNumbraError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    return 2


_AUDIT_MISSING_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none", "."})


def _write_text_atomic(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via a sibling temporary file and ``os.replace``."""
    target = path.expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _load_audit_csv(path: Path) -> tuple[list[str], list[dict[str, str]], str]:
    """Read a UTF-8 CSV table with strict header validation and return SHA-256 digest."""
    target = path.expanduser()
    if not target.exists() or not target.is_file():
        raise InputError(f"Audit CSV file does not exist: {target.name}")
    digest = sha256_file(target)
    try:
        with target.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise InputError(f"Audit CSV file is empty or missing header: {target.name}")
            headers = [str(h).strip() for h in reader.fieldnames]
            if any(not h for h in headers):
                raise InputError("Audit CSV header contains an empty column name.")
            if len(set(headers)) != len(headers):
                raise InputError("Audit CSV header contains duplicate column names.")
            rows: list[dict[str, str]] = []
            for raw_row in reader:
                cleaned = {h: str(raw_row.get(h, "") or "").strip() for h in headers}
                rows.append(cleaned)
    except UnicodeDecodeError as exc:
        raise InputError(f"Audit CSV must be valid UTF-8: {exc}") from exc
    if not rows:
        raise InputError(f"Audit CSV file contains zero data rows: {target.name}")
    return headers, rows, digest


def _parse_csv_col_list(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    cols = [c.strip() for c in raw.split(",") if c.strip()]
    if not cols:
        raise InputError("Comma-separated column list cannot be empty.")
    if len(set(cols)) != len(cols):
        raise InputError("Comma-separated column list contains duplicates.")
    return cols


def _require_csv_columns(headers: Sequence[str], required: Sequence[str]) -> None:
    hset = set(headers)
    missing = [c for c in required if c not in hset]
    if missing:
        raise InputError(f"Missing required CSV column(s): {missing}.")


def _pseudonymize_audit_patient_ids(raw_values: Sequence[str]) -> list[str]:
    """Map raw patient IDs to sequential ``PAT_0000`` tokens while keeping collapse sentinels."""
    from pynumbra.evaluation.cohort_integrity import PLACEHOLDER_TOKENS

    mapping: dict[str, str] = {}
    out: list[str] = []
    for raw in raw_values:
        stripped = raw.strip()
        if stripped.lower() in PLACEHOLDER_TOKENS:
            out.append("UNKNOWN" if stripped else "")
            continue
        if stripped not in mapping:
            mapping[stripped] = f"PAT_{len(mapping):04d}"
        out.append(mapping[stripped])
    return out


def _parse_optional_float_cell(raw: str) -> float | None:
    if raw.strip().lower() in _AUDIT_MISSING_TOKENS:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _parse_binary_values_column(
    rows: Sequence[Mapping[str, str]],
    col: str,
    *,
    require_both_classes: bool = True,
) -> NDArray[np.int64]:
    vals: list[int] = []
    for idx, row in enumerate(rows):
        token = row[col].strip()
        if token in {"0", "0.0"}:
            vals.append(0)
        elif token in {"1", "1.0"}:
            vals.append(1)
        else:
            raise InputError(
                f"Column {col!r} must contain only binary {{0, 1}} values (invalid at row {idx})."
            )
    arr = np.asarray(vals, dtype=np.int64)
    if require_both_classes and np.unique(arr).size < 2:
        raise InputError(f"Column {col!r} must contain both binary classes (0 and 1).")
    return arr


def _parse_binary_label_column(rows: Sequence[Mapping[str, str]], col: str) -> NDArray[np.int64]:
    return _parse_binary_values_column(rows, col, require_both_classes=True)


def _parse_non_negative_float_column(
    rows: Sequence[Mapping[str, str]], col: str
) -> NDArray[np.float64]:
    vals: list[float] = []
    for idx, row in enumerate(rows):
        fval = _parse_optional_float_cell(row[col])
        if fval is None or fval < 0.0:
            raise InputError(
                f"Column {col!r} must contain finite non-negative numbers (invalid at row {idx})."
            )
        vals.append(fval)
    return np.asarray(vals, dtype=np.float64)


def _parse_survival_prob_cols(raw: str | None) -> list[tuple[float, str]] | None:
    if raw is None:
        return None
    specs: list[tuple[float, str]] = []
    seen_h: set[float] = set()
    seen_c: set[str] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok or ":" not in tok:
            raise InputError(
                "--survival-prob-cols entries must be formatted as 'tau:column_name' "
                "(e.g., '12:surv_12m,24:surv_24m')."
            )
        h_str, col_name = tok.split(":", 1)
        col = col_name.strip()
        if not col:
            raise InputError("--survival-prob-cols entry is missing column name.")
        try:
            h_val = float(h_str.strip())
        except ValueError as exc:
            raise InputError(f"Invalid horizon value {h_str!r} in --survival-prob-cols.") from exc
        if not math.isfinite(h_val) or h_val <= 0.0:
            raise InputError(
                f"Horizon values in --survival-prob-cols must be finite > 0, got {h_val!r}."
            )
        if h_val in seen_h:
            raise InputError(f"Duplicate horizon {h_val:g} in --survival-prob-cols.")
        if col in seen_c:
            raise InputError(f"Duplicate column {col!r} in --survival-prob-cols.")
        seen_h.add(h_val)
        seen_c.add(col)
        specs.append((h_val, col))
    if not specs:
        raise InputError("--survival-prob-cols cannot be empty.")
    specs.sort(key=lambda pair: pair[0])
    return specs


def _parse_unit_prob_column(rows: Sequence[Mapping[str, str]], col: str) -> NDArray[np.float64]:
    vals: list[float] = []
    for idx, row in enumerate(rows):
        fval = _parse_optional_float_cell(row[col])
        if fval is None or not (0.0 <= fval <= 1.0):
            raise InputError(
                f"Column {col!r} must contain finite probabilities in [0, 1] "
                f"(invalid at row {idx})."
            )
        vals.append(fval)
    return np.asarray(vals, dtype=np.float64)


def _stratified_audit_split(
    y_arr: NDArray[np.int64],
    *,
    patient_ids: Sequence[str] | None = None,
    seed: int = 42,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    if patient_ids is not None:
        from pynumbra.core.splits import CaseRecord, group_split_cases

        if len(patient_ids) != int(y_arr.size):
            raise InputError(
                f"patient_ids length ({len(patient_ids)}) must match row count ({int(y_arr.size)})."
            )
        unique_pats = sorted({str(p) for p in patient_ids})
        if (
            len(unique_pats) < 4
            or int(np.count_nonzero(y_arr == 1)) < 4
            or int(np.count_nonzero(y_arr == 0)) < 4
        ):
            raise InputError(
                "Patient-grouped recalibration split requires >= 4 unique patients and "
                ">= 4 rows per binary class (or provide --fit-mask-col)."
            )
        by_pat: dict[str, list[int]] = {}
        for i, pid in enumerate(patient_ids):
            by_pat.setdefault(str(pid), []).append(int(y_arr[i]))
        p_labels: dict[str, int] = {
            pid: (1 if sum(ys) * 2 >= len(ys) else 0) for pid, ys in by_pat.items()
        }
        can_stratify = len(set(p_labels.values())) >= 2
        records = [
            CaseRecord(case_id=f"R_{i:04d}", patient_id=str(patient_ids[i]), label=int(y_arr[i]))
            for i in range(int(y_arr.size))
        ]
        sa = group_split_cases(
            records,
            train_fraction=0.5,
            val_fraction=0.0,
            test_fraction=0.5,
            seed=seed,
            stratify=can_stratify,
            patient_stratify_labels=(p_labels if can_stratify else None),
        )
        fit_idx = np.sort(np.asarray([int(r.case_id[2:]) for r in sa.train], dtype=np.int64))
        ev_idx = np.sort(np.asarray([int(r.case_id[2:]) for r in sa.test], dtype=np.int64))
        fit_pats = {str(patient_ids[int(i)]) for i in fit_idx}
        ev_pats = {str(patient_ids[int(i)]) for i in ev_idx}
        if (
            len(fit_pats) < 2
            or len(ev_pats) < 2
            or np.unique(y_arr[fit_idx]).size < 2
            or np.unique(y_arr[ev_idx]).size < 2
        ):
            raise InputError(
                "Patient-grouped recalibration split could not place both binary classes and "
                ">= 2 unique patients in both fit and eval splits (provide --fit-mask-col)."
            )
        return fit_idx, ev_idx

    pos = np.flatnonzero(y_arr == 1)
    neg = np.flatnonzero(y_arr == 0)
    if pos.size < 4 or neg.size < 4:
        raise InputError(
            "Out-of-sample recalibration split requires >= 4 rows per binary class "
            "(or provide --fit-mask-col)."
        )
    rng = np.random.default_rng(seed)
    pp = rng.permutation(pos)
    np_ = rng.permutation(neg)
    fit_idx = np.sort(np.concatenate([pp[: pp.size // 2], np_[: np_.size // 2]]))
    ev_idx = np.sort(np.concatenate([pp[pp.size // 2 :], np_[np_.size // 2 :]]))
    return fit_idx, ev_idx


def _extract_numeric_feature_matrix(
    headers: Sequence[str],
    rows: Sequence[Mapping[str, str]],
    *,
    excluded_cols: set[str],
    explicit_cols: Sequence[str] | None,
) -> tuple[list[str], NDArray[np.float64]]:
    if explicit_cols is not None:
        _require_csv_columns(headers, explicit_cols)
        candidate_cols = list(explicit_cols)
    else:
        candidate_cols = [h for h in headers if h not in excluded_cols]

    kept_names: list[str] = []
    kept_columns: list[list[float]] = []
    for col in candidate_cols:
        parsed: list[float] = []
        valid_col = True
        n_non_missing = 0
        for row in rows:
            tok = row[col].strip()
            if tok.lower() in _AUDIT_MISSING_TOKENS:
                parsed.append(float("nan"))
                continue
            try:
                fval = float(tok)
            except ValueError:
                valid_col = False
                break
            if not math.isfinite(fval):
                valid_col = False
                break
            parsed.append(fval)
            n_non_missing += 1
        if explicit_cols is not None and not valid_col:
            raise InputError(f"Requested numeric feature column {col!r} contains non-numeric text.")
        if valid_col and n_non_missing > 0:
            kept_names.append(col)
            kept_columns.append(parsed)
    if not kept_names:
        raise InputError("No numeric feature columns available for audit.")
    return kept_names, np.column_stack([np.asarray(c, dtype=np.float64) for c in kept_columns])


def _extract_manifest_digest(manifest_path: Path) -> tuple[str, bool]:
    """Read a RunManifest JSON file and return ``(sha256_digest, is_model_eval)``."""
    target = manifest_path.expanduser()
    if not target.exists() or not target.is_file():
        raise InputError(f"RunManifest file does not exist: {target.name}")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"Invalid RunManifest JSON ({target.name}): {exc}") from exc
    if not isinstance(raw, dict):
        raise InputError(f"RunManifest JSON must be an object: {target.name}")
    raw_map = cast(dict[str, Any], raw)
    ck = raw_map.get("cache_key")
    if isinstance(ck, str) and re.fullmatch(r"[0-9a-f]{64}", ck):
        digest = ck
    else:
        digest = hashlib.sha256(
            json.dumps(raw_map, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
                "utf-8"
            )
        ).hexdigest()
    wf = str(raw_map.get("workflow", "")).lower()
    is_model_eval = any(tok in wf for tok in ("eval", "model", "predict", "seg"))
    return digest, is_model_eval


def _handle_audit(args: argparse.Namespace) -> int:
    from pynumbra.analysis.signal_audit import audit_feature_signals
    from pynumbra.analysis.uncertainty import (
        calibration_metrics,
        fit_probability_recalibrator,
        selective_classification_curve,
    )
    from pynumbra.artifacts.audit_report import (
        AuditMetricRow,
        build_audit_report,
        write_audit_report,
    )
    from pynumbra.evaluation.cohort_integrity import audit_cohort_integrity
    from pynumbra.evaluation.decision import evaluate_survival_decision_curve
    from pynumbra.evaluation.survival import (
        compute_integrated_brier_score,
        evaluate_site_survival,
        evaluate_survival_calibration,
        fit_survival_recalibrator,
    )

    cmd = args.audit_command
    is_demo = bool(getattr(args, "demo", False))
    csv_path: Path | None = getattr(args, "csv", None)
    cohort_csv_path: Path | None = getattr(args, "cohort_csv", None)
    run_manifest_paths: list[Path] = list(getattr(args, "run_manifest", None) or [])

    if cmd == "signal":
        if is_demo and csv_path is not None:
            raise InputError(
                "Specify either --demo or --csv for 'pynumbra audit signal', not both."
            )
        if not is_demo and csv_path is None:
            raise InputError(
                "'pynumbra audit signal' requires either --demo or --csv with "
                "--site-col and --label-col."
            )
        if is_demo:
            rng = np.random.default_rng(int(args.seed))
            n = 80
            sites = np.array(["site_a"] * 40 + ["site_b"] * 40)
            y = np.array([0] * 20 + [1] * 20 + [0] * 20 + [1] * 20, dtype=np.int64)
            bio_feat = y * 1.4 + rng.normal(0.0, 0.8, size=n)
            shortcut_feat = (sites == "site_b").astype(np.float64) * 2.5 + rng.normal(
                0.0, 0.5, size=n
            )
            noise_feat = rng.normal(0.0, 1.0, size=n)
            tbl = FeatureTable(
                values=np.column_stack([bio_feat, shortcut_feat, noise_feat]),
                feature_names=("bio_signal", "scanner_shift", "null_noise"),
                sample_ids=tuple(f"S_{i:03d}" for i in range(n)),
                patient_ids=tuple(f"P_{i:03d}" for i in range(n)),
                modality="synthetic_demo",
            )
            res = audit_feature_signals(
                tbl,
                y,
                sites,
                feature_groups={"all": tbl.feature_names},
                n_bootstrap=int(args.bootstrap),
                seed=int(args.seed),
            )
            payload = res.to_dict()
            payload["is_synthetic_demo"] = True
        else:
            assert csv_path is not None
            if not args.site_col or not args.label_col:
                raise InputError(
                    "'pynumbra audit signal --csv' requires both --site-col and --label-col."
                )
            headers, rows, src_sha = _load_audit_csv(csv_path)
            req = [args.site_col, args.label_col]
            if args.patient_col:
                req.append(args.patient_col)
            _require_csv_columns(headers, req)
            y = _parse_binary_label_column(rows, args.label_col)
            site_vals = [r[args.site_col] or "MISSING" for r in rows]
            if len(set(site_vals)) < 2:
                raise InputError(
                    f"Column {args.site_col!r} must contain at least 2 distinct site values."
                )
            pids = (
                _pseudonymize_audit_patient_ids([r[args.patient_col] for r in rows])
                if args.patient_col
                else [f"PAT_{i:04d}" for i in range(len(rows))]
            )
            excl = {args.site_col, args.label_col}
            if args.patient_col:
                excl.add(args.patient_col)
            explicit_fcols = _parse_csv_col_list(args.feature_cols)
            fnames, fmat = _extract_numeric_feature_matrix(
                headers, rows, excluded_cols=excl, explicit_cols=explicit_fcols
            )
            tbl = FeatureTable(
                values=fmat,
                feature_names=tuple(fnames),
                sample_ids=tuple(f"CASE_{i:04d}" for i in range(len(rows))),
                patient_ids=tuple(pids),
                modality="cohort_csv",
            )
            n_r = len(rows)
            res = audit_feature_signals(
                tbl,
                y,
                site_vals,
                feature_groups={"all": tbl.feature_names},
                min_site_samples=max(2, min(15, n_r // 4)),
                min_stratum_samples=max(2, min(10, n_r // 8)),
                n_bootstrap=int(args.bootstrap),
                seed=int(args.seed),
            )
            payload = res.to_dict()
            payload["is_synthetic_demo"] = False
            payload["source_file_sha256"] = src_sha
        text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.out is not None:
            _write_text_atomic(Path(args.out), text)
        else:
            print(text, end="")
        return 0

    if cmd == "calibration":
        if is_demo and csv_path is not None:
            raise InputError(
                "Specify either --demo or --csv for 'pynumbra audit calibration', not both."
            )
        if not is_demo and csv_path is None:
            raise InputError(
                "'pynumbra audit calibration' requires either --demo or --csv with "
                "--label-col and --prob-col."
            )
        if is_demo:
            probs_fit = np.array(
                [0.12, 0.19, 0.28, 0.41, 0.56, 0.68, 0.77, 0.88, 0.22, 0.64, 0.82, 0.91]
            )
            y_fit = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1], dtype=np.int64)
            probs_ev = np.array(
                [0.15, 0.27, 0.39, 0.52, 0.63, 0.74, 0.85, 0.93, 0.33, 0.48, 0.71, 0.89]
            )
            y_ev = np.array([0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1], dtype=np.int64)
            n_bins = int(args.n_bins)
            split_mode = "synthetic_fixed_fit_eval"
            src_sha_opt: str | None = None
        else:
            assert csv_path is not None
            if not args.label_col or not args.prob_col:
                raise InputError(
                    "'pynumbra audit calibration --csv' requires both --label-col and --prob-col."
                )
            headers, rows, src_sha_opt = _load_audit_csv(csv_path)
            req = [args.label_col, args.prob_col]
            if args.fit_mask_col:
                req.append(args.fit_mask_col)
            if args.patient_col:
                req.append(args.patient_col)
            _require_csv_columns(headers, req)
            y_all = _parse_binary_label_column(rows, args.label_col)
            p_all = _parse_unit_prob_column(rows, args.prob_col)
            cal_pids = (
                _pseudonymize_audit_patient_ids([r[args.patient_col] for r in rows])
                if args.patient_col
                else None
            )
            if args.fit_mask_col:
                fit_mask_list: list[bool] = []
                for idx, row in enumerate(rows):
                    tok = row[args.fit_mask_col].strip().lower()
                    if tok in {"1", "true", "fit", "train"}:
                        fit_mask_list.append(True)
                    elif tok in {"0", "false", "eval", "val", "test"}:
                        fit_mask_list.append(False)
                    else:
                        raise InputError(
                            f"Invalid value in --fit-mask-col {args.fit_mask_col!r} at row {idx}."
                        )
                fmask = np.asarray(fit_mask_list, dtype=bool)
                fit_idx = np.flatnonzero(fmask)
                ev_idx = np.flatnonzero(~fmask)
                if fit_idx.size < 2 or ev_idx.size < 2:
                    raise InputError("Both fit and eval splits must contain >= 2 rows.")
                if cal_pids is not None:
                    fit_pats = {cal_pids[int(i)] for i in fit_idx}
                    ev_pats = {cal_pids[int(i)] for i in ev_idx}
                    if fit_pats & ev_pats:
                        raise InputError(
                            "Provided --fit-mask-col leaks patient ID(s) across fit and eval "
                            f"splits ({len(fit_pats & ev_pats)} overlapping patient(s))."
                        )
                split_mode = f"column:{args.fit_mask_col}"
            elif cal_pids is not None:
                fit_idx, ev_idx = _stratified_audit_split(
                    y_all, patient_ids=cal_pids, seed=int(args.seed)
                )
                split_mode = f"patient_grouped_50_50_seed_{int(args.seed)}"
            else:
                fit_idx, ev_idx = _stratified_audit_split(y_all, seed=int(args.seed))
                split_mode = f"stratified_50_50_seed_{int(args.seed)}"
            probs_fit, y_fit = p_all[fit_idx], y_all[fit_idx]
            probs_ev, y_ev = p_all[ev_idx], y_all[ev_idx]
            n_bins = min(int(args.n_bins), max(2, int(ev_idx.size // 2)))

        raw_cal = calibration_metrics(probs_ev, y_ev, n_bins=n_bins)
        recal = fit_probability_recalibrator(probs_fit, y_fit, method=args.method)
        recal_probs = recal.transform(probs_ev)
        post_cal = calibration_metrics(recal_probs, y_ev, n_bins=n_bins)
        unc = 1.0 - np.abs(recal_probs - 0.5) * 2.0
        sel = selective_classification_curve(
            y_ev, recal_probs, uncertainties=unc, coverages=(1.0, 0.75, 0.5)
        )
        payload = {
            "is_synthetic_demo": is_demo,
            "method": args.method,
            "split_mode": split_mode,
            "raw_calibration": raw_cal.to_dict(),
            "recalibrator": recal.to_dict(),
            "recalibrated_calibration": post_cal.to_dict(),
            "selective_classification": sel.to_dict(),
        }
        if src_sha_opt is not None:
            payload["source_file_sha256"] = src_sha_opt
        text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.out is not None:
            _write_text_atomic(Path(args.out), text)
        else:
            print(text, end="")
        return 0

    if cmd == "cohort":
        if is_demo and csv_path is not None:
            raise InputError(
                "Specify either --demo or --csv for 'pynumbra audit cohort', not both."
            )
        if not is_demo and csv_path is None:
            raise InputError(
                "'pynumbra audit cohort' requires either --demo or --csv with --patient-col."
            )
        if is_demo:
            report = audit_cohort_integrity(
                patient_ids=["P01", "P02", "P03", "P04", "UNKNOWN", "UNKNOWN"],
                site_ids=["site_a", "site_a", "site_b", "site_b", "site_b", "site_b"],
                timepoints=["tp0", "tp0", "tp0", "tp0", "tp0", "tp0"],
                features={
                    "biomarker_a": [1.0, 1.2, None, None, None, 2.8],
                    "age_yr": [62.0, 65.0, 71.0, 74.0, 70.0, 73.0],
                },
                labels=[0, 0, 1, 1, 1, 1],
                label_sources={
                    "registry": [0, 0, 1, 1, 1, 0],
                    "pathology": [0, 0, 1, 1, 1, 1],
                },
            )
            src_sha_coh: str | None = None
        else:
            assert csv_path is not None
            if not args.patient_col:
                raise InputError("'pynumbra audit cohort --csv' requires --patient-col.")
            headers, rows, src_sha_coh = _load_audit_csv(csv_path)
            req = [args.patient_col]
            for opt_col in (args.site_col, args.timepoint_col, args.label_col):
                if opt_col:
                    req.append(opt_col)
            src_cols = _parse_csv_col_list(args.label_source_cols)
            if src_cols:
                req.extend(src_cols)
            explicit_fcols = _parse_csv_col_list(args.feature_cols)
            if explicit_fcols:
                req.extend(explicit_fcols)
            _require_csv_columns(headers, req)

            pids = _pseudonymize_audit_patient_ids([r[args.patient_col] for r in rows])
            site_list = [r[args.site_col] or "MISSING" for r in rows] if args.site_col else None
            tp_list = [r[args.timepoint_col] or "tp0" for r in rows] if args.timepoint_col else None
            label_list: list[int] | None = None
            if args.label_col:
                label_list = [int(v) for v in _parse_binary_label_column(rows, args.label_col)]
            label_sources_map: dict[str, list[int]] | None = None
            if src_cols:
                label_sources_map = {
                    sc: [
                        int(v)
                        for v in _parse_binary_values_column(
                            rows, sc, require_both_classes=False
                        ).tolist()
                    ]
                    for sc in src_cols
                }
            excl = set(req)
            feat_cols = (
                explicit_fcols
                if explicit_fcols is not None
                else [h for h in headers if h not in excl]
            )
            features_map: dict[str, list[float | None]] = {}
            for fc in feat_cols:
                features_map[fc] = [_parse_optional_float_cell(r[fc]) for r in rows]

            report = audit_cohort_integrity(
                patient_ids=pids,
                site_ids=site_list,
                timepoints=tp_list,
                features=features_map if features_map else None,
                labels=label_list,
                label_sources=label_sources_map,
            )
        if args.format == "markdown":
            text = report.to_markdown()
        else:
            coh_payload = report.to_dict()
            coh_payload["is_synthetic_demo"] = is_demo
            if src_sha_coh is not None:
                coh_payload["source_file_sha256"] = src_sha_coh
            text = json.dumps(coh_payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.out is not None:
            _write_text_atomic(Path(args.out), text)
        else:
            print(text, end="")
        return 0

    if cmd == "report":
        if is_demo and (cohort_csv_path is not None or run_manifest_paths):
            raise InputError(
                "Specify either --demo or real inputs (--cohort-csv / --run-manifest), not both."
            )
        if not is_demo and cohort_csv_path is None and not run_manifest_paths:
            raise InputError(
                "'pynumbra audit report' requires --demo or at least one of "
                "--cohort-csv / --run-manifest."
            )
        if is_demo:
            rm = build_run_manifest(
                run_id="audit-demo-0001",
                workflow="audit_demo",
                status="completed",
                model={"name": "pynumbra_demo_audit", "framework": "numpy"},
                parameters={"seed": 42},
            )
            rep = build_audit_report(
                report_title=args.title or "PyNumbra Synthetic Multi-Site Audit Report",
                run_manifest_digests=[rm.cache_key()],
                split_digest_sha256="0" * 64,
                data_integrity_digest_sha256="1" * 64,
                metrics=[
                    AuditMetricRow(
                        scope="pooled",
                        metric_name="auroc",
                        value=0.84,
                        ci_low=0.76,
                        ci_high=0.91,
                        n_samples=80,
                        notes="Synthetic demo cohort",
                    ),
                    AuditMetricRow(
                        scope="site_a",
                        metric_name="auroc",
                        value=0.86,
                        ci_low=0.74,
                        ci_high=0.95,
                        n_samples=40,
                    ),
                    AuditMetricRow(
                        scope="site_b",
                        metric_name="auroc",
                        value=0.81,
                        ci_low=0.69,
                        ci_high=0.91,
                        n_samples=40,
                    ),
                ],
                has_calibration=True,
                has_recalibration=True,
                has_site_stratified=True,
                has_signal_audit=True,
                has_attribution_sanity=True,
                has_perturbation_qa=True,
                has_decision_curve=True,
                is_synthetic_demo=True,
                has_model_eval_manifest=True,
            )
        else:
            manifest_digests: list[str] = []
            any_model_eval = False
            for mp in run_manifest_paths:
                dg, is_ev = _extract_manifest_digest(mp)
                manifest_digests.append(dg)
                if is_ev:
                    any_model_eval = True
            has_model_eval_flag: bool | None = any_model_eval if manifest_digests else None
            split_digest: str | None = None
            if args.split_digest is not None:
                sd = str(args.split_digest).strip().lower()
                if not re.fullmatch(r"[0-9a-f]{64}", sd):
                    raise InputError("--split-digest must be a 64-character lowercase SHA-256 hex.")
                split_digest = sd

            rep_metrics: list[AuditMetricRow] = []
            rep_findings: list[Finding] = []
            integrity_digest: str | None = None
            has_cal = False
            has_recal = False
            has_site_strat = False
            has_sig = False
            has_dca = False
            meta_rep: dict[str, Any] = {}

            if cohort_csv_path is not None:
                headers, rows, src_sha_rep = _load_audit_csv(cohort_csv_path)
                meta_rep["source_file_sha256"] = src_sha_rep
                n_r = len(rows)
                explicit_fcols = _parse_csv_col_list(args.feature_cols)
                src_cols = _parse_csv_col_list(args.label_source_cols)
                surv_prob_specs = _parse_survival_prob_cols(
                    getattr(args, "survival_prob_cols", None)
                )
                req_rep: list[str] = []
                for c in (
                    args.patient_col,
                    args.site_col,
                    args.timepoint_col,
                    args.label_col,
                    args.prob_col,
                    args.time_col,
                    args.event_col,
                ):
                    if c:
                        req_rep.append(c)
                if src_cols:
                    req_rep.extend(src_cols)
                if surv_prob_specs:
                    req_rep.extend(col for _, col in surv_prob_specs)
                if explicit_fcols:
                    req_rep.extend(explicit_fcols)
                if req_rep:
                    _require_csv_columns(headers, req_rep)

                pids = (
                    _pseudonymize_audit_patient_ids([r[args.patient_col] for r in rows])
                    if args.patient_col
                    else [f"PAT_{i:04d}" for i in range(n_r)]
                )
                sites_rep = [r[args.site_col] or "MISSING" for r in rows] if args.site_col else None
                tp_rep = (
                    [r[args.timepoint_col] or "tp0" for r in rows] if args.timepoint_col else None
                )
                y_rep: NDArray[np.int64] | None = (
                    _parse_binary_label_column(rows, args.label_col) if args.label_col else None
                )
                p_rep: NDArray[np.float64] | None = (
                    _parse_unit_prob_column(rows, args.prob_col) if args.prob_col else None
                )

                # 1. Cohort integrity when patient_col is given
                if args.patient_col:
                    excl_ci = set(req_rep)
                    fcols_ci = (
                        explicit_fcols
                        if explicit_fcols is not None
                        else [h for h in headers if h not in excl_ci]
                    )
                    fmap_ci = {
                        fc: [_parse_optional_float_cell(r[fc]) for r in rows] for fc in fcols_ci
                    }
                    ls_map: dict[str, list[int]] | None = None
                    if src_cols:
                        ls_map = {
                            sc: [
                                int(v)
                                for v in _parse_binary_values_column(
                                    rows, sc, require_both_classes=False
                                ).tolist()
                            ]
                            for sc in src_cols
                        }
                    ci_res = audit_cohort_integrity(
                        patient_ids=pids,
                        site_ids=sites_rep,
                        timepoints=tp_rep,
                        features=fmap_ci if fmap_ci else None,
                        labels=[int(v) for v in y_rep.tolist()] if y_rep is not None else None,
                        label_sources=ls_map,
                    )
                    integrity_digest = ci_res.input_digest_sha256
                    rep_findings.extend(ci_res.findings)

                # 2. Signal audit when site_col + label_col + numeric features exist
                if sites_rep is not None and len(set(sites_rep)) >= 2 and y_rep is not None:
                    excl_sig = set(req_rep)
                    fnames_s, fmat_s = _extract_numeric_feature_matrix(
                        headers, rows, excluded_cols=excl_sig, explicit_cols=explicit_fcols
                    )
                    stbl = FeatureTable(
                        values=fmat_s,
                        feature_names=tuple(fnames_s),
                        sample_ids=tuple(f"CASE_{i:04d}" for i in range(n_r)),
                        patient_ids=tuple(pids),
                        modality="cohort_csv",
                    )
                    sig_r = audit_feature_signals(
                        stbl,
                        y_rep,
                        sites_rep,
                        feature_groups={"all": stbl.feature_names},
                        min_site_samples=max(2, min(15, n_r // 4)),
                        min_stratum_samples=max(2, min(10, n_r // 8)),
                        n_bootstrap=int(args.bootstrap),
                        seed=int(args.seed),
                    )
                    has_sig = True
                    rep_findings.extend(sig_r.findings)
                    for fr in sig_r.feature_reports[:5]:
                        rep_metrics.append(
                            AuditMetricRow(
                                scope="signal_audit",
                                metric_name=f"within_site_auroc:{fr.feature_name}",
                                value=fr.within_site_auroc,
                                n_samples=n_r,
                                notes=fr.shortcut_tier,
                            )
                        )

                # 3. Calibration + out-of-sample recalibration when label_col + prob_col exist
                if y_rep is not None and p_rep is not None:
                    fit_i, ev_i = _stratified_audit_split(
                        y_rep,
                        patient_ids=pids if args.patient_col else None,
                        seed=int(args.seed),
                    )
                    if args.patient_col:
                        meta_rep["recalibration_split_mode"] = (
                            f"patient_grouped_50_50_seed_{int(args.seed)}"
                        )
                    nb = min(4, max(2, int(ev_i.size // 2)))
                    raw_c = calibration_metrics(p_rep[ev_i], y_rep[ev_i], n_bins=nb)
                    rec_c = fit_probability_recalibrator(p_rep[fit_i], y_rep[fit_i], method="platt")
                    post_c = calibration_metrics(
                        rec_c.transform(p_rep[ev_i]), y_rep[ev_i], n_bins=nb
                    )
                    has_cal = True
                    has_recal = True
                    rep_metrics.append(
                        AuditMetricRow(
                            scope="calibration_raw",
                            metric_name="oe_ratio",
                            value=raw_c.oe_ratio,
                            n_samples=raw_c.n_samples,
                        )
                    )
                    rep_metrics.append(
                        AuditMetricRow(
                            scope="calibration_recalibrated",
                            metric_name="oe_ratio",
                            value=post_c.oe_ratio,
                            n_samples=post_c.n_samples,
                            notes="Out-of-sample Platt",
                        )
                    )
                    rep_metrics.append(
                        AuditMetricRow(
                            scope="calibration_raw",
                            metric_name="brier_score",
                            value=raw_c.brier_score,
                            n_samples=raw_c.n_samples,
                        )
                    )

                # 4. Survival parity + site-stratified + horizon DCA
                # Only compute when explicit horizon-labeled survival probability columns are
                # provided; never fabricate a second horizon or convert unlabeled binary scores.
                if args.time_col and args.event_col and surv_prob_specs:
                    t_vals = _parse_non_negative_float_column(rows, args.time_col)
                    e_vals = _parse_binary_label_column(rows, args.event_col)
                    horizons_map: dict[float, NDArray[np.float64]] = {
                        h_val: _parse_unit_prob_column(rows, col_name)
                        for h_val, col_name in surv_prob_specs
                    }
                    sorted_h = [h_val for h_val, _ in surv_prob_specs]
                    horizon = sorted_h[len(sorted_h) // 2]
                    s_probs = horizons_map[horizon]
                    sf_i, se_i = _stratified_audit_split(
                        e_vals,
                        patient_ids=pids if args.patient_col else None,
                        seed=int(args.seed),
                    )
                    if args.patient_col:
                        meta_rep["recalibration_split_mode"] = (
                            f"patient_grouped_50_50_seed_{int(args.seed)}"
                        )
                    s_rec = fit_survival_recalibrator(
                        t_vals[sf_i], e_vals[sf_i], s_probs[sf_i], horizon, method="slope_intercept"
                    )
                    s_cal_ev = s_rec.transform(s_probs[se_i])
                    if len(sorted_h) >= 2:
                        ibs_r = compute_integrated_brier_score(
                            t_vals[se_i],
                            e_vals[se_i],
                            {h_val: horizons_map[h_val][se_i] for h_val in sorted_h},
                        )
                        rep_metrics.append(
                            AuditMetricRow(
                                scope="survival_eval",
                                metric_name="ibs_raw",
                                value=ibs_r.ibs,
                                n_samples=int(se_i.size),
                            )
                        )
                    surv_cal_r = evaluate_survival_calibration(
                        t_vals[se_i], e_vals[se_i], s_cal_ev, horizon, n_bins=3
                    )
                    rep_metrics.append(
                        AuditMetricRow(
                            scope="survival_recalibrated",
                            metric_name=f"oe_ratio@{horizon:g}",
                            value=surv_cal_r.oe_ratio,
                            n_samples=int(se_i.size),
                        )
                    )
                    has_cal = True
                    has_recal = True
                    _ = evaluate_survival_decision_curve(
                        t_vals[se_i], e_vals[se_i], 1.0 - s_cal_ev, horizon
                    )
                    has_dca = True
                    if sites_rep is not None and len(set(sites_rep)) >= 2:
                        risk_vals = p_rep if p_rep is not None else np.clip(1.0 - s_probs, 0.0, 1.0)
                        ss_r = evaluate_site_survival(
                            t_vals,
                            e_vals,
                            risk_vals,
                            sites_rep,
                            patient_ids=pids,
                            survival_probs_by_horizon=horizons_map,
                            n_bootstrap=80,
                            seed=int(args.seed),
                        )
                        has_site_strat = bool(ss_r.by_site)
                        for s_row in ss_r.by_site:
                            rep_metrics.append(
                                AuditMetricRow(
                                    scope=f"site:{s_row.site_id}",
                                    metric_name="c_index",
                                    value=s_row.c_index,
                                    ci_low=s_row.c_index_ci_low,
                                    ci_high=s_row.c_index_ci_high,
                                    n_samples=s_row.n_samples,
                                )
                            )
                elif args.time_col and args.event_col:
                    # Still validate survival time/event syntax loudly even without horizon probs.
                    _ = _parse_non_negative_float_column(rows, args.time_col)
                    _ = _parse_binary_label_column(rows, args.event_col)
                    rep_findings.append(
                        Finding(
                            code="survival_horizon_probs_missing",
                            severity="info",
                            message=(
                                "Skipped survival IBS/calibration/DCA because "
                                "--survival-prob-cols was not supplied (no unlabeled score "
                                "conversion or synthetic horizon fabrication)."
                            ),
                        )
                    )

            rep = build_audit_report(
                report_title=args.title or "PyNumbra Cohort Audit Report",
                run_manifest_digests=manifest_digests,
                split_digest_sha256=split_digest,
                data_integrity_digest_sha256=integrity_digest,
                metrics=rep_metrics,
                findings=rep_findings,
                has_calibration=has_cal,
                has_recalibration=has_recal,
                has_site_stratified=has_site_strat,
                has_signal_audit=has_sig,
                has_attribution_sanity=False,
                has_perturbation_qa=False,
                has_decision_curve=has_dca,
                is_synthetic_demo=False,
                has_model_eval_manifest=has_model_eval_flag,
                metadata=meta_rep,
            )

        if args.out_dir is not None:
            written = write_audit_report(rep, args.out_dir)
            print(
                json.dumps(
                    {k: str(v) for k, v in sorted(written.items())},
                    indent=2,
                    sort_keys=True,
                )
            )
        elif args.format == "json":
            print(rep.to_json())
        elif args.format == "csv":
            print(rep.to_csv(), end="")
        else:
            print(rep.to_markdown())
        return 0

    return 2
