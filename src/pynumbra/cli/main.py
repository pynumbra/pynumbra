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
import json
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from pynumbra.artifacts.environment import package_version
from pynumbra.artifacts.manifest import CaseManifest, write_json_atomic, write_manifest
from pynumbra.artifacts.run_manifest import build_run_manifest
from pynumbra.core.dvh import compute_dvh
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import GeometryTolerance
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import SpatialImage
from pynumbra.errors import (
    GeometryError,
    InputError,
    PyNumbraError,
    SeriesSelectionError,
    UnsupportedInputError,
)
from pynumbra.imaging.ct import CTSeries, build_case_manifest, load_ct_series
from pynumbra.imaging.dicom_discovery import discover_dicom_series
from pynumbra.imaging.dicom_series import DicomVolumeSeries, load_mr_series, load_pet_series
from pynumbra.imaging.nifti import save_nifti
from pynumbra.imaging.pipeline import AlignedRTVolume, align_rt_volume, export_for_slicer
from pynumbra.imaging.rt import RTDose, RTStruct, load_rtdose, load_rtplan, load_rtstruct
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
            "seg": loaded.dicom_seg is not None,
        },
        timepoint="tp0",
        notes=" | ".join(note_parts),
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


def _handle_studio(args: argparse.Namespace) -> int:
    if args.dicom_dir is not None:
        session = _build_dicom_studio_session(args)
        preset_key = "dicom_study"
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
    except PyNumbraError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    return 2
