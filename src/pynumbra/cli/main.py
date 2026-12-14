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
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pynumbra.artifacts.environment import package_version
from pynumbra.artifacts.manifest import write_manifest
from pynumbra.artifacts.run_manifest import build_run_manifest
from pynumbra.core.dvh import compute_dvh
from pynumbra.core.geometry import GeometryTolerance
from pynumbra.core.identity import CaseRef
from pynumbra.errors import InputError, PyNumbraError
from pynumbra.imaging.ct import CTSeries, build_case_manifest, load_ct_series
from pynumbra.imaging.dicom_discovery import discover_dicom_series
from pynumbra.imaging.nifti import save_nifti
from pynumbra.imaging.pipeline import align_rt_case
from pynumbra.imaging.rt import load_rtdose, load_rtplan, load_rtstruct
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
        help="Optional CT series key when using --dicom-dir with multiple CT series.",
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
    return 2


def _build_dicom_studio_session(args: argparse.Namespace) -> StudioSession:
    dicom_dir: Path = args.dicom_dir
    recursive = bool(args.recursive)
    discovery = discover_dicom_series(dicom_dir, recursive=recursive)
    ct = load_ct_series(dicom_dir, series=args.series, recursive=recursive)

    rtstruct = None
    rtdose = None
    for s in discovery.series:
        if rtstruct is None and s.modality == "RTSTRUCT" and s.files:
            rtstruct = load_rtstruct(s.files[0])
        elif rtdose is None and s.modality == "RTDOSE" and s.files:
            rtdose = load_rtdose(s.files[0])

    case_ref = CaseRef(case_id=args.case_id, timepoint="tp0")
    overlays: dict[str, StudioOverlay] = {}
    dvh_curves: dict[str, Any] = {}
    ref_mask = None
    manifest = build_case_manifest(ct, case=case_ref)

    if rtstruct is not None or rtdose is not None:
        aligned = align_rt_case(ct, rtstruct=rtstruct, rtdose=rtdose)
        dvh_curves = dict(aligned.dvhs)
        if aligned.masks:
            first_roi = sorted(aligned.masks)[0]
            ref_mask = aligned.masks[first_roi]
        if aligned.dose is not None:
            overlays["dose"] = StudioOverlay(
                label="Aligned RTDOSE (Gy)",
                image=aligned.dose,
                kind="dose",
                colormap="turbo",
                baseline_description="Resampled RTDOSE aligned to planning CT grid",
            )
        manifest = aligned.build_manifest(case=case_ref)

    geom = ct.image.geometry
    bundle = StudioCaseBundle(
        case_id=case_ref.case_id,
        image=ct.image,
        reference_mask=ref_mask,
        overlay_map=overlays["dose"].image if "dose" in overlays else None,
        overlay_label=overlays["dose"].label if "dose" in overlays else "",
        subgroup="dicom_import",
        metrics={
            "n_slices": float(geom.shape[0]),
            "n_rois": float(len(dvh_curves)),
        },
        overlays=overlays,
        modalities_present={
            "ct": True,
            "rtstruct": rtstruct is not None,
            "rtdose": rtdose is not None,
        },
        timepoint="tp0",
        notes=f"Orientation {geom.orientation_codes} ({geom.coordinate_system})",
    )
    run_m = build_run_manifest(
        run_id=f"studio_{case_ref.case_id}",
        workflow="studio.dicom_inspect",
        status="completed",
        input_digests={"ct_source_files_sha256": ct.source_files_sha256},
        outputs={"shape": list(geom.shape), "n_dvhs": len(dvh_curves)},
    )
    return StudioSession(
        title=f"PyNumbra Studio — {case_ref.case_id}",
        cases={case_ref.case_id: bundle},
        dvh_curves=dvh_curves,
        manifests=(run_m,),
        case_manifests=(manifest,),
    )


def _handle_studio(args: argparse.Namespace) -> int:
    if args.dicom_dir is not None:
        session = _build_dicom_studio_session(args)
    elif args.session is not None:
        session = StudioSession.load(args.session)
    else:
        session = build_demo_session()
    if args.export_demo is not None:
        out_dir = session.save(args.export_demo)
        print(f"Exported PyNumbra Studio session to {out_dir}")
        return 0
    serve_studio(
        session,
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
