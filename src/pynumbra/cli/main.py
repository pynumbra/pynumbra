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
from pynumbra.core.geometry import GeometryTolerance
from pynumbra.core.identity import CaseRef
from pynumbra.errors import InputError, PyNumbraError
from pynumbra.imaging.ct import CTSeries, build_case_manifest, load_ct_series
from pynumbra.imaging.dicom_discovery import discover_dicom_series
from pynumbra.imaging.synthetic import SyntheticCTSpec, write_synthetic_ct_series
from pynumbra.imaging.tcia import (
    TCIA_DATA_POLICY_URL,
    download_tcia_manifest,
    is_tcia_manifest,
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
        if args.command == "tcia" and args.tcia_command == "download":
            return _handle_tcia_download(args)
    except PyNumbraError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    return 2
