# SPDX-License-Identifier: Apache-2.0
"""Reproducible, fail-closed publication bundle orchestrator.

Assembles deterministic ``tables/``, ``figures/``, ``checklists/``,
``report.{md,json}``, ``privacy_gate.json``, and ``run_manifest.json`` bundles
inside a staging directory, runs the outbound privacy gate before committing to
the target output directory, and records SHA-256 digests of every emitted file
plus an optional upstream ``deid_receipt_sha256`` provenance hook for future
Phase 2 de-identification workflows.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from pynumbra.artifacts.hashing import aggregate_sha256, sha256_file
from pynumbra.artifacts.manifest import write_json_atomic
from pynumbra.artifacts.privacy_gate import (
    PrivacyGateConfig,
    PrivacyGateResult,
    audit_export_privacy,
)
from pynumbra.artifacts.report import AuditReport, ChecklistItem
from pynumbra.artifacts.run_manifest import RunManifest, build_run_manifest, write_run_manifest
from pynumbra.artifacts.tables import (
    PublicationTable,
    build_table1_cohort_summary,
    build_table2_evaluation_summary,
    export_publication_table,
)
from pynumbra.core.findings import Finding
from pynumbra.core.identity import validate_identifier
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "FigureRendererFn",
    "PublishedBundleResult",
    "load_and_verify_deid_receipt",
    "publish_audit_bundle",
]

FigureRendererFn = Callable[[Path, AuditReport, dict[str, Any]], Mapping[str, Path]]

_CHECKLIST_SLUGS: tuple[tuple[str, str], ...] = (
    ("TRIPOD+AI", "tripod_ai"),
    ("CLAIM", "claim_2024"),
    ("FUTURE-AI", "future_ai"),
    ("PROBAST+AI", "probast_ai"),
)

_SAFE_RECEIPT_SUMMARY_KEYS: tuple[str, ...] = (
    "schema",
    "schema_version",
    "status",
    "policy_version",
    "n_cases",
    "n_series",
    "n_files",
    "n_patients",
    "vault_digest",
)
_RECEIPT_COUNT_KEYS: frozenset[str] = frozenset({"n_cases", "n_series", "n_files", "n_patients"})


def _reject_json_constant(token: str) -> Any:
    raise InputError(f"Non-standard JSON constant {token!r} is not allowed in deid_receipt.")


def _write_text_atomic(payload: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _safe_run_id(raw: str) -> str:
    candidate = f"publish_{raw}"[:64].rstrip("._-")
    if not candidate or not candidate[0].isalnum():
        candidate = "publish_bundle"
    return validate_identifier("run_id", candidate)


def _checklist_csv(items: Sequence[ChecklistItem]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "framework",
            "item_id",
            "title",
            "status",
            "machine_verifiable",
            "evidence_sections",
            "finding_codes",
            "rationale",
        ]
    )
    for item in items:
        writer.writerow(
            [
                item.framework,
                item.item_id,
                item.title,
                item.status,
                "true" if item.machine_verifiable else "false",
                ";".join(item.evidence_sections),
                ";".join(item.finding_codes),
                item.rationale,
            ]
        )
    return buf.getvalue()


def _checklist_markdown(title: str, items: Sequence[ChecklistItem]) -> str:
    lines = [
        f"# {title} Reporting Checklist",
        "",
        "| Item | Title | Status | Machine Verifiable | Evidence | Findings | Rationale |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in items:
        ev = ", ".join(item.evidence_sections) if item.evidence_sections else "none"
        fc = ", ".join(item.finding_codes) if item.finding_codes else "none"
        t_clean = item.title.replace("|", "\\|").replace("\n", " ")
        r_clean = item.rationale.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{item.item_id}` | {t_clean} | `{item.status}` | "
            f"{'yes' if item.machine_verifiable else 'no'} | {ev} | {fc} | {r_clean} |"
        )
    if not items:
        lines.append(
            "| (none) | No items recorded for this framework | N/A | N/A | N/A | N/A | N/A |"
        )
    lines.append("")
    return "\n".join(lines)


def load_and_verify_deid_receipt(
    receipt: str | Path | Mapping[str, Any],
    *,
    privacy_config: PrivacyGateConfig | None = None,
) -> tuple[str, dict[str, Any]]:
    """Load, hash, and privacy-verify an optional upstream ``deid_receipt`` JSON hook.

    Never echoes raw filesystem paths or raw PHI values into returned summaries
    or error messages. Designed so future Phase 2 ``pynumbra deid`` outputs plug
    into publication bundle provenance without schema breaking changes.

    Parameters
    ----------
    receipt : str | pathlib.Path | Mapping[str, Any]
        Path to a ``deid_receipt.json`` file or an already-parsed mapping.
    privacy_config : PrivacyGateConfig | None, optional
        Privacy gate configuration used to scan the receipt payload.

    Returns
    -------
    tuple[str, dict[str, Any]]
        ``(sha256_hex, sanitized_summary)``.
    """
    payload: Mapping[str, Any]
    if isinstance(receipt, Mapping):
        payload = receipt
        try:
            canonical = json.dumps(
                dict(payload),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise InputError(f"Invalid non-RFC-8259 value in deid_receipt: {exc}") from exc
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    else:
        path = Path(receipt)
        if not path.exists():
            raise InputError("deid_receipt file does not exist.")
        if path.is_dir():
            raise InputError("deid_receipt path is a directory.")
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            detail = exc.strerror or type(exc).__name__
            raise InputError(f"Could not read deid_receipt file: {detail}.") from exc
        digest = hashlib.sha256(raw_bytes).hexdigest()
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InputError("deid_receipt file is not valid UTF-8 JSON.") from exc
        try:
            parsed = json.loads(raw_text, parse_constant=_reject_json_constant)
        except json.JSONDecodeError as exc:
            raise InputError(f"Invalid JSON in deid_receipt file: {exc.msg}") from exc
        if not isinstance(parsed, Mapping):
            raise InputError("deid_receipt JSON must be a JSON object.")
        payload = cast(Mapping[str, Any], parsed)

    # Verify the full receipt contains no forbidden PHI keys, raw UIDs, dates, or paths.
    audit_export_privacy(
        {"deid_receipt": dict(payload)},
        config=privacy_config or PrivacyGateConfig(strict=True),
        strict=True,
    )

    summary: dict[str, Any] = {"deid_receipt_sha256": digest}
    for key in _SAFE_RECEIPT_SUMMARY_KEYS:
        if key in payload:
            val = payload[key]
            if key in _RECEIPT_COUNT_KEYS:
                if isinstance(val, bool) or type(val) is not int or val < 0:
                    raise InputError(
                        f"deid_receipt.{key} must be a non-negative integer; got {val!r}."
                    )
                summary[key] = val
            elif val is None or isinstance(val, (str, bool, int)):
                summary[key] = val
    return digest, summary


@dataclass(frozen=True, slots=True)
class PublishedBundleResult:
    """Immutable receipt describing a published, privacy-gated audit bundle.

    Parameters
    ----------
    output_dir : pathlib.Path
        Final destination directory containing the committed bundle.
    manifest_path : pathlib.Path
        Path to ``run_manifest.json`` inside ``output_dir``.
    privacy_gate_path : pathlib.Path
        Path to ``privacy_gate.json`` inside ``output_dir``.
    report_json_path : pathlib.Path
        Path to ``report.json`` inside ``output_dir``.
    report_markdown_path : pathlib.Path
        Path to ``report.md`` inside ``output_dir``.
    files : Mapping[str, str]
        Mapping from relative POSIX file path to SHA-256 hex digest for every
        emitted bundle file (excluding ``run_manifest.json`` itself).
    privacy_gate : PrivacyGateResult
        Final outbound privacy-gate audit result.
    manifest : RunManifest
        Deterministic run manifest written to ``run_manifest.json``.
    deid_receipt_sha256 : str | None
        Optional SHA-256 digest of verified upstream ``deid_receipt``.
    """

    output_dir: Path
    manifest_path: Path
    privacy_gate_path: Path
    report_json_path: Path
    report_markdown_path: Path
    files: Mapping[str, str]
    privacy_gate: PrivacyGateResult
    manifest: RunManifest
    deid_receipt_sha256: str | None = None


def _hash_bundle_files(root: Path, *, exclude: frozenset[str] = frozenset()) -> dict[str, str]:
    digests: dict[str, str] = {}
    for item in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        if not item.is_file():
            continue
        rel = item.relative_to(root).as_posix()
        if rel in exclude:
            continue
        digests[rel] = sha256_file(item)
    return digests


def _commit_staged_dir(staging: Path, target: Path, *, overwrite: bool) -> None:
    if target.exists():
        if not target.is_dir():
            raise InputError(f"Bundle destination exists and is not a directory: {target}")
        if not overwrite:
            raise InputError(f"Bundle destination already exists (pass overwrite=True): {target}")
        backup = Path(tempfile.mkdtemp(prefix=f".{target.name}.bak.", dir=target.parent))
        # Remove empty temp dir so rename succeeds cleanly on POSIX.
        backup.rmdir()
        target.rename(backup)
        try:
            staging.rename(target)
        except Exception:
            if backup.exists() and not target.exists():
                backup.rename(target)
            raise
        shutil.rmtree(backup, ignore_errors=True)
    else:
        staging.rename(target)


def publish_audit_bundle(
    report: AuditReport,
    output_dir: str | Path,
    *,
    table1: PublicationTable | None = None,
    table2: PublicationTable | None = None,
    extra_tables: Mapping[str, PublicationTable] | None = None,
    table_formats: Sequence[str] = ("csv", "md", "tex"),
    figure_formats: Sequence[str] = ("svg", "pdf", "png"),
    journal_preset: str = "single_column",
    small_cell_k: int | None = None,
    skip_figures: bool = False,
    figure_renderer: FigureRendererFn | None = None,
    privacy_config: PrivacyGateConfig | None = None,
    deid_receipt: str | Path | Mapping[str, Any] | None = None,
    overwrite: bool = False,
    run_id: str | None = None,
) -> PublishedBundleResult:
    """Publish a deterministic, privacy-gated research audit bundle atomically.

    Writes all artifacts to a temporary staging directory first, executes the
    outbound privacy gate across structured objects and every emitted text/SVG
    file, and commits to ``output_dir`` only after passing. If ``strict=True``
    blocks any leak violation, ``output_dir`` is never created or modified.

    Parameters
    ----------
    report : AuditReport
        Compiled audit report backing reports, checklists, and default tables.
    output_dir : str | pathlib.Path
        Target directory for the committed publication bundle.
    table1 : PublicationTable | None, optional
        Optional pre-built Table 1. When omitted and ``report.sections`` contains
        ``"cohort_audit"``, Table 1 is generated automatically.
    table2 : PublicationTable | None, optional
        Optional pre-built Table 2. When omitted, generated from ``report``.
    extra_tables : Mapping[str, PublicationTable] | None, optional
        Optional additional named publication tables.
    table_formats : Sequence[str], optional
        Table export formats (subset of ``csv``, ``md``, ``tex``, ``docx``).
    figure_formats : Sequence[str], optional
        Figure export formats passed to ``figure_renderer``.
    journal_preset : str, optional
        Journal width preset passed to ``figure_renderer``.
    small_cell_k : int, optional
        Small-cell suppression threshold (``0`` disables suppression).
    skip_figures : bool, optional
        When ``True``, skip invoking ``figure_renderer`` (core-only mode).
    figure_renderer : FigureRendererFn | None, optional
        Optional callback rendering figures into ``figures_dir``. Keeps
        ``pynumbra.artifacts`` strictly decoupled from ``pynumbra.viz``.
    privacy_config : PrivacyGateConfig | None, optional
        Optional outbound privacy-gate configuration. Defaults to strict mode
        with ``small_cell_k=small_cell_k``.
    deid_receipt : str | pathlib.Path | Mapping[str, Any] | None, optional
        Optional upstream de-identification receipt (Phase 2 provenance hook).
    overwrite : bool, optional
        Allow replacing an existing bundle directory atomically.
    run_id : str | None, optional
        Optional pseudonymous run identifier for ``run_manifest.json``.

    Returns
    -------
    PublishedBundleResult
        Bundle paths, SHA-256 digests, privacy-gate result, and run manifest.
    """
    if not isinstance(cast(Any, report), AuditReport):
        raise ContractViolationError("report must be an AuditReport instance.")
    if small_cell_k is not None and (
        isinstance(small_cell_k, bool) or type(small_cell_k) is not int or small_cell_k < 0
    ):
        raise InputError(f"small_cell_k must be a non-negative integer; got {small_cell_k!r}.")

    if (
        privacy_config is not None
        and small_cell_k is not None
        and small_cell_k != privacy_config.small_cell_k
    ):
        raise InputError(
            f"Conflicting small_cell_k ({small_cell_k}) and "
            f"privacy_config.small_cell_k ({privacy_config.small_cell_k}); "
            "specify matching values or omit small_cell_k."
        )
    effective_k = (
        privacy_config.small_cell_k
        if privacy_config is not None
        else (5 if small_cell_k is None else small_cell_k)
    )

    target = Path(output_dir).resolve()
    if target.exists():
        if not target.is_dir():
            raise InputError(f"Bundle destination exists and is not a directory: {target}")
        if not overwrite:
            raise InputError(f"Bundle destination already exists (pass overwrite=True): {target}")

    cfg = (
        privacy_config
        if privacy_config is not None
        else PrivacyGateConfig(small_cell_k=effective_k, strict=True)
    )

    deid_digest: str | None = None
    deid_summary: dict[str, Any] | None = None
    if deid_receipt is not None:
        deid_digest, deid_summary = load_and_verify_deid_receipt(deid_receipt, privacy_config=cfg)

    # Pre-check report payload before staging anything on disk.
    audit_export_privacy(
        report.to_dict(),
        config=cfg,
        strict=cfg.strict,
    )

    resolved_table1 = table1
    if resolved_table1 is None and "cohort_audit" in report.sections:
        resolved_table1 = build_table1_cohort_summary(
            report.sections["cohort_audit"],
            small_cell_k=effective_k,
        )
    resolved_table2 = table2 or build_table2_evaluation_summary(report, small_cell_k=effective_k)

    tables_to_write: dict[str, PublicationTable] = {}
    if resolved_table1 is not None:
        tables_to_write["table1_cohort_summary"] = resolved_table1
    tables_to_write["table2_evaluation_summary"] = resolved_table2
    if extra_tables is not None:
        for stem, tbl in sorted(extra_tables.items()):
            validate_identifier("extra_tables stem", stem)
            tables_to_write[stem] = tbl

    target.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=".pynumbra_publish_", dir=target.parent))
    try:
        tables_dir = staging_root / "tables"
        figures_dir = staging_root / "figures"
        checklists_dir = staging_root / "checklists"
        tables_dir.mkdir()
        figures_dir.mkdir()
        checklists_dir.mkdir()

        # 1. Export tables.
        all_table_findings: list[Finding] = []
        suppressed_cells = 0
        comp_risks: list[str] = []
        for stem, tbl in sorted(tables_to_write.items()):
            export_publication_table(
                tbl,
                tables_dir,
                stem=stem,
                formats=table_formats,
                overwrite=True,
            )
            all_table_findings.extend(tbl.findings)
            suppressed_cells += tbl.suppressed_cell_count
            for f in tbl.findings:
                if f.code == "privacy_complementary_suppression_risk":
                    comp_risks.append(f.message)

        # 2. Export figures via injectable renderer (keeps artifacts/ free of viz/).
        figure_context: dict[str, Any] = {
            "figure_formats": tuple(figure_formats),
            "journal_preset": journal_preset,
            "small_cell_k": effective_k,
            "privacy_config": cfg,
        }
        if not skip_figures and figure_renderer is not None:
            figure_renderer(figures_dir, report, figure_context)

        # 3. Export reporting checklists grouped by framework.
        for match_prefix, slug in _CHECKLIST_SLUGS:
            subset = [
                item
                for item in report.checklist
                if item.framework.upper().startswith(match_prefix.upper())
            ]
            _write_text_atomic(
                _checklist_markdown(match_prefix, subset),
                checklists_dir / f"{slug}.md",
            )
            _write_text_atomic(
                _checklist_csv(subset),
                checklists_dir / f"{slug}.csv",
            )
        write_json_atomic(
            json.dumps(
                [item.to_dict() for item in report.checklist],
                sort_keys=True,
                indent=2,
                ensure_ascii=True,
                allow_nan=False,
            )
            + "\n",
            checklists_dir / "checklist_all.json",
            overwrite=True,
        )

        # 4. Export report.json and report.md.
        write_json_atomic(report.to_json(), staging_root / "report.json", overwrite=True)
        _write_text_atomic(report.to_markdown(), staging_root / "report.md")

        # 5. Full outbound privacy scan over all emitted text/SVG files + metadata.
        staged_files_map: dict[str, Path] = {
            p.relative_to(staging_root).as_posix(): p
            for p in sorted(
                staging_root.rglob("*"), key=lambda x: x.relative_to(staging_root).as_posix()
            )
            if p.is_file()
        }
        table_payloads = {
            name: [list(tbl.headers), *[list(r) for r in tbl.rows]]
            for name, tbl in tables_to_write.items()
        }
        captions = {name: tbl.caption for name, tbl in tables_to_write.items() if tbl.caption}
        privacy_result = audit_export_privacy(
            {
                "report": report.to_dict(),
                "deid_receipt_summary": deid_summary,
            },
            config=cfg,
            tables=table_payloads,
            captions=captions,
            paths=staged_files_map,
            complementary_risks=comp_risks,
            suppressed_cell_count=suppressed_cells,
            strict=cfg.strict,
        )

        # 6. Write privacy_gate.json.
        write_json_atomic(
            privacy_result.to_json(),
            staging_root / "privacy_gate.json",
            overwrite=True,
        )

        # 7. Compute SHA-256 digests of every emitted file and write run_manifest.json.
        file_digests = _hash_bundle_files(staging_root, exclude=frozenset({"run_manifest.json"}))
        input_digests: dict[str, str] = {
            "audit_report_content_digest": report.content_digest(),
        }
        if deid_digest is not None:
            input_digests["deid_receipt_sha256"] = deid_digest

        params: dict[str, Any] = {
            "table_formats": list(table_formats),
            "figure_formats": list(figure_formats),
            "journal_preset": journal_preset,
            "small_cell_k": effective_k,
            "skip_figures": bool(skip_figures),
            "privacy_gate_strict": cfg.strict,
        }
        if deid_summary is not None:
            params["deid_receipt_summary"] = deid_summary

        manifest = build_run_manifest(
            run_id=validate_identifier("run_id", run_id)
            if run_id is not None
            else _safe_run_id(report.report_id),
            workflow="artifacts.publish_audit_bundle",
            status="completed",
            input_digests=input_digests,
            parameters=params,
            outputs={
                "bundle_files": file_digests,
                "bundle_aggregate_sha256": aggregate_sha256(file_digests.values()),
                "n_files": len(file_digests),
                "privacy_gate_passed": privacy_result.passed,
                "small_cell_k": effective_k,
                "deid_receipt_sha256": deid_digest,
            },
            findings=(*report.findings, *all_table_findings, *privacy_result.findings),
        )
        write_run_manifest(manifest, staging_root / "run_manifest.json", overwrite=True)

        # 8. Atomically commit staging directory to final destination.
        _commit_staged_dir(staging_root, target, overwrite=overwrite)
    except Exception:
        if staging_root.exists():
            shutil.rmtree(staging_root, ignore_errors=True)
        raise

    return PublishedBundleResult(
        output_dir=target,
        manifest_path=target / "run_manifest.json",
        privacy_gate_path=target / "privacy_gate.json",
        report_json_path=target / "report.json",
        report_markdown_path=target / "report.md",
        files=file_digests,
        privacy_gate=privacy_result,
        manifest=manifest,
        deid_receipt_sha256=deid_digest,
    )
