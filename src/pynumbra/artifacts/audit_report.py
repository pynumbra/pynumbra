# SPDX-License-Identifier: Apache-2.0
"""Publication-grade TRIPOD+AI / CLAIM / FUTURE-AI provenance AuditReport exporter."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pynumbra.core.findings import Finding
from pynumbra.errors import InputError

__all__ = [
    "AUDIT_REPORT_SCHEMA",
    "AUDIT_REPORT_SCHEMA_VERSION",
    "AuditChecklistItem",
    "AuditMetricRow",
    "AuditReport",
    "build_audit_report",
    "write_audit_report",
]

AUDIT_REPORT_SCHEMA = "pynumbra.audit_report"
AUDIT_REPORT_SCHEMA_VERSION = "1.0.0"

ChecklistStatus = Literal["passed", "failed", "unverified"]


@dataclass(frozen=True, slots=True)
class AuditChecklistItem:
    """One automated reporting-guideline checklist entry."""

    guideline: Literal["TRIPOD+AI (2024)", "CLAIM (2024)", "FUTURE-AI (2025)"]
    item_id: str
    criterion: str
    status: ChecklistStatus
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize checklist item to a strict JSON dictionary."""
        return {
            "guideline": self.guideline,
            "item_id": self.item_id,
            "criterion": self.criterion,
            "status": self.status,
            "evidence": self.evidence,
        }


def _md_cell(text: str) -> str:
    """Escape Markdown table pipe characters and newlines."""
    return str(text).replace("|", "\\|").replace("\n", " ")


@dataclass(frozen=True, slots=True)
class AuditMetricRow:
    """One manuscript-ready metric row (overall or site-stratified)."""

    scope: str
    metric_name: str
    value: float | None
    ci_low: float | None = None
    ci_high: float | None = None
    n_samples: int | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        """Validate that all numeric fields are finite when provided."""
        for fname in ("value", "ci_low", "ci_high"):
            raw = getattr(self, fname)
            if raw is None:
                continue
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise InputError(f"AuditMetricRow.{fname} must be finite numeric or None.")
            fval = float(raw)
            if not math.isfinite(fval):
                raise InputError(f"AuditMetricRow.{fname} must be finite, got {raw!r}.")
            object.__setattr__(self, fname, fval)

    def to_dict(self) -> dict[str, Any]:
        """Serialize metric row to a strict JSON dictionary."""
        return {
            "scope": self.scope,
            "metric_name": self.metric_name,
            "value": self.value,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n_samples": self.n_samples,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Deterministic, identifier-free manuscript audit report linked to RunManifest digests."""

    schema: str
    schema_version: str
    report_title: str
    run_manifest_digests: tuple[str, ...]
    split_digest_sha256: str | None
    data_integrity_digest_sha256: str | None
    metrics: tuple[AuditMetricRow, ...]
    findings: tuple[Finding, ...]
    checklist: tuple[AuditChecklistItem, ...]
    report_digest_sha256: str
    metadata: dict[str, Any]
    is_synthetic_demo: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete audit report to a strict RFC-8259 JSON dictionary."""
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "report_title": self.report_title,
            "report_digest_sha256": self.report_digest_sha256,
            "is_synthetic_demo": bool(self.is_synthetic_demo),
            "run_manifest_digests": list(self.run_manifest_digests),
            "split_digest_sha256": self.split_digest_sha256,
            "data_integrity_digest_sha256": self.data_integrity_digest_sha256,
            "metrics": [m.to_dict() for m in self.metrics],
            "findings": [f.to_dict() for f in self.findings],
            "checklist": [c.to_dict() for c in self.checklist],
            "metadata": dict(sorted(self.metadata.items())),
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Render deterministic strict JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)

    def to_csv(self) -> str:
        """Render tidy CSV containing both metric rows and guideline checklist rows."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "section",
                "scope_or_guideline",
                "key",
                "value_or_status",
                "ci_low",
                "ci_high",
                "n_samples",
                "evidence_or_notes",
            ]
        )
        for m in self.metrics:
            writer.writerow(
                [
                    "metric",
                    m.scope,
                    m.metric_name,
                    "" if m.value is None else f"{m.value:.6g}",
                    "" if m.ci_low is None else f"{m.ci_low:.6g}",
                    "" if m.ci_high is None else f"{m.ci_high:.6g}",
                    "" if m.n_samples is None else str(m.n_samples),
                    m.notes,
                ]
            )
        for c in self.checklist:
            writer.writerow(
                [
                    "checklist",
                    c.guideline,
                    c.item_id,
                    c.status,
                    "",
                    "",
                    "",
                    f"{c.criterion} | {c.evidence}",
                ]
            )
        for f in self.findings:
            writer.writerow(["finding", f.severity, f.code, f.severity, "", "", "", f.message])
        return buf.getvalue()

    def to_markdown(self) -> str:
        """Render publication-ready Markdown summary with provenance tables and checklist."""
        passed = sum(1 for c in self.checklist if c.status == "passed")
        failed = sum(1 for c in self.checklist if c.status == "failed")
        unver = sum(1 for c in self.checklist if c.status == "unverified")
        lines = [
            f"# {self.report_title}",
            "",
            "> **Research Use Only** — Deterministic, identifier-free audit artifact.",
            "",
            "## Provenance Digests",
            "",
            f"- **Report schema:** `{self.schema}` v`{self.schema_version}`",
            f"- **Synthetic demo fixture:** `{str(bool(self.is_synthetic_demo)).lower()}`",
            f"- **Report digest (SHA-256):** `{self.report_digest_sha256}`",
            f"- **Split digest (SHA-256):** `{self.split_digest_sha256 or 'unverified'}`",
            f"- **Cohort integrity digest (SHA-256):** "
            f"`{self.data_integrity_digest_sha256 or 'unverified'}`",
            f"- **RunManifest digests ({len(self.run_manifest_digests)}):** "
            + (
                ", ".join(f"`{d[:16]}...`" for d in self.run_manifest_digests)
                if self.run_manifest_digests
                else "none linked"
            ),
            "",
            "## Summary Metric Table",
            "",
        ]
        if self.metrics:
            lines.append("| Scope | Metric | Value | 95% CI | N | Notes |")
            lines.append("| --- | --- | ---: | --- | ---: | --- |")
            for m in self.metrics:
                v_str = f"{m.value:.4f}" if m.value is not None else "n/a"
                ci_str = (
                    f"[{m.ci_low:.4f}, {m.ci_high:.4f}]"
                    if m.ci_low is not None and m.ci_high is not None
                    else "—"
                )
                n_str = str(m.n_samples) if m.n_samples is not None else "—"
                lines.append(
                    f"| `{_md_cell(m.scope)}` | `{_md_cell(m.metric_name)}` | {v_str} | {ci_str} | "
                    f"{n_str} | {_md_cell(m.notes)} |"
                )
        else:
            lines.append("No metric rows provided.")

        lines.extend(
            [
                "",
                "## Reporting-Guideline Checklist",
                "",
                f"Summary: **{passed} passed**, **{failed} failed**, **{unver} unverified**.",
                "",
                "| Guideline | Item | Status | Criterion | Evidence |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for c in self.checklist:
            lines.append(
                f"| {_md_cell(c.guideline)} | `{_md_cell(c.item_id)}` | "
                f"**{c.status.upper()}** | {_md_cell(c.criterion)} | {_md_cell(c.evidence)} |"
            )

        lines.extend(["", "## Findings & Alerts", ""])
        if not self.findings:
            lines.append("No warning or error findings recorded.")
        else:
            for f in self.findings:
                lines.append(f"- **[{f.severity.upper()}] `{f.code}`:** {f.message}")
        lines.append("")
        return "\n".join(lines)


def _auto_checklist(
    *,
    run_manifest_digests: Sequence[str],
    split_digest_sha256: str | None,
    data_integrity_digest_sha256: str | None,
    metrics: Sequence[AuditMetricRow],
    findings: Sequence[Finding],
    has_calibration: bool,
    has_recalibration: bool,
    has_site_stratified: bool,
    has_signal_audit: bool,
    has_attribution_sanity: bool,
    has_perturbation_qa: bool,
    has_decision_curve: bool,
    is_synthetic_demo: bool,
    has_model_eval_manifest: bool | None = None,
) -> tuple[AuditChecklistItem, ...]:
    finding_codes = {f.code for f in findings}
    blocking_set = {
        "duplicate_record_ids",
        "collapsed_patient_ids_detected",
        "cross_site_patient_overlap",
    }
    error_codes = sorted(finding_codes & blocking_set)
    has_ci = any(m.ci_low is not None and m.ci_high is not None for m in metrics)
    integrity_failed = bool(error_codes)

    items: list[AuditChecklistItem] = [
        AuditChecklistItem(
            guideline="TRIPOD+AI (2024)",
            item_id="TRIPOD-9a",
            criterion="Data integrity & duplicate/leakage audit prior to modeling",
            status=(
                "failed"
                if integrity_failed
                else ("passed" if data_integrity_digest_sha256 is not None else "unverified")
            ),
            evidence=(
                f"Blocking findings: {error_codes}"
                if integrity_failed
                else (
                    f"Cohort integrity digest {data_integrity_digest_sha256[:12]}..."
                    if data_integrity_digest_sha256
                    else "No CohortIntegrityReport linked."
                )
            ),
        ),
        AuditChecklistItem(
            guideline="TRIPOD+AI (2024)",
            item_id="TRIPOD-14",
            criterion="Discrimination & uncertainty reported with confidence intervals",
            status="passed" if has_ci else "unverified",
            evidence=(
                "At least one metric carries bootstrap CI bounds."
                if has_ci
                else "No CI bounds attached to summary metric rows."
            ),
        ),
        AuditChecklistItem(
            guideline="TRIPOD+AI (2024)",
            item_id="TRIPOD-16",
            criterion="Calibration (O/E, CITL, slope) and recalibration evaluated",
            status="passed" if (has_calibration and has_recalibration) else "unverified",
            evidence=(
                "Both raw calibration (O/E/CITL/slope) and out-of-sample recalibration present."
                if (has_calibration and has_recalibration)
                else (
                    "Raw calibration present; recalibration artifact not linked."
                    if has_calibration
                    else "Calibration metrics not linked."
                )
            ),
        ),
        AuditChecklistItem(
            guideline="TRIPOD+AI (2024)",
            item_id="TRIPOD-17",
            criterion="Clinical utility evaluated via Decision Curve Analysis",
            status="passed" if has_decision_curve else "unverified",
            evidence=(
                "Decision Curve Analysis net benefit included."
                if has_decision_curve
                else "No DCA curve linked."
            ),
        ),
        AuditChecklistItem(
            guideline="CLAIM (2024)",
            item_id="CLAIM-21",
            criterion="Deterministic split digest recorded with patient/site isolation",
            status=(
                "failed"
                if "cross_site_patient_overlap" in finding_codes
                else ("passed" if split_digest_sha256 is not None else "unverified")
            ),
            evidence=(
                f"Split digest {split_digest_sha256[:12]}..."
                if split_digest_sha256
                else "No split plan digest linked."
            ),
        ),
        AuditChecklistItem(
            guideline="CLAIM (2024)",
            item_id="CLAIM-28",
            criterion="Reproducible RunManifest SHA-256 digests attached",
            status="passed" if len(run_manifest_digests) > 0 else "unverified",
            evidence=(
                (
                    f"{len(run_manifest_digests)} model-evaluation RunManifest digest(s) attached."
                    if has_model_eval_manifest is True
                    else (
                        f"{len(run_manifest_digests)} session/ingestion RunManifest digest(s) "
                        "attached (no model-evaluation RunManifest)."
                        if has_model_eval_manifest is False
                        else f"{len(run_manifest_digests)} RunManifest digest(s) attached."
                    )
                )
                if run_manifest_digests
                else "No RunManifest digest attached."
            ),
        ),
        AuditChecklistItem(
            guideline="CLAIM (2024)",
            item_id="CLAIM-37",
            criterion="Multi-site subgroup/external generalization reported",
            status="passed" if has_site_stratified else "unverified",
            evidence=(
                "Site-stratified evaluation rows present."
                if has_site_stratified
                else "Only single/pooled scope provided."
            ),
        ),
        AuditChecklistItem(
            guideline="FUTURE-AI (2025)",
            item_id="FUTURE-T1",
            criterion="Shortcut & scanner-bias risk audited (label-conditioned)",
            status="passed" if has_signal_audit else "unverified",
            evidence=(
                "Label-conditioned signal audit results linked."
                if has_signal_audit
                else "Signal audit not executed/linked."
            ),
        ),
        AuditChecklistItem(
            guideline="FUTURE-AI (2025)",
            item_id="FUTURE-E1",
            criterion="Explainability verified via randomization sanity & faithfulness checks",
            status="passed" if has_attribution_sanity else "unverified",
            evidence=(
                "Attribution sanity/faithfulness audit linked."
                if has_attribution_sanity
                else "Attribution sanity/faithfulness not linked."
            ),
        ),
        AuditChecklistItem(
            guideline="FUTURE-AI (2025)",
            item_id="FUTURE-R1",
            criterion="Contour/input perturbation stability audited in physical units",
            status="passed" if has_perturbation_qa else "unverified",
            evidence=(
                "Physical-mm contour perturbation QA linked."
                if has_perturbation_qa
                else "Perturbation stability QA not linked."
            ),
        ),
    ]
    n_upstream_total = len(items)
    n_upstream_unverified = sum(1 for item in items if item.status == "unverified")
    if error_codes:
        g1_status: ChecklistStatus = "failed"
        g1_evidence = f"Error findings present: {error_codes}"
    elif n_upstream_unverified > 0:
        g1_status = "unverified"
        demo_note = " (synthetic demo fixture disclosed)" if is_synthetic_demo else ""
        g1_evidence = (
            f"0 errors among checked items; {n_upstream_unverified} of {n_upstream_total} "
            f"upstream gates unverified{demo_note}."
        )
    else:
        g1_status = "passed"
        g1_evidence = (
            "Zero error findings; all upstream gates verified (synthetic demo fixture disclosed)."
            if is_synthetic_demo
            else "Zero error findings; all upstream gates verified."
        )
    items.append(
        AuditChecklistItem(
            guideline="FUTURE-AI (2025)",
            item_id="FUTURE-G1",
            criterion="No unresolved error-level audit findings; provenance disclosed",
            status=g1_status,
            evidence=g1_evidence,
        )
    )
    return tuple(items)


def build_audit_report(
    *,
    report_title: str = "PyNumbra Model & Cohort Audit Report",
    run_manifest_digests: Sequence[str] = (),
    split_digest_sha256: str | None = None,
    data_integrity_digest_sha256: str | None = None,
    metrics: Sequence[AuditMetricRow] = (),
    findings: Sequence[Finding] = (),
    has_calibration: bool = False,
    has_recalibration: bool = False,
    has_site_stratified: bool = False,
    has_signal_audit: bool = False,
    has_attribution_sanity: bool = False,
    has_perturbation_qa: bool = False,
    has_decision_curve: bool = False,
    is_synthetic_demo: bool = False,
    has_model_eval_manifest: bool | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> AuditReport:
    """Compile a deterministic, identifier-free :class:`AuditReport` with checklists."""
    if not report_title.strip():
        raise InputError("report_title must be non-empty.")
    clean_digests = tuple(sorted({str(d).strip() for d in run_manifest_digests if str(d).strip()}))
    meta_dict = dict(metadata) if metadata is not None else {}
    meta_dict["is_synthetic_demo"] = bool(is_synthetic_demo)

    checklist = _auto_checklist(
        run_manifest_digests=clean_digests,
        split_digest_sha256=split_digest_sha256,
        data_integrity_digest_sha256=data_integrity_digest_sha256,
        metrics=metrics,
        findings=findings,
        has_calibration=has_calibration,
        has_recalibration=has_recalibration,
        has_site_stratified=has_site_stratified,
        has_signal_audit=has_signal_audit,
        has_attribution_sanity=has_attribution_sanity,
        has_perturbation_qa=has_perturbation_qa,
        has_decision_curve=has_decision_curve,
        is_synthetic_demo=is_synthetic_demo,
        has_model_eval_manifest=has_model_eval_manifest,
    )

    canonical_payload = {
        "schema": AUDIT_REPORT_SCHEMA,
        "schema_version": AUDIT_REPORT_SCHEMA_VERSION,
        "report_title": report_title.strip(),
        "is_synthetic_demo": bool(is_synthetic_demo),
        "run_manifest_digests": list(clean_digests),
        "split_digest_sha256": split_digest_sha256,
        "data_integrity_digest_sha256": data_integrity_digest_sha256,
        "metrics": [m.to_dict() for m in metrics],
        "findings": [f.to_dict() for f in findings],
        "checklist": [c.to_dict() for c in checklist],
        "metadata": dict(sorted(meta_dict.items())),
    }
    digest = hashlib.sha256(
        json.dumps(
            canonical_payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()

    return AuditReport(
        schema=AUDIT_REPORT_SCHEMA,
        schema_version=AUDIT_REPORT_SCHEMA_VERSION,
        report_title=report_title.strip(),
        run_manifest_digests=clean_digests,
        split_digest_sha256=split_digest_sha256,
        data_integrity_digest_sha256=data_integrity_digest_sha256,
        metrics=tuple(metrics),
        findings=tuple(findings),
        checklist=checklist,
        report_digest_sha256=digest,
        metadata=meta_dict,
        is_synthetic_demo=bool(is_synthetic_demo),
    )


def write_audit_report(
    report: AuditReport,
    output_dir: str | Path,
    *,
    stem: str = "audit_report",
) -> dict[str, Path]:
    """Atomically write ``json``, ``markdown``, and ``csv`` audit report files."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    targets = {
        "json": out_path / f"{stem}.json",
        "markdown": out_path / f"{stem}.md",
        "csv": out_path / f"{stem}.csv",
    }
    contents = {
        "json": report.to_json() + "\n",
        "markdown": report.to_markdown(),
        "csv": report.to_csv(),
    }
    for fmt, dest in targets.items():
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_text(contents[fmt], encoding="utf-8")
        os.replace(tmp, dest)
    return targets
