# SPDX-License-Identifier: Apache-2.0
"""Publication-grade audit report and reporting-checklist provenance contract."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from pynumbra.artifacts.manifest import write_json_atomic
from pynumbra.artifacts.run_manifest import RUN_MANIFEST_SCHEMA, RunManifest
from pynumbra.core.findings import Finding, FindingSeverity
from pynumbra.core.identity import validate_identifier
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "AUDIT_REPORT_SCHEMA",
    "AUDIT_REPORT_SCHEMA_VERSION",
    "AuditReport",
    "ChecklistItem",
    "ChecklistStatus",
    "build_audit_report",
    "write_audit_report_csv_dir",
    "write_audit_report_json",
    "write_audit_report_markdown",
]

AUDIT_REPORT_SCHEMA = "pynumbra.audit_report"
AUDIT_REPORT_SCHEMA_VERSION = "0.1.0"

ChecklistStatus = Literal[
    "verified",
    "failed",
    "not_applicable",
    "requires_human_review",
]
_VALID_CHECKLIST_STATUSES: frozenset[str] = frozenset(
    {"verified", "failed", "not_applicable", "requires_human_review"}
)
_VALID_TASK_TYPES: frozenset[str] = frozenset(
    {
        "unspecified",
        "classification",
        "survival",
        "segmentation",
        "dose",
        "multimodal",
        "extraction",
    }
)
_VALID_FINDING_SEVERITIES: frozenset[str] = frozenset({"info", "warning", "error", "critical"})
_SEVERITY_ORDER: dict[str, int] = {
    "critical": 0,
    "error": 1,
    "warning": 2,
    "info": 3,
}
_VALID_RUN_STATUSES: frozenset[str] = frozenset({"completed", "failed", "empty"})
_FORBIDDEN_PHI_KEYS: frozenset[str] = frozenset(
    {
        "PatientName",
        "PatientID",
        "PatientBirthDate",
        "StudyDate",
        "InstitutionName",
        "ReferringPhysicianName",
        "AccessionNumber",
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "SOPInstanceUID",
    }
)
_DEFAULT_LIMITATIONS: tuple[str, ...] = (
    "Research use only; not a medical device or clinical decision-support tool.",
)
_REQUIRED_RUN_MANIFEST_KEYS: tuple[str, ...] = (
    "run_id",
    "workflow",
    "status",
    "seed",
    "split_digest",
    "model",
    "input_digests",
    "environment",
    "findings",
    "limitations",
)
_CONTRACT_SECTION_NAMES: tuple[str, ...] = (
    "cohort_audit",
    "signal_audit",
    "external_validation",
    "site_classification",
    "site_survival",
    "calibration",
    "survival_calibration",
    "recalibration",
    "decision_curve",
    "survival_decision_curve",
    "perturbation_stability",
    "decision_flip_audit",
    "attribution_sanity",
)
_PREDICTION_TASK_EXCLUSIONS: frozenset[str] = frozenset({"segmentation", "dose", "extraction"})
_KNOWN_SECTION_EVIDENCE_KEYS: dict[str, tuple[str, ...]] = {
    "cohort_audit": (
        "n_rows",
        "duplicate_case_ids",
        "cross_site_patient_ids",
        "overall_missingness",
        "site_missingness",
    ),
    "signal_audit": ("feature_reports", "n_samples"),
    "external_validation": ("reference_site_name", "comparisons", "external_cohorts"),
    "site_classification": ("site_summaries", "pooled_auroc", "n_samples"),
    "site_survival": ("site_summaries", "pooled_c_index", "n_samples"),
    "calibration": (
        "converged",
        "brier_score",
        "expected_calibration_error",
        "oe_ratio",
        "n_samples",
    ),
    "survival_calibration": ("bins", "oe_ratio", "ipcw_brier_score", "n_samples"),
    "recalibration": ("converged", "method", "intercept", "slope"),
    "decision_curve": ("thresholds", "net_benefit_model"),
    "survival_decision_curve": ("thresholds", "net_benefit_model"),
    "perturbation_stability": (
        "spearman_rho",
        "icc_agreement",
        "reclassification_rate",
        "n_samples",
    ),
    "decision_flip_audit": ("flip_count", "flip_rate", "n_cases"),
    "attribution_sanity": ("passed_signed_check", "unsigned_input_artifact_detected"),
}


def _empty_dict() -> dict[str, Any]:
    return {}


def _deep_copy_json(value: Any) -> Any:
    """Return a deep copy of a normalized JSON value tree."""
    if isinstance(value, Mapping):
        return {str(k): _deep_copy_json(v) for k, v in cast(Mapping[Any, Any], value).items()}
    if isinstance(value, list):
        return [_deep_copy_json(item) for item in cast(list[Any], value)]
    return value


def _check_no_phi_key(key: str, context: str) -> None:
    """Reject raw DICOM PHI identifier keys without echoing associated values."""
    if key in _FORBIDDEN_PHI_KEYS:
        raise ContractViolationError(
            f"Forbidden raw DICOM PHI key {key!r} detected in {context}. "
            "Remove patient identifiers and raw DICOM UIDs before building an AuditReport."
        )


def _normalize_json_value(value: Any, context: str) -> Any:
    """Recursively normalize a value to strict RFC-8259 JSON without PHI keys."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(cast(Any, value))
    if isinstance(value, (int, np.integer)):
        return int(cast(Any, value))
    if isinstance(value, (float, np.floating)):
        numeric = float(cast(Any, value))
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _normalize_json_value(value.item(), context)
        return [_normalize_json_value(item, context) for item in cast(list[Any], value.tolist())]
    if isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        normalized: list[tuple[str, Any]] = []
        for raw_key, raw_val in mapping.items():
            if not isinstance(raw_key, str):
                raise ContractViolationError(
                    f"Mapping keys in {context} must be strings; got {type(raw_key).__name__}."
                )
            _check_no_phi_key(raw_key, context)
            normalized.append((raw_key, _normalize_json_value(raw_val, f"{context}.{raw_key}")))
        normalized.sort(key=lambda pair: pair[0])
        return dict(normalized)
    if isinstance(value, (list, tuple)):
        sequence = cast(Sequence[Any], value)
        return [
            _normalize_json_value(item, f"{context}[{idx}]") for idx, item in enumerate(sequence)
        ]
    raise ContractViolationError(
        f"Unsupported non-JSON value of type {type(value).__name__} in {context}."
    )


def _unwrap_mapping(obj: Any, context: str) -> dict[str, Any]:
    """Accept a live ``.to_dict()`` contract object or a plain ``Mapping``."""
    raw_mapping: Any
    if isinstance(obj, Mapping):
        raw_mapping = cast(Mapping[Any, Any], obj)
    elif hasattr(obj, "to_dict") and callable(obj.to_dict):
        raw_mapping = obj.to_dict()
        if not isinstance(raw_mapping, Mapping):
            raise ContractViolationError(
                f"{context}.to_dict() must return a mapping; got {type(raw_mapping).__name__}."
            )
    else:
        raise ContractViolationError(
            f"{context} must be a mapping or expose a callable .to_dict() method."
        )
    return cast(dict[str, Any], _normalize_json_value(raw_mapping, context))


def _parse_finding(entry: Any, context: str) -> Finding:
    """Validate and convert a :class:`Finding` or serialized finding mapping."""
    if isinstance(entry, Finding):
        code = entry.code
        message = entry.message
        severity = entry.severity
    elif isinstance(entry, Mapping):
        mapping = cast(Mapping[Any, Any], entry)
        for key in mapping:
            if isinstance(key, str):
                _check_no_phi_key(key, context)
        if not {"code", "message", "severity"}.issubset(mapping.keys()):
            raise ContractViolationError(
                f"Malformed finding in {context}: required keys are 'code', 'message', 'severity'."
            )
        code = mapping["code"]
        message = mapping["message"]
        severity = mapping["severity"]
    else:
        raise ContractViolationError(
            f"Malformed finding in {context}: expected Finding or mapping, "
            f"got {type(entry).__name__}."
        )

    if type(code) is not str or not code.strip():
        raise ContractViolationError(f"Malformed finding in {context}: 'code' must be non-empty.")
    if type(message) is not str or not message.strip():
        raise ContractViolationError(
            f"Malformed finding in {context}: 'message' must be non-empty."
        )
    if type(severity) is not str or severity not in _VALID_FINDING_SEVERITIES:
        raise ContractViolationError(
            f"Malformed finding in {context}: unsupported severity {severity!r}."
        )
    return Finding(
        code=code,
        message=message,
        severity=cast(FindingSeverity, severity),
    )


def _extract_findings_from_mapping(mapping: Mapping[str, Any], context: str) -> list[Finding]:
    """Validate and return findings stored under ``mapping['findings']`` if present."""
    if "findings" not in mapping:
        return []
    raw_findings = mapping["findings"]
    if raw_findings is None:
        return []
    if not isinstance(raw_findings, (list, tuple)):
        raise ContractViolationError(
            f"Malformed 'findings' in {context}: expected a sequence of finding objects."
        )
    return [
        _parse_finding(item, f"{context}.findings[{idx}]")
        for idx, item in enumerate(cast(Sequence[Any], raw_findings))
    ]


def _deduplicate_sort_findings(findings: Sequence[Finding]) -> tuple[Finding, ...]:
    """Deduplicate findings by ``(severity, code, message)`` and sort deterministically."""
    unique: dict[tuple[str, str, str], Finding] = {}
    for finding in findings:
        key = (finding.severity, finding.code, finding.message)
        unique.setdefault(key, finding)
    ordered = sorted(
        unique.values(),
        key=lambda f: (_SEVERITY_ORDER[f.severity], f.code, f.message),
    )
    return tuple(ordered)


def _normalize_run_manifest(item: Any, index: int) -> tuple[dict[str, Any], list[Finding]]:
    """Validate a :class:`RunManifest` instance or serialized manifest mapping."""
    context = f"run_manifests[{index}]"
    if isinstance(item, RunManifest):
        raw = cast(dict[str, Any], _normalize_json_value(item.to_dict(), context))
    elif isinstance(item, Mapping):
        raw = cast(dict[str, Any], _normalize_json_value(item, context))
    else:
        raise ContractViolationError(
            f"{context} must be a RunManifest or mapping; got {type(item).__name__}."
        )

    if "schema" in raw and raw["schema"] != RUN_MANIFEST_SCHEMA:
        raise ContractViolationError(
            f"{context}.schema must be {RUN_MANIFEST_SCHEMA!r}; got {raw['schema']!r}."
        )
    missing = [key for key in _REQUIRED_RUN_MANIFEST_KEYS if key not in raw]
    if missing:
        raise ContractViolationError(f"{context} is missing required key(s): {missing}.")

    run_id = raw["run_id"]
    if type(run_id) is not str:
        raise ContractViolationError(f"{context}.run_id must be a string.")
    validate_identifier(f"{context}.run_id", run_id)

    workflow = raw["workflow"]
    if type(workflow) is not str or not workflow.strip():
        raise ContractViolationError(f"{context}.workflow must be a non-empty string.")

    status = raw["status"]
    if type(status) is not str or status not in _VALID_RUN_STATUSES:
        raise ContractViolationError(f"{context}.status is unsupported: {status!r}.")

    seed = raw["seed"]
    if seed is not None and (isinstance(seed, bool) or type(seed) is not int):
        raise ContractViolationError(f"{context}.seed must be an integer or None.")

    split_digest = raw["split_digest"]
    if split_digest is not None and type(split_digest) is not str:
        raise ContractViolationError(f"{context}.split_digest must be a string or None.")

    model = raw["model"]
    if model is not None and not isinstance(model, Mapping):
        raise ContractViolationError(f"{context}.model must be a mapping or None.")

    input_digests = raw["input_digests"]
    if not isinstance(input_digests, Mapping):
        raise ContractViolationError(f"{context}.input_digests must be a mapping.")

    environment = raw["environment"]
    if not isinstance(environment, Mapping):
        raise ContractViolationError(f"{context}.environment must be a mapping.")

    limitations = raw["limitations"]
    if not isinstance(limitations, (list, tuple)) or any(
        type(entry) is not str for entry in cast(Sequence[Any], limitations)
    ):
        raise ContractViolationError(f"{context}.limitations must be a sequence of strings.")

    findings = _extract_findings_from_mapping(raw, context)
    normalized: dict[str, Any] = {
        "schema": raw.get("schema", RUN_MANIFEST_SCHEMA),
        "schema_version": raw.get("schema_version"),
        "run_id": run_id,
        "workflow": workflow,
        "status": status,
        "cache_key": raw.get("cache_key"),
        "seed": seed,
        "split_digest": split_digest,
        "model": dict(cast(Mapping[str, Any], model)) if model is not None else None,
        "parameters": (
            dict(cast(Mapping[str, Any], raw["parameters"]))
            if isinstance(raw.get("parameters"), Mapping)
            else {}
        ),
        "input_digests": dict(cast(Mapping[str, Any], input_digests)),
        "outputs": (
            dict(cast(Mapping[str, Any], raw["outputs"]))
            if isinstance(raw.get("outputs"), Mapping)
            else {}
        ),
        "environment": dict(cast(Mapping[str, Any], environment)),
        "findings": [f.to_dict() for f in findings],
        "limitations": list(cast(Sequence[str], limitations)),
    }
    return normalized, findings


def _sorted_finding_codes(findings: Sequence[Finding], severities: frozenset[str]) -> list[str]:
    """Return sorted unique finding codes matching the given severity set."""
    return sorted({f.code for f in findings if f.severity in severities})


def _collect_section_findings(
    section_names: Sequence[str],
    section_findings: Mapping[str, Sequence[Finding]],
) -> list[Finding]:
    """Collect findings across the requested section names."""
    collected: list[Finding] = []
    for name in section_names:
        collected.extend(section_findings.get(name, ()))
    return collected


def _require_optional_bool(payload: Mapping[str, Any], key: str, context: str) -> None:
    """Reject non-bool values for a known boolean gate field when present."""
    if key in payload and type(payload[key]) is not bool:
        raise ContractViolationError(
            f"{context}.{key} must be a boolean; got {type(payload[key]).__name__}."
        )


def _require_optional_list(
    payload: Mapping[str, Any],
    key: str,
    context: str,
    *,
    element_type: Literal["any", "str", "mapping"] = "any",
) -> None:
    """Reject non-list values (and optionally invalid element types) when present."""
    if key not in payload:
        return
    raw: Any = payload[key]
    if not isinstance(raw, list):
        raise ContractViolationError(f"{context}.{key} must be a list; got {type(raw).__name__}.")
    items = cast(list[Any], raw)
    if element_type == "str":
        for idx, entry in enumerate(items):
            if type(entry) is not str:
                raise ContractViolationError(
                    f"{context}.{key}[{idx}] must be a string; got {type(entry).__name__}."
                )
    elif element_type == "mapping":
        for idx, entry in enumerate(items):
            if not isinstance(entry, Mapping):
                raise ContractViolationError(
                    f"{context}.{key}[{idx}] must be a mapping; got {type(entry).__name__}."
                )


def _require_optional_mapping(payload: Mapping[str, Any], key: str, context: str) -> None:
    """Reject non-mapping values for a known dict field when present."""
    if key in payload and not isinstance(payload[key], Mapping):
        raise ContractViolationError(
            f"{context}.{key} must be a mapping; got {type(payload[key]).__name__}."
        )


def _validate_known_section(name: str, payload: Mapping[str, Any]) -> None:
    """Validate gate and CSV-extractor field types for reserved contract sections."""
    context = f"sections.{name}"
    if name == "cohort_audit":
        _require_optional_list(payload, "duplicate_case_ids", context, element_type="str")
        _require_optional_list(payload, "cross_site_patient_ids", context, element_type="str")
        _require_optional_mapping(payload, "overall_missingness", context)
        _require_optional_mapping(payload, "missingness_gap_by_field", context)
        if "site_missingness" in payload:
            _require_optional_mapping(payload, "site_missingness", context)
            site_map = cast(Mapping[str, Any], payload["site_missingness"])
            for site_id, fields in site_map.items():
                if not isinstance(fields, Mapping):
                    raise ContractViolationError(
                        f"{context}.site_missingness[{site_id!r}] must be a mapping; "
                        f"got {type(fields).__name__}."
                    )
    elif name == "calibration":
        _require_optional_bool(payload, "converged", context)
        _require_optional_list(payload, "bin_counts", context)
        _require_optional_list(payload, "bin_confidences", context)
        _require_optional_list(payload, "bin_accuracies", context)
    elif name == "recalibration":
        _require_optional_bool(payload, "converged", context)
    elif name == "attribution_sanity":
        _require_optional_bool(payload, "passed_signed_check", context)
        _require_optional_bool(payload, "unsigned_input_artifact_detected", context)
    elif name in ("site_classification", "site_survival"):
        _require_optional_list(payload, "site_summaries", context, element_type="mapping")
    elif name == "survival_calibration":
        _require_optional_list(payload, "bins", context, element_type="mapping")
    elif name == "signal_audit":
        _require_optional_list(payload, "feature_reports", context, element_type="mapping")
    elif name in ("decision_curve", "survival_decision_curve"):
        for curve_key in (
            "thresholds",
            "net_benefit_model",
            "net_benefit_all",
            "net_benefit_none",
            "net_interventions_avoided_per_100",
        ):
            _require_optional_list(payload, curve_key, context)


def _section_has_evidence(name: str, payload: Mapping[str, Any]) -> bool:
    """Return True when a known contract section contains at least one expected evidence key."""
    expected = _KNOWN_SECTION_EVIDENCE_KEYS.get(name)
    if expected is None:
        return bool(payload)
    return any(key in payload for key in expected)


def _build_checklist(
    *,
    task_type: str,
    run_manifests: Sequence[Mapping[str, Any]],
    sections: Mapping[str, Mapping[str, Any]],
    section_findings: Mapping[str, Sequence[Finding]],
) -> tuple[ChecklistItem, ...]:
    """Evaluate honest four-state reporting-checklist items across four frameworks."""
    items: list[ChecklistItem] = []
    blocking_severities = frozenset({"error", "critical"})
    warning_severities = frozenset({"warning"})

    has_manifests = bool(run_manifests)
    failed_manifests = [str(m["run_id"]) for m in run_manifests if m.get("status") == "failed"]
    completed_manifests = [m for m in run_manifests if m.get("status") == "completed"]
    has_completed_manifest = bool(completed_manifests)
    has_split_digest = any(bool(m.get("split_digest")) for m in completed_manifests)
    has_seed = any(m.get("seed") is not None for m in completed_manifests)
    has_environment = any(
        isinstance(m.get("environment"), Mapping) and bool(m["environment"])
        for m in completed_manifests
    )
    has_input_digests = any(
        isinstance(m.get("input_digests"), Mapping) and bool(m["input_digests"])
        for m in completed_manifests
    )
    has_model = any(
        isinstance(m.get("model"), Mapping) and bool(m["model"]) for m in completed_manifests
    )

    def human_item(framework: str, item_id: str, title: str, rationale: str) -> ChecklistItem:
        return ChecklistItem(
            framework=framework,
            item_id=item_id,
            title=title,
            status="requires_human_review",
            machine_verifiable=False,
            evidence_sections=(),
            finding_codes=(),
            rationale=rationale,
        )

    def eval_sections_item(
        framework: str,
        item_id: str,
        title: str,
        candidate_sections: tuple[str, ...],
        *,
        include_manifests: bool = False,
        excluded_task_types: frozenset[str] = frozenset(),
        extra_failures: Sequence[str] = (),
        extra_notes: Sequence[str] = (),
        missing_evidence_reasons: Sequence[str] = (),
    ) -> ChecklistItem:
        present = [name for name in candidate_sections if name in sections]
        if include_manifests and has_manifests:
            present.append("run_manifests")
        if not present:
            if task_type in excluded_task_types:
                return ChecklistItem(
                    framework=framework,
                    item_id=item_id,
                    title=title,
                    status="not_applicable",
                    machine_verifiable=True,
                    evidence_sections=(),
                    finding_codes=(),
                    rationale=f"Not applicable for task_type={task_type!r}.",
                )
            expected = candidate_sections + (("run_manifests",) if include_manifests else ())
            return ChecklistItem(
                framework=framework,
                item_id=item_id,
                title=title,
                status="requires_human_review",
                machine_verifiable=True,
                evidence_sections=(),
                finding_codes=(),
                rationale=(
                    "Required machine-verifiable evidence was not supplied "
                    f"(expected one of: {', '.join(expected)})."
                ),
            )

        relevant_findings = _collect_section_findings(present, section_findings)
        error_codes = _sorted_finding_codes(relevant_findings, blocking_severities)
        warning_codes = _sorted_finding_codes(relevant_findings, warning_severities)
        failure_reasons = list(extra_failures)
        if error_codes:
            failure_reasons.append(f"blocking findings: {', '.join(error_codes)}")

        if failure_reasons:
            return ChecklistItem(
                framework=framework,
                item_id=item_id,
                title=title,
                status="failed",
                machine_verifiable=True,
                evidence_sections=tuple(present),
                finding_codes=tuple(sorted(set(error_codes + warning_codes))),
                rationale=f"Failed check: {'; '.join(failure_reasons)}.",
            )

        incomplete_reasons = list(missing_evidence_reasons)
        substantive_sections = [
            name
            for name in candidate_sections
            if name in sections and _section_has_evidence(name, sections[name])
        ]
        if candidate_sections and not substantive_sections:
            empty_present = [name for name in candidate_sections if name in sections]
            if empty_present:
                incomplete_reasons.append(
                    f"section(s) missing expected evidence keys: {', '.join(empty_present)}"
                )
            elif not any("not supplied" in r for r in incomplete_reasons):
                incomplete_reasons.append(
                    f"missing required section: {' or '.join(candidate_sections)}"
                )

        if incomplete_reasons:
            notes = list(incomplete_reasons)
            if warning_codes:
                notes.append(f"warnings: {', '.join(warning_codes)}")
            return ChecklistItem(
                framework=framework,
                item_id=item_id,
                title=title,
                status="requires_human_review",
                machine_verifiable=True,
                evidence_sections=tuple(present),
                finding_codes=tuple(warning_codes),
                rationale=f"Insufficient evidence for verification: {'; '.join(notes)}.",
            )

        notes = [f"verified from {', '.join(present)}"]
        notes.extend(extra_notes)
        if warning_codes:
            notes.append(f"warnings: {', '.join(warning_codes)}")
        return ChecklistItem(
            framework=framework,
            item_id=item_id,
            title=title,
            status="verified",
            machine_verifiable=True,
            evidence_sections=tuple(present),
            finding_codes=tuple(warning_codes),
            rationale="; ".join(notes) + ".",
        )

    # Concrete artifact-level failure checks.
    cohort_failures: list[str] = []
    cohort = sections.get("cohort_audit")
    if cohort is not None:
        dups: Any = cohort.get("duplicate_case_ids")
        cross_site: Any = cohort.get("cross_site_patient_ids")
        if isinstance(dups, list) and len(cast(list[Any], dups)) > 0:
            cohort_failures.append(f"duplicate_case_ids={len(cast(list[Any], dups))}")
        if isinstance(cross_site, list) and len(cast(list[Any], cross_site)) > 0:
            cohort_failures.append(f"cross_site_patient_ids={len(cast(list[Any], cross_site))}")

    manifest_failures: list[str] = []
    if failed_manifests:
        manifest_failures.append(f"failed run_manifests: {', '.join(failed_manifests)}")
    manifest_notes: list[str] = []
    if has_manifests:
        manifest_notes.append(
            f"completed_manifest={'present' if has_completed_manifest else 'absent'}"
        )
        manifest_notes.append(f"split_digest={'present' if has_split_digest else 'absent'}")
        manifest_notes.append(f"seed={'present' if has_seed else 'absent'}")

    tripod12_missing: list[str] = []
    if not has_completed_manifest:
        tripod12_missing.append("no completed RunManifest")
    else:
        if not has_seed:
            tripod12_missing.append("missing seed")
        if not has_split_digest:
            tripod12_missing.append("missing split_digest")

    claim22_missing: list[str] = []
    if not has_completed_manifest:
        claim22_missing.append("no completed RunManifest")
    else:
        if not has_environment:
            claim22_missing.append("missing environment")
        if not (has_input_digests or has_seed):
            claim22_missing.append("missing input_digests and seed")

    future_t1_missing: list[str] = []
    if not has_completed_manifest:
        future_t1_missing.append("no completed RunManifest")
    elif not (has_input_digests or has_model):
        future_t1_missing.append("missing input_digests and model")

    claim15_missing: list[str] = []
    if "cohort_audit" not in sections:
        claim15_missing.append(
            "cohort_audit not supplied"
            + (
                " (split_digest alone does not verify duplicate-record exclusion)"
                if has_split_digest
                else ""
            )
        )

    calibration_failures: list[str] = []
    cal = sections.get("calibration")
    if cal is not None and cal.get("converged") is False:
        calibration_failures.append("calibration.converged is False")
    recal = sections.get("recalibration")
    if recal is not None and recal.get("converged") is False:
        calibration_failures.append("recalibration.converged is False")

    attribution_failures: list[str] = []
    attr = sections.get("attribution_sanity")
    if attr is not None:
        if attr.get("passed_signed_check") is False:
            attribution_failures.append("attribution_sanity.passed_signed_check is False")
        if attr.get("unsigned_input_artifact_detected") is True:
            attribution_failures.append(
                "attribution_sanity.unsigned_input_artifact_detected is True"
            )

    # Check manifest errors explicitly when used with cohort integrity.
    cohort_and_manifest_failures = list(cohort_failures) + list(manifest_failures)

    # TRIPOD+AI (BMJ 2024)
    tripod = "TRIPOD+AI (BMJ 2024)"
    items.extend(
        [
            human_item(
                tripod,
                "TRIPOD-AI-03",
                "Objectives, intended use, and target population",
                "Manuscript prose and intended-use framing cannot be verified automatically.",
            ),
            human_item(
                tripod,
                "TRIPOD-AI-06",
                "Data source, eligibility criteria, and participant selection",
                "Study recruitment and eligibility criteria require human manuscript review.",
            ),
            eval_sections_item(
                tripod,
                "TRIPOD-AI-09",
                "Cohort integrity, missingness, and duplicate/cross-site audit",
                ("cohort_audit",),
                extra_failures=cohort_failures,
            ),
            eval_sections_item(
                tripod,
                "TRIPOD-AI-12",
                "Reproducible run, seed, and split-digest provenance",
                (),
                include_manifests=True,
                extra_failures=manifest_failures,
                extra_notes=manifest_notes,
                missing_evidence_reasons=tripod12_missing,
            ),
            eval_sections_item(
                tripod,
                "TRIPOD-AI-16",
                "Calibration assessment and recalibration convergence",
                ("calibration", "survival_calibration", "recalibration"),
                excluded_task_types=_PREDICTION_TASK_EXCLUSIONS,
                extra_failures=calibration_failures,
            ),
            eval_sections_item(
                tripod,
                "TRIPOD-AI-17",
                "Decision-curve utility analysis",
                ("decision_curve", "survival_decision_curve"),
                excluded_task_types=_PREDICTION_TASK_EXCLUSIONS,
            ),
            eval_sections_item(
                tripod,
                "TRIPOD-AI-21",
                "External or multi-site validation performance",
                ("external_validation", "site_classification", "site_survival"),
            ),
        ]
    )

    # CLAIM 2024
    claim = "CLAIM 2024"
    items.extend(
        [
            human_item(
                claim,
                "CLAIM-06",
                "Ethics approval, consent/waiver, and de-identification attestation",
                "Regulatory ethics and privacy attestations require human governance review.",
            ),
            human_item(
                claim,
                "CLAIM-10",
                "Ground-truth definition, annotation protocol, and reader qualifications",
                "Reference-standard protocol details cannot be inferred from metric outputs.",
            ),
            eval_sections_item(
                claim,
                "CLAIM-15",
                "Patient-level partition and duplicate-record exclusion check",
                ("cohort_audit",),
                include_manifests=True,
                extra_failures=cohort_and_manifest_failures,
                extra_notes=manifest_notes if has_manifests else (),
                missing_evidence_reasons=claim15_missing,
            ),
            eval_sections_item(
                claim,
                "CLAIM-22",
                "Software environment, seed, and artifact hash reproducibility",
                (),
                include_manifests=True,
                extra_failures=manifest_failures,
                extra_notes=manifest_notes,
                missing_evidence_reasons=claim22_missing,
            ),
            eval_sections_item(
                claim,
                "CLAIM-28",
                "Failure, robustness, and perturbation stability analysis",
                ("perturbation_stability", "decision_flip_audit"),
            ),
            eval_sections_item(
                claim,
                "CLAIM-31",
                "Saliency / attribution sanity verification",
                ("attribution_sanity",),
                excluded_task_types=frozenset({"extraction"}),
                extra_failures=attribution_failures,
            ),
            human_item(
                claim,
                "CLAIM-35",
                "Limitations, intended scope, and research-use-only disclosure",
                "Scientific limitations narrative requires human author review.",
            ),
        ]
    )

    # FUTURE-AI (BMJ 2025)
    future_ai = "FUTURE-AI (BMJ 2025)"
    items.extend(
        [
            eval_sections_item(
                future_ai,
                "FUTURE-AI-F1",
                "Fairness and subgroup/site performance audit",
                ("site_classification", "site_survival", "external_validation"),
            ),
            human_item(
                future_ai,
                "FUTURE-AI-U1",
                "Usability, workflow integration, and stakeholder review",
                "Human-factors usability and workflow fit require human evaluation.",
            ),
            eval_sections_item(
                future_ai,
                "FUTURE-AI-T1",
                "Traceability: run manifests, input digests, and model specs",
                (),
                include_manifests=True,
                extra_failures=manifest_failures,
                extra_notes=manifest_notes,
                missing_evidence_reasons=future_t1_missing,
            ),
            eval_sections_item(
                future_ai,
                "FUTURE-AI-U2",
                "Robustness against distribution shift and perturbations",
                ("perturbation_stability", "decision_flip_audit", "external_validation"),
            ),
            eval_sections_item(
                future_ai,
                "FUTURE-AI-E1",
                "Explainability sanity and shortcut-feature screening",
                ("attribution_sanity", "signal_audit"),
                extra_failures=attribution_failures,
            ),
            human_item(
                future_ai,
                "FUTURE-AI-G1",
                "Governance, post-deployment monitoring, and regulatory readiness",
                "Institutional governance and lifecycle monitoring require human sign-off.",
            ),
        ]
    )

    # PROBAST+AI (BMJ 2025)
    probast = "PROBAST+AI (BMJ 2025)"
    items.extend(
        [
            human_item(
                probast,
                "PROBAST-AI-D1",
                "Participants domain: eligibility and representativeness",
                "Cohort representativeness and selection bias require human appraisal.",
            ),
            eval_sections_item(
                probast,
                "PROBAST-AI-D2",
                "Predictors domain: signal audit, leakage, and duplicate-feature check",
                ("signal_audit",),
                excluded_task_types=_PREDICTION_TASK_EXCLUSIONS,
            ),
            human_item(
                probast,
                "PROBAST-AI-D3",
                "Outcome domain: blinded, consistent outcome assessment",
                "Outcome ascertainment methodology requires human domain review.",
            ),
            eval_sections_item(
                probast,
                "PROBAST-AI-D4a",
                "Analysis domain: calibration convergence and fit diagnostics",
                ("calibration", "survival_calibration", "recalibration"),
                excluded_task_types=_PREDICTION_TASK_EXCLUSIONS,
                extra_failures=calibration_failures,
            ),
            eval_sections_item(
                probast,
                "PROBAST-AI-D4b",
                "Analysis domain: cohort leakage, duplicate IDs, and cross-site overlap",
                ("cohort_audit",),
                extra_failures=cohort_failures,
            ),
            eval_sections_item(
                probast,
                "PROBAST-AI-D4c",
                "Analysis domain: external validation and site-heterogeneity check",
                ("external_validation", "site_classification", "site_survival"),
            ),
        ]
    )

    return tuple(items)


def _md_cell(value: Any) -> str:
    """Format a value safely for a Markdown table cell."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}" if math.isfinite(value) else "—"
    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("|", "\\|")
    return text


def _csv_text(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Serialize tabular rows to RFC-4180 CSV with LF line endings using stdlib ``csv``."""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    for row in rows:
        writer.writerow(["" if value is None else value for value in row])
    return buf.getvalue()


def _section_key_metrics(name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Extract concise scalar summary metrics for a present report section."""
    summary_keys: dict[str, tuple[str, ...]] = {
        "cohort_audit": (
            "n_rows",
            "n_unique_cases",
            "n_unique_patients",
            "patient_id_collapse_flagged",
            "max_missingness_gap",
            "max_prevalence_spread",
        ),
        "signal_audit": ("n_samples", "n_sites"),
        "external_validation": ("reference_site_name",),
        "site_classification": (
            "n_samples",
            "n_sites",
            "pooled_auroc",
            "weighted_within_site_auroc",
            "simpson_gap",
            "pooled_brier_score",
            "pooled_ece",
            "pooled_oe_ratio",
        ),
        "site_survival": (
            "n_samples",
            "n_events",
            "n_sites",
            "horizon_time",
            "pooled_c_index",
            "weighted_within_site_c_index",
            "pooled_vs_within_site_gap",
            "pooled_ipcw_auroc",
            "pooled_ipcw_brier_score",
            "pooled_oe_ratio",
        ),
        "calibration": (
            "n_samples",
            "brier_score",
            "expected_calibration_error",
            "max_calibration_error",
            "oe_ratio",
            "calibration_intercept",
            "calibration_slope",
            "converged",
        ),
        "survival_calibration": (
            "n_samples",
            "n_events",
            "horizon_time",
            "observed_event_probability",
            "mean_predicted_event_probability",
            "oe_ratio",
            "calibration_in_the_large",
            "calibration_slope",
            "ipcw_brier_score",
        ),
        "recalibration": (
            "method",
            "horizon_time",
            "intercept",
            "slope",
            "temperature",
            "n_fit_samples",
            "converged",
        ),
        "decision_curve": ("n_samples", "n_positive", "prevalence"),
        "survival_decision_curve": (
            "n_samples",
            "n_events",
            "horizon_time",
            "observed_event_probability",
            "censoring_fraction_before_horizon",
            "positive_threshold_min",
            "positive_threshold_max",
        ),
        "perturbation_stability": (
            "perturbation_name",
            "n_samples",
            "spearman_rho",
            "icc_agreement",
            "reclassification_rate",
        ),
        "decision_flip_audit": (
            "policy_name",
            "n_cases",
            "flip_count",
            "flip_rate",
            "flip_detection_auroc",
        ),
        "attribution_sanity": (
            "control_name",
            "signed_spearman_rho",
            "unsigned_spearman_rho",
            "unsigned_vs_input_delta_rho",
            "passed_signed_check",
            "unsigned_input_artifact_detected",
        ),
    }
    keys = summary_keys.get(name, ())
    metrics: dict[str, Any] = {}
    if keys:
        for key in keys:
            if key in payload:
                metrics[key] = payload[key]
    else:
        for key, value in sorted(payload.items()):
            if value is None or isinstance(value, (str, bool, int, float)):
                metrics[key] = value
    if name == "cohort_audit":
        dups = payload.get("duplicate_case_ids")
        cross = payload.get("cross_site_patient_ids")
        metrics["n_duplicate_case_ids"] = (
            len(cast(list[Any], dups)) if isinstance(dups, list) else 0
        )
        metrics["n_cross_site_patient_ids"] = (
            len(cast(list[Any], cross)) if isinstance(cross, list) else 0
        )
    if name == "signal_audit":
        feats = payload.get("feature_reports")
        dups = payload.get("duplicate_groups")
        metrics["n_feature_reports"] = len(cast(list[Any], feats)) if isinstance(feats, list) else 0
        metrics["n_duplicate_groups"] = len(cast(list[Any], dups)) if isinstance(dups, list) else 0
    return metrics


def _write_text_atomic(payload: str, path: str | Path, *, overwrite: bool = False) -> Path:
    """Atomically write UTF-8 text to ``path`` using ``os.fsync`` and ``os.replace``."""
    target = Path(path)
    if target.exists():
        if target.is_dir():
            raise InputError(f"Output destination is a directory: {target}")
        if not overwrite:
            raise InputError(f"Output file already exists (pass overwrite=True): {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


@dataclass(frozen=True, slots=True)
class ChecklistItem:
    """One reporting-checklist item evaluated strictly from supplied evidence.

    Parameters
    ----------
    framework : str
        Reporting standard name (for example, ``"TRIPOD+AI (BMJ 2024)"``).
    item_id : str
        Stable identifier within the framework.
    title : str
        Concise human-readable description of the checklist requirement.
    status : ChecklistStatus
        One of ``"verified"``, ``"failed"``, ``"not_applicable"``, or
        ``"requires_human_review"``.
    machine_verifiable : bool
        ``True`` if the item can be checked from PyNumbra artifacts, ``False``
        when manuscript prose, ethics, or governance review is always required.
    evidence_sections : tuple[str, ...], optional
        Report section names (or ``"run_manifests"``) backing the assessment.
    finding_codes : tuple[str, ...], optional
        Deduplicated finding codes associated with the item's status.
    rationale : str, optional
        Concise, deterministic explanation of how ``status`` was assigned.
    """

    framework: str
    item_id: str
    title: str
    status: ChecklistStatus
    machine_verifiable: bool
    evidence_sections: tuple[str, ...] = ()
    finding_codes: tuple[str, ...] = ()
    rationale: str = ""

    def __post_init__(self) -> None:
        """Validate checklist item fields and normalize sequence tuples."""
        if self.status not in _VALID_CHECKLIST_STATUSES:
            raise ContractViolationError(f"Unsupported ChecklistItem.status: {self.status!r}.")
        if type(self.framework) is not str or not self.framework.strip():
            raise ContractViolationError("ChecklistItem.framework must be a non-empty string.")
        if type(self.item_id) is not str or not self.item_id.strip():
            raise ContractViolationError("ChecklistItem.item_id must be a non-empty string.")
        if type(self.title) is not str or not self.title.strip():
            raise ContractViolationError("ChecklistItem.title must be a non-empty string.")
        object.__setattr__(self, "evidence_sections", tuple(self.evidence_sections))
        object.__setattr__(self, "finding_codes", tuple(self.finding_codes))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the checklist item to a strict JSON-compatible dictionary."""
        return {
            "framework": self.framework,
            "item_id": self.item_id,
            "title": self.title,
            "status": self.status,
            "machine_verifiable": self.machine_verifiable,
            "evidence_sections": list(self.evidence_sections),
            "finding_codes": list(self.finding_codes),
            "rationale": self.rationale,
        }


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Immutable, deterministic audit report aggregating manifests and checklist provenance.

    All outputs are timestamp-free, RFC-8259 JSON-safe, and free of raw patient
    identifiers or filesystem paths.

    Parameters
    ----------
    report_id : str
        Pseudonymous report identifier matching ``^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$``.
    title : str
        Non-empty report title.
    task_type : str
        Declared modeling/evaluation task type used for ``not_applicable``
        checklist gating.
    run_manifests : tuple[Mapping[str, Any], ...]
        Validated serialized :class:`~pynumbra.artifacts.run_manifest.RunManifest` entries.
    sections : Mapping[str, Mapping[str, Any]]
        Normalized JSON-safe payloads keyed by logical section name.
    findings : tuple[Finding, ...]
        Deduplicated, deterministically sorted diagnostic findings aggregated
        across manifests, sections, and ``extra_findings``.
    checklist : tuple[ChecklistItem, ...]
        Truthful four-state reporting-checklist evaluations.
    limitations : tuple[str, ...]
        Explicit research-use-only and scientific caveats.
    """

    report_id: str
    title: str
    task_type: str
    run_manifests: tuple[Mapping[str, Any], ...] = ()
    sections: Mapping[str, Mapping[str, Any]] = field(default_factory=_empty_dict)
    findings: tuple[Finding, ...] = ()
    checklist: tuple[ChecklistItem, ...] = ()
    limitations: tuple[str, ...] = _DEFAULT_LIMITATIONS

    def __post_init__(self) -> None:
        """Validate identifier, title, task type, and normalize nested collections."""
        validate_identifier("report_id", self.report_id)
        if type(self.title) is not str or not self.title.strip():
            raise ContractViolationError("AuditReport.title must be a non-empty string.")
        if type(self.task_type) is not str or self.task_type not in _VALID_TASK_TYPES:
            raise InputError(
                f"Unsupported task_type {self.task_type!r}; "
                f"expected one of {sorted(_VALID_TASK_TYPES)}."
            )
        object.__setattr__(self, "run_manifests", tuple(self.run_manifests))
        object.__setattr__(self, "findings", tuple(self.findings))
        object.__setattr__(self, "checklist", tuple(self.checklist))
        object.__setattr__(self, "limitations", tuple(self.limitations))

    def _canonical_body(self) -> dict[str, Any]:
        """Return the canonical report payload excluding the derived ``content_digest``."""
        counts = Counter(item.status for item in self.checklist)
        checklist_summary = {
            status: counts.get(status, 0)
            for status in ("verified", "failed", "not_applicable", "requires_human_review")
        }
        return {
            "schema": AUDIT_REPORT_SCHEMA,
            "schema_version": AUDIT_REPORT_SCHEMA_VERSION,
            "report_id": self.report_id,
            "title": self.title,
            "task_type": self.task_type,
            "run_manifests": [_deep_copy_json(dict(manifest)) for manifest in self.run_manifests],
            "sections": {
                key: _deep_copy_json(dict(val)) for key, val in sorted(self.sections.items())
            },
            "findings": [finding.to_dict() for finding in self.findings],
            "checklist": [item.to_dict() for item in self.checklist],
            "checklist_summary": checklist_summary,
            "limitations": list(self.limitations),
        }

    def content_digest(self) -> str:
        """Compute the deterministic SHA-256 hex digest of the canonical report body."""
        canonical = json.dumps(
            self._canonical_body(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the audit report to a strict RFC-8259 JSON-compatible dictionary."""
        body = self._canonical_body()
        body["content_digest"] = self.content_digest()
        return body

    def to_json(self) -> str:
        """Serialize the audit report to deterministic, ASCII-safe JSON text."""
        return (
            json.dumps(
                self.to_dict(),
                sort_keys=True,
                indent=2,
                ensure_ascii=True,
                allow_nan=False,
            )
            + "\n"
        )

    def to_markdown(self) -> str:
        """Render a deterministic, human-readable Markdown audit report."""
        data = self.to_dict()
        seeds = sorted({m["seed"] for m in self.run_manifests if m.get("seed") is not None})
        envs = sorted(
            {
                json.dumps(m["environment"], sort_keys=True, separators=(",", ":"))
                for m in self.run_manifests
                if m.get("environment")
            }
        )
        env_summary = "none"
        if envs:
            parsed = cast(dict[str, Any], json.loads(envs[0]))
            parts = [f"{k}={parsed[k]}" for k in sorted(parsed) if k != "platform"]
            plat = parsed.get("platform")
            if isinstance(plat, Mapping):
                plat_map = cast(Mapping[str, Any], plat)
                parts.append(f"platform={plat_map.get('system', '')}/{plat_map.get('machine', '')}")
            env_summary = ", ".join(parts)
            if len(envs) > 1:
                env_summary += f" (+{len(envs) - 1} distinct env)"

        title_line = self.title.replace("\r\n", " ").replace("\n", " ")
        lines = [
            f"# {title_line}",
            "",
            "> **Research Use Only:** This report is generated by PyNumbra for research "
            "auditing and reproducibility only. It is not a medical device, regulatory "
            "submission, or clinical decision-support tool.",
            "",
            "## Report Metadata",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Report ID | `{_md_cell(self.report_id)}` |",
            f"| Schema | `{AUDIT_REPORT_SCHEMA}` v`{AUDIT_REPORT_SCHEMA_VERSION}` |",
            f"| Task Type | `{_md_cell(self.task_type)}` |",
            f"| Content Digest (SHA-256) | `{data['content_digest']}` |",
            f"| Seeds | {_md_cell(', '.join(str(s) for s in seeds) if seeds else 'none')} |",
            f"| Runtime Environment | {_md_cell(env_summary)} |",
            f"| Run Manifests | {len(self.run_manifests)} |",
            f"| Sections | {len(self.sections)} |",
            f"| Findings | {len(self.findings)} |",
            "",
            "## Run Manifests",
            "",
        ]
        if self.run_manifests:
            lines.extend(
                [
                    "| Run ID | Workflow | Status | Seed | Split Digest | Cache Key | Findings |",
                    "| --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for manifest in self.run_manifests:
                split_val = manifest.get("split_digest")
                cache_val = manifest.get("cache_key")
                lines.append(
                    f"| `{_md_cell(manifest.get('run_id'))}` "
                    f"| {_md_cell(manifest.get('workflow'))} "
                    f"| {_md_cell(manifest.get('status'))} "
                    f"| {_md_cell(manifest.get('seed'))} "
                    f"| `{_md_cell(str(split_val)[:12] if split_val else None)}` "
                    f"| `{_md_cell(str(cache_val)[:12] if cache_val else None)}` "
                    f"| {len(cast(list[Any], manifest.get('findings', [])))} |"
                )
        else:
            lines.append("No run manifests supplied.")

        lines.extend(["", "## Findings Summary", ""])
        sev_counts = Counter(f.severity for f in self.findings)
        lines.append(
            f"critical={sev_counts.get('critical', 0)}, "
            f"error={sev_counts.get('error', 0)}, "
            f"warning={sev_counts.get('warning', 0)}, "
            f"info={sev_counts.get('info', 0)}"
        )
        lines.append("")
        if self.findings:
            lines.extend(
                [
                    "| Severity | Code | Message |",
                    "| --- | --- | --- |",
                ]
            )
            for finding in self.findings:
                lines.append(
                    f"| {_md_cell(finding.severity)} "
                    f"| `{_md_cell(finding.code)}` "
                    f"| {_md_cell(finding.message)} |"
                )
        else:
            lines.append("No findings recorded.")

        lines.extend(["", "## Section Summaries", ""])
        if self.sections:
            for name in sorted(self.sections):
                lines.extend([f"### `{_md_cell(name)}`", ""])
                metrics = _section_key_metrics(name, self.sections[name])
                if metrics:
                    lines.extend(["| Metric | Value |", "| --- | --- |"])
                    for key, value in metrics.items():
                        lines.append(f"| {_md_cell(key)} | {_md_cell(value)} |")
                else:
                    lines.append("Section payload recorded (no scalar summary keys).")
                lines.append("")
        else:
            lines.extend(["No evaluation or audit sections supplied.", ""])

        summary = cast(dict[str, int], data["checklist_summary"])
        lines.extend(
            [
                "## Reporting Checklist",
                "",
                f"verified={summary['verified']}, "
                f"failed={summary['failed']}, "
                f"not_applicable={summary['not_applicable']}, "
                f"requires_human_review={summary['requires_human_review']}",
                "",
            ]
        )
        frameworks: dict[str, list[ChecklistItem]] = {}
        for item in self.checklist:
            frameworks.setdefault(item.framework, []).append(item)
        for framework, items in frameworks.items():
            lines.extend(
                [
                    f"### {framework}",
                    "",
                    "| Item | Title | Status | Machine Verifiable "
                    "| Evidence | Findings | Rationale |",
                    "| --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for item in items:
                lines.append(
                    f"| `{_md_cell(item.item_id)}` "
                    f"| {_md_cell(item.title)} "
                    f"| `{_md_cell(item.status)}` "
                    f"| {'yes' if item.machine_verifiable else 'no'} "
                    f"| {_md_cell(', '.join(item.evidence_sections) or None)} "
                    f"| {_md_cell(', '.join(item.finding_codes) or None)} "
                    f"| {_md_cell(item.rationale)} |"
                )
            lines.append("")

        lines.extend(["## Limitations", ""])
        for caveat in self.limitations:
            lines.append(f"- {caveat}")
        lines.append("")
        return "\n".join(lines)

    def to_csv_tables(self) -> dict[str, str]:
        """Export structured report tables as RFC-4180 CSV strings (LF endings)."""
        tables: dict[str, str] = {}

        tables["run_manifests.csv"] = _csv_text(
            [
                "run_id",
                "workflow",
                "status",
                "seed",
                "split_digest",
                "cache_key",
                "model_name",
                "n_findings",
                "input_digests_json",
                "environment_json",
            ],
            [
                [
                    m.get("run_id"),
                    m.get("workflow"),
                    m.get("status"),
                    m.get("seed"),
                    m.get("split_digest"),
                    m.get("cache_key"),
                    (
                        cast(Mapping[str, Any], m["model"]).get("name")
                        if isinstance(m.get("model"), Mapping)
                        else None
                    ),
                    len(cast(list[Any], m.get("findings", []))),
                    json.dumps(m.get("input_digests", {}), sort_keys=True, separators=(",", ":")),
                    json.dumps(m.get("environment", {}), sort_keys=True, separators=(",", ":")),
                ]
                for m in self.run_manifests
            ],
        )

        tables["findings.csv"] = _csv_text(
            ["severity", "code", "message"],
            [[f.severity, f.code, f.message] for f in self.findings],
        )

        tables["checklist.csv"] = _csv_text(
            [
                "framework",
                "item_id",
                "title",
                "status",
                "machine_verifiable",
                "evidence_sections",
                "finding_codes",
                "rationale",
            ],
            [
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
                for item in self.checklist
            ],
        )

        summary_rows: list[list[Any]] = []
        for name in sorted(self.sections):
            for metric, value in _section_key_metrics(name, self.sections[name]).items():
                summary_rows.append([name, metric, value])
        tables["section_summaries.csv"] = _csv_text(
            ["section", "metric", "value"],
            summary_rows,
        )

        site_cls = self.sections.get("site_classification")
        if site_cls is not None and "site_summaries" in site_cls:
            _validate_known_section("site_classification", site_cls)
            cls_summaries = cast(list[Mapping[str, Any]], site_cls["site_summaries"])
            tables["site_classification.csv"] = _csv_text(
                [
                    "site_id",
                    "n_samples",
                    "n_positive",
                    "prevalence",
                    "auroc",
                    "brier_score",
                    "ece",
                    "oe_ratio",
                    "calibration_intercept",
                    "calibration_slope",
                ],
                [
                    [
                        row.get("site_id"),
                        row.get("n_samples"),
                        row.get("n_positive"),
                        row.get("prevalence"),
                        row.get("auroc"),
                        row.get("brier_score"),
                        row.get("ece"),
                        row.get("oe_ratio"),
                        row.get("calibration_intercept"),
                        row.get("calibration_slope"),
                    ]
                    for row in cls_summaries
                ],
            )

        site_surv = self.sections.get("site_survival")
        if site_surv is not None and "site_summaries" in site_surv:
            _validate_known_section("site_survival", site_surv)
            surv_summaries = cast(list[Mapping[str, Any]], site_surv["site_summaries"])
            tables["site_survival.csv"] = _csv_text(
                [
                    "site_id",
                    "n_samples",
                    "n_events",
                    "event_rate",
                    "c_index",
                    "c_index_ci_low",
                    "c_index_ci_high",
                    "ipcw_auroc",
                    "ipcw_brier_score",
                    "oe_ratio",
                    "observed_event_probability",
                    "mean_predicted_event_probability",
                ],
                [
                    [
                        row.get("site_id"),
                        row.get("n_samples"),
                        row.get("n_events"),
                        row.get("event_rate"),
                        row.get("c_index"),
                        row.get("c_index_ci_low"),
                        row.get("c_index_ci_high"),
                        row.get("ipcw_auroc"),
                        row.get("ipcw_brier_score"),
                        row.get("oe_ratio"),
                        row.get("observed_event_probability"),
                        row.get("mean_predicted_event_probability"),
                    ]
                    for row in surv_summaries
                ],
            )

        dca = self.sections.get("decision_curve")
        if dca is not None and "thresholds" in dca:
            _validate_known_section("decision_curve", dca)
            tables["decision_curve.csv"] = _parallel_curve_csv(dca)

        sdca = self.sections.get("survival_decision_curve")
        if sdca is not None and "thresholds" in sdca:
            _validate_known_section("survival_decision_curve", sdca)
            tables["survival_decision_curve.csv"] = _parallel_curve_csv(sdca)

        cal = self.sections.get("calibration")
        if cal is not None and "bin_counts" in cal:
            _validate_known_section("calibration", cal)
            counts = cast(list[Any], cal["bin_counts"])
            confs = cast(list[Any], cal.get("bin_confidences", []))
            accs = cast(list[Any], cal.get("bin_accuracies", []))
            tables["calibration_bins.csv"] = _csv_text(
                ["bin_index", "count", "mean_confidence", "observed_accuracy"],
                [
                    [
                        idx,
                        counts[idx],
                        confs[idx] if idx < len(confs) else None,
                        accs[idx] if idx < len(accs) else None,
                    ]
                    for idx in range(len(counts))
                ],
            )

        scal = self.sections.get("survival_calibration")
        if scal is not None and "bins" in scal:
            _validate_known_section("survival_calibration", scal)
            bins = cast(list[Mapping[str, Any]], scal["bins"])
            tables["survival_calibration_bins.csv"] = _csv_text(
                [
                    "bin_index",
                    "n_samples",
                    "n_events_by_horizon",
                    "mean_predicted_event_probability",
                    "km_observed_event_probability",
                ],
                [
                    [
                        row.get("bin_index"),
                        row.get("n_samples"),
                        row.get("n_events_by_horizon"),
                        row.get("mean_predicted_event_probability"),
                        row.get("km_observed_event_probability"),
                    ]
                    for row in bins
                ],
            )

        signal = self.sections.get("signal_audit")
        if signal is not None and "feature_reports" in signal:
            _validate_known_section("signal_audit", signal)
            features = cast(list[Mapping[str, Any]], signal["feature_reports"])
            tables["signal_audit_features.csv"] = _csv_text(
                [
                    "feature_name",
                    "within_site_auroc",
                    "direction_in_positive",
                    "sites_evaluated",
                    "all_sites_agree",
                    "conditional_site_separability_auroc",
                    "raw_site_separability_auroc",
                    "shortcut_tier",
                    "perturbation_stability",
                    "duplicate_of",
                ],
                [
                    [
                        row.get("feature_name"),
                        row.get("within_site_auroc"),
                        row.get("direction_in_positive"),
                        row.get("sites_evaluated"),
                        row.get("all_sites_agree"),
                        row.get("conditional_site_separability_auroc"),
                        row.get("raw_site_separability_auroc"),
                        row.get("shortcut_tier"),
                        row.get("perturbation_stability"),
                        row.get("duplicate_of"),
                    ]
                    for row in features
                ],
            )

        cohort = self.sections.get("cohort_audit")
        if cohort is not None:
            _validate_known_section("cohort_audit", cohort)
            overall = cohort.get("overall_missingness")
            by_site = cohort.get("site_missingness")
            gaps = cohort.get("missingness_gap_by_field")
            if isinstance(overall, Mapping) or isinstance(by_site, Mapping):
                overall_map: Mapping[str, Any] = (
                    cast(Mapping[str, Any], overall) if isinstance(overall, Mapping) else {}
                )
                site_map: Mapping[str, Any] = (
                    cast(Mapping[str, Any], by_site) if isinstance(by_site, Mapping) else {}
                )
                gap_map: Mapping[str, Any] = (
                    cast(Mapping[str, Any], gaps) if isinstance(gaps, Mapping) else {}
                )
                miss_rows: list[list[Any]] = []
                for field_name in sorted(overall_map):
                    miss_rows.append(
                        [
                            "overall",
                            field_name,
                            overall_map.get(field_name),
                            gap_map.get(field_name),
                        ]
                    )
                for site_id in sorted(site_map):
                    site_fields = site_map.get(site_id)
                    if isinstance(site_fields, Mapping):
                        fields_map = cast(Mapping[str, Any], site_fields)
                        for field_name in sorted(fields_map):
                            miss_rows.append(
                                [
                                    site_id,
                                    field_name,
                                    fields_map.get(field_name),
                                    gap_map.get(field_name),
                                ]
                            )
                tables["cohort_missingness.csv"] = _csv_text(
                    ["scope", "field_name", "missing_rate", "missingness_gap"],
                    miss_rows,
                )

        return tables


def _parallel_curve_csv(payload: Mapping[str, Any]) -> str:
    """Format parallel DCA arrays into a CSV string."""
    thresholds = cast(list[Any], payload.get("thresholds", []))
    nb_model = cast(list[Any], payload.get("net_benefit_model", []))
    nb_all = cast(list[Any], payload.get("net_benefit_all", []))
    nb_none = cast(list[Any], payload.get("net_benefit_none", []))
    avoided = cast(list[Any], payload.get("net_interventions_avoided_per_100", []))
    return _csv_text(
        [
            "threshold",
            "net_benefit_model",
            "net_benefit_all",
            "net_benefit_none",
            "net_interventions_avoided_per_100",
        ],
        [
            [
                thresholds[idx],
                nb_model[idx] if idx < len(nb_model) else None,
                nb_all[idx] if idx < len(nb_all) else None,
                nb_none[idx] if idx < len(nb_none) else None,
                avoided[idx] if idx < len(avoided) else None,
            ]
            for idx in range(len(thresholds))
        ],
    )


def build_audit_report(
    *,
    report_id: str,
    title: str,
    task_type: str = "unspecified",
    run_manifests: Sequence[RunManifest | Mapping[str, Any]] = (),
    cohort_audit: Any | None = None,
    signal_audit: Any | None = None,
    external_validation: Any | None = None,
    site_classification: Any | None = None,
    site_survival: Any | None = None,
    calibration: Any | None = None,
    survival_calibration: Any | None = None,
    recalibration: Any | None = None,
    decision_curve: Any | None = None,
    survival_decision_curve: Any | None = None,
    perturbation_stability: Any | None = None,
    decision_flip_audit: Any | None = None,
    attribution_sanity: Any | None = None,
    extra_sections: Mapping[str, Any] | None = None,
    extra_findings: Sequence[Finding | Mapping[str, Any]] = (),
    limitations: Sequence[str] = _DEFAULT_LIMITATIONS,
) -> AuditReport:
    """Compile a deterministic :class:`AuditReport` from duck-typed PyNumbra artifacts.

    Parameters
    ----------
    report_id : str
        Pseudonymous report identifier matching ``^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$``.
    title : str
        Non-empty human-readable report title.
    task_type : str, optional
        Declared task type controlling explicit ``not_applicable`` checklist
        statuses (default ``"unspecified"``).
    run_manifests : Sequence[RunManifest | Mapping[str, Any]], optional
        Live :class:`RunManifest` instances or serialized manifest mappings.
    cohort_audit : Any | None, optional
        Optional ``CohortAuditResult`` object or JSON mapping.
    signal_audit : Any | None, optional
        Optional ``SignalAuditResult`` object or JSON mapping.
    external_validation : Any | None, optional
        Optional ``ExternalValidationReport`` object or JSON mapping.
    site_classification : Any | None, optional
        Optional ``SiteGeneralizationReport`` object or JSON mapping.
    site_survival : Any | None, optional
        Optional ``SiteSurvivalResult`` object or JSON mapping.
    calibration : Any | None, optional
        Optional ``CalibrationResult`` object or JSON mapping.
    survival_calibration : Any | None, optional
        Optional ``SurvivalCalibrationResult`` object or JSON mapping.
    recalibration : Any | None, optional
        Optional recalibrator contract object or JSON mapping.
    decision_curve : Any | None, optional
        Optional ``DecisionCurveResult`` object or JSON mapping.
    survival_decision_curve : Any | None, optional
        Optional ``SurvivalDecisionCurveResult`` object or JSON mapping.
    perturbation_stability : Any | None, optional
        Optional ``PerturbationStabilityResult`` object or JSON mapping.
    decision_flip_audit : Any | None, optional
        Optional ``DecisionFlipAuditResult`` object or JSON mapping.
    attribution_sanity : Any | None, optional
        Optional ``AttributionSanityResult`` object or JSON mapping.
    extra_sections : Mapping[str, Any] | None, optional
        Optional additional named sections (values may be mappings or objects
        exposing ``.to_dict()``). Cannot overwrite reserved contract section names.
    extra_findings : Sequence[Finding | Mapping[str, Any]], optional
        Additional validated :class:`Finding` entries to include.
    limitations : Sequence[str], optional
        Research-use-only and scientific caveats.

    Returns
    -------
    AuditReport
        Immutable, strictly normalized audit report with honest checklist statuses.
    """
    validate_identifier("report_id", report_id)
    if type(title) is not str or not title.strip():
        raise ContractViolationError("AuditReport.title must be a non-empty string.")
    if type(task_type) is not str or task_type not in _VALID_TASK_TYPES:
        raise InputError(
            f"Unsupported task_type {task_type!r}; expected one of {sorted(_VALID_TASK_TYPES)}."
        )

    all_findings: list[Finding] = []
    section_findings: dict[str, list[Finding]] = {}

    normalized_manifests: list[dict[str, Any]] = []
    manifest_findings: list[Finding] = []
    for idx, manifest_obj in enumerate(run_manifests):
        manifest_dict, m_findings = _normalize_run_manifest(manifest_obj, idx)
        normalized_manifests.append(manifest_dict)
        manifest_findings.extend(m_findings)
    if manifest_findings:
        section_findings["run_manifests"] = manifest_findings
        all_findings.extend(manifest_findings)

    raw_sections: dict[str, Any] = {
        "cohort_audit": cohort_audit,
        "signal_audit": signal_audit,
        "external_validation": external_validation,
        "site_classification": site_classification,
        "site_survival": site_survival,
        "calibration": calibration,
        "survival_calibration": survival_calibration,
        "recalibration": recalibration,
        "decision_curve": decision_curve,
        "survival_decision_curve": survival_decision_curve,
        "perturbation_stability": perturbation_stability,
        "decision_flip_audit": decision_flip_audit,
        "attribution_sanity": attribution_sanity,
    }
    sections: dict[str, dict[str, Any]] = {}
    for name in _CONTRACT_SECTION_NAMES:
        value = raw_sections[name]
        if value is not None:
            normalized = _unwrap_mapping(value, f"sections.{name}")
            _validate_known_section(name, normalized)
            sections[name] = normalized
            extracted = _extract_findings_from_mapping(normalized, f"sections.{name}")
            section_findings[name] = extracted
            all_findings.extend(extracted)

    if extra_sections is not None:
        extra_raw: Any = extra_sections
        if not isinstance(extra_raw, Mapping):
            raise ContractViolationError("extra_sections must be a mapping or None.")
        for key in sorted(extra_sections.keys()):
            if type(key) is not str or not key.strip():
                raise ContractViolationError("extra_sections keys must be non-empty strings.")
            _check_no_phi_key(key, "extra_sections")
            if key in _CONTRACT_SECTION_NAMES:
                raise ContractViolationError(
                    f"extra_sections cannot override reserved section name {key!r}."
                )
            normalized = _unwrap_mapping(extra_sections[key], f"extra_sections.{key}")
            sections[key] = normalized
            extracted = _extract_findings_from_mapping(normalized, f"extra_sections.{key}")
            section_findings[key] = extracted
            all_findings.extend(extracted)

    for idx, entry in enumerate(extra_findings):
        all_findings.append(_parse_finding(entry, f"extra_findings[{idx}]"))

    limitation_tuple = tuple(limitations)
    if any(type(entry) is not str for entry in limitation_tuple):
        raise ContractViolationError("limitations entries must be strings.")

    checklist = _build_checklist(
        task_type=task_type,
        run_manifests=normalized_manifests,
        sections=sections,
        section_findings=section_findings,
    )
    return AuditReport(
        report_id=report_id,
        title=title,
        task_type=task_type,
        run_manifests=tuple(normalized_manifests),
        sections=sections,
        findings=_deduplicate_sort_findings(all_findings),
        checklist=checklist,
        limitations=limitation_tuple,
    )


def write_audit_report_json(
    report: AuditReport,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write an :class:`AuditReport` as canonical UTF-8 JSON."""
    return write_json_atomic(report.to_json(), path, overwrite=overwrite)


def write_audit_report_markdown(
    report: AuditReport,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write an :class:`AuditReport` as UTF-8 Markdown."""
    return _write_text_atomic(report.to_markdown(), path, overwrite=overwrite)


def write_audit_report_csv_dir(
    report: AuditReport,
    directory: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Atomically write all CSV tables produced by :meth:`AuditReport.to_csv_tables`.

    Pre-checks every destination path before writing so ``overwrite=False``
    never leaves a partially written directory.
    """
    target_dir = Path(directory)
    if target_dir.exists() and not target_dir.is_dir():
        raise InputError(f"CSV output destination is not a directory: {target_dir}")

    tables = report.to_csv_tables()
    for filename in sorted(tables):
        dest = target_dir / filename
        if dest.exists():
            if dest.is_dir():
                raise InputError(f"CSV output destination is a directory: {dest}")
            if not overwrite:
                raise InputError(f"CSV output file already exists (pass overwrite=True): {dest}")

    target_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for filename in sorted(tables):
        written[filename] = _write_text_atomic(
            tables[filename],
            target_dir / filename,
            overwrite=overwrite,
        )
    return written
