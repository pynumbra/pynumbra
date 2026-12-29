# ADR-0028: AuditReport and Reporting-Checklist Provenance

- **Status:** Accepted
- **Date:** 2026-12-29

## Context

PyNumbra produces reproducible, strictly typed scientific contracts across
provenance (`RunManifest`), cohort integrity (`CohortAuditResult`), feature
signal auditing (`SignalAuditResult`), multi-site and external validation
(`ExternalValidationReport`, `SiteGeneralizationReport`, `SiteSurvivalResult`),
calibration and recalibration (`CalibrationResult`,
`SurvivalCalibrationResult`, `ProbabilityRecalibrator`, `SurvivalRecalibrator`),
decision-curve utility (`DecisionCurveResult`, `SurvivalDecisionCurveResult`),
robustness and stability (`PerturbationStabilityResult`,
`DecisionFlipAuditResult`), and attribution sanity (`AttributionSanityResult`).

Researchers preparing audits, peer-review supplements, or reproducibility
packages previously had to manually stitch these JSON payloads together and
cross-check reporting standards by hand. However, placing a report compiler
inside `evaluation/` or `analysis/` would invert package boundaries or omit
`core/` and `artifacts/` outputs, and importing `evaluation/` or `analysis/`
inside `artifacts/` would violate PyNumbra's enforced layering rule tested in
`tests/unit/test_architecture.py`.

## Decision

1. **Place `AuditReport` in `pynumbra.artifacts.report` using duck-typed ingestion:**
   - `src/pynumbra/artifacts/report.py` imports only the Python standard library,
     `numpy`, `pynumbra.errors`, `pynumbra.core`, and `pynumbra.artifacts`. It
     never imports `evaluation/`, `analysis/`, `models/`, `imaging/`, `studio/`,
     or `pydicom`.
   - `build_audit_report()` accepts live `RunManifest` instances or serialized
     `RunManifest` mappings, plus optional contract sections supplied either as
     live objects exposing `.to_dict()` or as plain JSON `Mapping[str, Any]`
     objects. This preserves full interoperability with existing and future
     contracts without adding cross-layer dependencies.
   - Public symbols (`AUDIT_REPORT_SCHEMA`, `AUDIT_REPORT_SCHEMA_VERSION`,
     `ChecklistStatus`, `ChecklistItem`, `AuditReport`, `build_audit_report`,
     `write_audit_report_json`, `write_audit_report_markdown`,
     `write_audit_report_csv_dir`) are re-exported from `pynumbra.artifacts`.

2. **Deterministic, timestamp-free serialization using stdlib only:**
   - Zero new runtime dependencies are added to `pyproject.toml`.
   - All numeric payloads are normalized to strict RFC-8259 JSON (non-finite
     floats become `None`; NumPy scalars/arrays convert cleanly; unsupported
     objects raise `ContractViolationError`).
   - `AuditReport.content_digest()` computes a SHA-256 hex digest over the
     canonical JSON representation without wall-clock timestamps.
   - `to_json()` emits deterministic ASCII-safe JSON (`sort_keys=True`,
     `indent=2`, `ensure_ascii=True`, `allow_nan=False`).
   - `to_markdown()` emits a readable summary with an explicit
     research-use-only banner, digest/seed/environment table, run-manifest
     table, sorted findings table, section metric summaries, framework-grouped
     reporting checklists, and limitations.
   - `to_csv_tables()` uses stdlib `csv` (`lineterminator="\n"`) to emit
     `run_manifests.csv`, `findings.csv`, `checklist.csv`,
     `section_summaries.csv`, plus structured tables derived from present
     sections (`site_classification.csv`, `site_survival.csv`,
     `decision_curve.csv`, `survival_decision_curve.csv`,
     `calibration_bins.csv`, `survival_calibration_bins.csv`,
     `signal_audit_features.csv`, and `cohort_missingness.csv`).
   - Atomic writers reuse `write_json_atomic` and equivalent
     `os.fsync` + `os.replace` writes with `overwrite=False` guards.

3. **Privacy and no-PHI posture:**
   - Supplied mappings (manifests, sections, and `extra_sections`) are
     recursively rejected with `ContractViolationError` if they contain raw
     DICOM PHI identifier keys (`PatientName`, `PatientID`, `PatientBirthDate`,
     `StudyDate`, `InstitutionName`, `ReferringPhysicianName`,
     `AccessionNumber`, `StudyInstanceUID`, `SeriesInstanceUID`,
     `SOPInstanceUID`), without echoing any offending value in error messages.
   - Pseudonymous cohort cluster keys produced by `CohortAuditResult`
     (`patient_id`, `case_id`, `site_id`, `repeat_patient_clusters`,
     `cross_site_patient_ids`, etc.) are explicitly preserved.
   - The thin `pynumbra report` CLI subcommand never persists raw input
     filesystem paths in exported JSON, Markdown, CSV, or manifest summaries;
     when recording file provenance, only SHA-256 content digests keyed by
     logical role/flag are stored.

4. **Honest four-state reporting-checklist semantics:**
   - Checklist items map actual supplied artifacts to representative topic
     identifiers inspired by **TRIPOD+AI (BMJ 2024)**, **CLAIM 2024**,
     **FUTURE-AI (BMJ 2025)**, and **PROBAST+AI (BMJ 2025)** (not a line-by-line
     official submission checklist) using four explicit states:
     - `verified`: concrete machine-verifiable evidence was supplied without
       blocking failures (any associated warning `finding_codes` are attached
       transparently in both the item record and rationale). Manifest-backed
       items require `status == "completed"` manifests plus relevant fields:
       `TRIPOD-AI-12` requires `seed` and `split_digest`; `CLAIM-15` requires
       `cohort_audit` (`split_digest` alone does not verify duplicate-record
       exclusion); `CLAIM-22` requires non-empty `environment` and
       `input_digests` or `seed`; and `FUTURE-AI-T1` requires non-empty
       `input_digests` or `model`. Known contract sections require at least one
       expected evidence key (empty `{}` sections remain
       `requires_human_review`).
     - `failed`: concrete computational failure was detected
       (`run_manifest.status == "failed"`, cohort `duplicate_case_ids` or
       `cross_site_patient_ids`, `error`/`critical` findings in the relevant
       section, `calibration.converged is False`, `recalibration.converged is
       False`, `attribution_sanity.passed_signed_check is False`, or
       `unsigned_input_artifact_detected is True`).
     - `not_applicable`: explicitly excluded by the declared `task_type` with
       no conflicting section evidence supplied.
     - `requires_human_review`: manuscript-prose, ethics, eligibility,
       intended-use, and governance items (`machine_verifiable=False`),
       manifests with `status == "empty"`, incomplete manifests or empty known
       sections, and any unprovided machine-verifiable item. `verified` is
       never fabricated on missing or incomplete evidence.

## Consequences

- `tests/unit/test_architecture.py` remains untouched and strictly enforced.
- Callers can compile identical reports from either live Python contract objects
  or previously serialized JSON artifacts, including via `pynumbra report`.
- Automated checklist output honestly distinguishes verified computational
  evidence from failures, explicit task exclusions, and human-review items.
- Because ingestion is duck-typed, typos inside arbitrary caller-supplied
  `extra_sections` are not schema-validated beyond strict JSON normalization,
  finding validation, and PHI-key rejection.
- Checklist mapping intentionally covers machine-verifiable PyNumbra artifacts
  and key human-review reminders; it is not a replacement for full journal
  peer review, regulatory documentation, or institutional governance approval.

## Alternatives Considered

- **Placing `AuditReport` inside `evaluation/` or a new top-level `reporting/`
  package:** Rejected because `evaluation/` should focus on task metrics and
  adding a new top-level package introduces unnecessary layering complexity
  when `artifacts/` already owns deterministic manifests and atomic writers.
- **Importing concrete `evaluation/` and `analysis/` classes into
  `artifacts/`:** Rejected because it violates the enforced acyclic package
  layering tested in `tests/unit/test_architecture.py`.
- **Adding PDF/HTML rendering dependencies (e.g., `weasyprint`, `pandas`,
  `jinja2`):** Rejected to keep core dependencies strictly at `numpy>=2.0` and
  `pydicom>=3.0` and guarantee deterministic, offline stdlib output.
- **Binary pass/fail checklist statuses or defaulting missing items to pass:**
  Rejected because manuscript prose, ethics, and governance cannot be verified
  from metrics alone, and fabricating `verified` undermines scientific trust.

## Open Questions

- Consider adding an optional schema-version compatibility registry if future
  contract revisions rename summary keys read by section extractors or CSV
  table builders.
