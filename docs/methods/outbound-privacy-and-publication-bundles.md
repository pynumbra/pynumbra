# Scientific Method Card: Outbound Privacy Gate, Publication Tables, and Staged Audit Bundles

- **Core primitives:** `pynumbra.core._privacy` (private shared leak scanner: `scan_string_for_leaks`, `DEFAULT_ALLOWED_PSEUDONYM_PREFIXES`, `DEFAULT_PSEUDONYM_ID_KEYS`, `FORBIDDEN_PHI_KEYS_EXACT`, `FORBIDDEN_PHI_KEYS_LOWER`)
- **Artifacts modules:** `pynumbra.artifacts.privacy_gate` (`PrivacyGateConfig`, `PrivacyViolation`, `SmallCellSuppressionResult`, `PrivacyGateResult`, `suppress_small_cells`, `audit_export_privacy`), `pynumbra.artifacts.tables` (`PublicationTable`, `escape_latex`, `build_table1_cohort_summary`, `build_table2_evaluation_summary`, `export_publication_table`, `export_table_docx`), `pynumbra.artifacts.publish` (`PublishedBundleResult`, `load_and_verify_deid_receipt`, `publish_audit_bundle`)
- **Visualization module (optional `[viz]`):** `pynumbra.viz.publication` (`JOURNAL_PRESETS`, `OKABE_ITO_PALETTE`, `OKABE_ITO_CYCLE`, `JournalPreset`, `export_publication_figure`, `plot_calibration_publication`, `plot_kaplan_meier_publication`, `plot_decision_curve_publication`, `plot_risk_coverage_publication`, `plot_signal_audit_dotplot`, `plot_slice_montage_publication`)
- **ADR:** [ADR-0030](../adr/0030-outbound-privacy-gate-and-publication-bundles.md)

## 1. Purpose & Scope

Provide a fail-closed, deterministic pipeline from internal audit artifacts (`AuditReport`, `CohortAuditResult`, `FeatureTable`, evaluation dataclasses, and `SpatialImage` volumes) to outbound manuscript tables, journal-ready figures, reporting checklists, and provenance-tracked publication bundles—without adding new required runtime dependencies or violating package layering (`artifacts/` remains decoupled from `viz/` via `FigureRendererFn`).

Explicit exclusions: automated regex/key scanning and small-cell suppression are outbound technical safeguards, not a legal HIPAA/GDPR de-identification certification; users remain responsible for upstream clinical de-identification and human review of free-text manuscript prose.

## 2. Algorithms & Safeguards

- **Redacted Leak Scanning (`audit_export_privacy`):**
  - Inspects nested JSON structures, strings, table cells, captions, axis/tick/legend labels, and emitted UTF-8 text/SVG files for host filesystem paths (`/Users/...`, `/home/...`, `/var/folders/...`, `/private/var/...`, Windows drive paths), raw DICOM UIDs (`1.2.840.*`, `2.25.*`), ISO calendar dates (`YYYY-MM-DD`), email/phone/SSN patterns, labeled `MRN`/`Patient ID` strings, forbidden raw PHI/DICOM keys (`PatientName`, `PatientID`, `StudyDate`, etc.), and identifier values under `pseudonym_id_keys` lacking an allowed prefix (`PAT_`, `CASE_`, `SITE_`, `SUBJ_`, `SAMPLE_`, `ID_`, `LES_`).
  - Violation objects (`PrivacyViolation`) and `ContractViolationError` messages never retain or echo matched raw sensitive text.
- **Small-Cell & Complementary Disclosure Suppression (`suppress_small_cells`):**
  - Primary masking replaces counts satisfying `0 < n < k` (default `k = 5`; `0` disables suppression strictly for public synthetic benchmarks) with `"<k"`.
  - Whenever a row or column with a visible marginal total has exactly one suppressed cell, `privacy_complementary_suppression_risk` (`severity="warning"`) is emitted because the masked count could be recovered by subtraction. Setting `apply_complementary=True` iteratively masks the smallest remaining non-zero cell in each at-risk marginal.
- **Deterministic Publication Tables (`build_table1_cohort_summary`, `build_table2_evaluation_summary`):**
  - Table 1 accepts `FeatureTable`, `CohortAuditResult`, or cohort mappings; summarizes continuous variables as `median [IQR]`, `mean (SD)` (`ddof=0`), or `both`, categorical counts as `n (%)`, missingness, and optional site-stratified columns with max pairwise $|\text{SMD}|$; and applies `small_cell_k` suppression automatically.
  - Table 2 accepts `AuditReport`, `SiteGeneralizationReport`, `SiteSurvivalResult`, `CohortInstanceSegmentationResult`, canonical metric mappings, or sequences thereof, formatting estimates as `point (95% CI)` with provenance footnotes.
  - `export_publication_table` writes deterministic `.csv` (RFC-4180 LF), `.md`, LaTeX `booktabs` (`.tex` via single-pass `escape_latex`), and optional metadata-stripped `.docx` (lazy `python-docx`).
- **Headless Journal Figures (`pynumbra.viz.publication`):**
  - Renders via headless `FigureCanvasAgg` (consolidated in `viz/plotting.py`) using `single_column` (`85 mm`) and `double_column` (`174 mm`) `JOURNAL_PRESETS` and the Okabe-Ito colorblind-safe palette.
  - `export_publication_figure` sets deterministic `svg.hashsalt`, strips timestamps/creator/author/software metadata on `.svg`, `.pdf`, and `.png` exports, and privacy-checks all figure text and captions before writing.
  - `plot_slice_montage_publication` renders 3-view orthogonal slices with physical aspect ratios, mm scale bars, anatomical orientation letters derived from `SpatialGeometry`, and unit colorbars with zero DICOM header text.
- **Staged Atomic Bundle Publishing (`publish_audit_bundle`):**
  - Stages `tables/`, `figures/`, `checklists/` (`TRIPOD+AI`, `CLAIM 2024`, `FUTURE-AI`, `PROBAST+AI`, `checklist_all.json`), `report.json`, and `report.md` in a sibling temporary directory; runs `audit_export_privacy` across structured payloads and emitted UTF-8/SVG files; writes `privacy_gate.json` and `run_manifest.json` (with SHA-256 digests of every bundle file plus optional `deid_receipt_sha256` from `load_and_verify_deid_receipt`); and commits atomically via rename (with rollback on failure when `overwrite=True`).

## 3. Parameters & Tolerances

- `PrivacyGateConfig` defaults to `small_cell_k=5`, `strict=True`, `check_pseudonym_prefixes=True`, `check_complementary_suppression=True`, `allow_host_paths=False`, `check_dicom_uids=True`, `allow_iso_dates=False`, and `check_contact_info=True`.
- `export_publication_figure` requires `dpi >= 72` (default `300`) and pseudonymous `name` matching `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`.
- `publish_audit_bundle` rejects conflicting `small_cell_k` vs. `privacy_config.small_cell_k` with `InputError` and allows `skip_figures=True` for core-only environments without `matplotlib`.

## 4. Rejection Conditions & Findings

- Hard privacy leaks under `strict=True` raise `ContractViolationError` before creating or modifying `output_dir`, reporting only redacted static codes (`privacy_host_path_detected`, `privacy_dicom_uid_detected`, `privacy_iso_date_detected`, `privacy_email_detected`, `privacy_phone_detected`, `privacy_ssn_detected`, `privacy_non_pseudonymous_id`, `privacy_phi_key_detected`, `privacy_forbidden_term_detected`).
- Non-fatal diagnostic findings: `privacy_small_cell_suppressed` (`info`) and `privacy_complementary_suppression_risk` (`warning`).
- `export_table_docx` raises `UnsupportedInputError` when optional `python-docx` is not installed; `viz.publication` raises `UnsupportedInputError` when optional `matplotlib` (`[viz]`) is not installed.

## 5. Known Limitations

- Regex-based scanning can flag legitimate text that resembles ISO calendar dates or North American phone formats; adjust `PrivacyGateConfig` flags explicitly for non-PHI synthetic benchmarks when appropriate.
- Raster PNG and PDF metadata stripping relies on `matplotlib` backend metadata dictionaries; verify outputs with institutional inspection tools when required by external governance.
- `audit_export_privacy` checks UTF-8 text and SVG payloads; it does not perform OCR on rasterized PNG pixels.

## 6. Validation Evidence & References

- Unit and contract tests in `tests/unit/test_privacy_gate.py`, `tests/unit/test_publication_tables.py`, and `tests/unit/test_publication_figures.py`.
- End-to-end CLI and staged atomic bundle rollback/privacy-blocking tests in `tests/integration/test_publish_bundle_cli.py`.
- Architecture layering enforcement in `tests/unit/test_architecture.py`.
- Standards & palette references: Okabe & Ito, *Color Universal Design (CUD)* (2008); Collins et al., TRIPOD+AI (*BMJ* 2024); Tejani et al., CLAIM 2024 (*Radiology: Artificial Intelligence* 2024); Lekadir et al., FUTURE-AI (*BMJ* 2025); Moons et al., PROBAST+AI (*BMJ* 2025).
