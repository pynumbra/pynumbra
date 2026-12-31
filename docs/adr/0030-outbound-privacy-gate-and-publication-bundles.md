# ADR-0030: Outbound Privacy Gate, Small-Cell Suppression, and Publication Bundles

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

Biomedical AI research audits eventually move from internal validation artifacts (`AuditReport`, `RunManifest`, cohort/site metrics, survival curves, decision curves, and orthogonal slice montages) to outbound tables, figures, and manuscript supplements. Without a reusable fail-closed outbound gate and deterministic export layer, four recurring risks emerge:

1. **Silent identifier and metadata leaks:** Matplotlib SVG/PDF/PNG exports embed timestamps, creator strings, or hashes; DOCX documents carry author metadata; tables and free-text captions can inadvertently carry host filesystem paths (`/Users/...`, `/home/...`, `C:\...`), raw DICOM UIDs (`1.2.840.*`, `2.25.*`), ISO calendar dates (`YYYY-MM-DD`), contact details (email/phone/SSN), or non-pseudonymous identifier values.
2. **Small-cell and complementary disclosure risk:** Reporting counts with `0 < n < k` (commonly `k = 5`) exposes small subgroups. Even when primary cells are masked as `<k`, a single suppressed cell in a row or column with a visible marginal total allows exact back-calculation by subtraction.
3. **Partial or leaked outputs on failure:** Writing directly into the target bundle directory leaves leaked or inconsistent files behind if a privacy check or format exporter fails halfway through.
4. **Heavyweight coupling:** Pulling `matplotlib`, `python-docx`, `scipy`, or `pandas` into `artifacts/` or top-level imports would break PyNumbra's lightweight core (`numpy` + `pydicom`, ADR-0002) and strict package layering (`tests/unit/test_architecture.py`).

This ADR records Phase 1 of PyNumbra's end-to-end privacy-to-publication pipeline, while establishing an optional upstream `deid_receipt` SHA-256 hook so a future Phase 2 de-identification command plugs in cleanly without breaking changes.

## Decision

1. **Shared pure-stdlib leak scanner (`src/pynumbra/core/_privacy.py`):**
   - Hoist compiled detection regexes, default pseudonymous identifier prefixes (`PAT_`, `CASE_`, `SITE_`, `SUBJ_`, `SAMPLE_`, `ID_`, `LES_`), default personal-identifier keys, and forbidden raw PHI keys into `core/_privacy.py` as the single source of truth shared across `artifacts/` and `viz/` (preserving the ADR-0029 precedent and strict package layering).
   - Never retain or echo matched raw sensitive text inside `RawLeakMatch`, violation records, findings, or exception messages.

2. **Fail-closed Outbound Privacy Gate (`src/pynumbra/artifacts/privacy_gate.py`):**
   - Pure stdlib contracts (frozen `slots=True`): `PrivacyGateConfig`, `PrivacyViolation`, `SmallCellSuppressionResult`, and `PrivacyGateResult` with strict RFC-8259 JSON (`allow_nan=False`), `.to_markdown()`, and deterministic static literal `Finding` codes.
   - `suppress_small_cells(...)` masks `0 < n < k` cells as `<k` (`k = 0` disables suppression strictly for public synthetic benchmarks), flags complementary suppression risks (`privacy_complementary_suppression_risk`, severity `"warning"`) whenever a row or column with a visible marginal total has exactly one suppressed cell, and supports optional iterative deterministic secondary suppression (`apply_complementary=True`).
   - `audit_export_privacy(...)` recursively inspects strings, nested JSON mappings/sequences, tables, captions, axis labels, and UTF-8 text/SVG files; enforces fail-closed rejection (`strict=True` raises `ContractViolationError` on any hard violation) using redacted violation summaries only.

3. **Deterministic Publication Tables (`src/pynumbra/artifacts/tables.py`):**
   - Pure stdlib + NumPy `PublicationTable` (frozen `slots=True`) with deterministic `.csv` (RFC-4180 LF), `.md`, clean LaTeX `booktabs` (`.tex` with single-pass escaping of `\`, `&`, `%`, `$`, `#`, `_`, `{`, `}`, `~`, `^`), and optional lazy `.docx` via `importlib.import_module("docx")` (stripping DOCX core properties author/last_modified_by/subject/comments/keywords; raising `UnsupportedInputError` when `python-docx` is absent, with zero `pyproject.toml` changes).
   - `build_table1_cohort_summary(...)` accepts `FeatureTable`, `CohortAuditResult`, or structured cohort mappings, formats continuous summaries (`median_iqr`, `mean_sd` with `ddof=0` matching `core/cohort_audit.py`, or `both`), categorical `n (%)`, per-variable missingness, optional site-stratified columns with max pairwise `|SMD|`, and enforces `suppress_small_cells` automatically.
   - `build_table2_evaluation_summary(...)` accepts `AuditReport`, `SiteGeneralizationReport`, `SiteSurvivalResult`, `CohortInstanceSegmentationResult`, or canonical metric mappings (or sequences thereof), formatting estimates as `point (95% CI)` with explicit provenance footnotes and small-cell suppression on counts.

4. **Journal-Ready Vector/Raster Figures (`src/pynumbra/viz/publication.py`):**
   - Uses lazy headless `FigureCanvasAgg` rendering through private helpers in `viz/plotting.py` (keeping all dynamic `matplotlib` imports inside `viz/plotting.py` and zero top-level optional imports).
   - Defines `single_column` (85 mm) and `double_column` (174 mm) presets, the Okabe-Ito colorblind-safe palette, and synced atomic export to `.svg`, `.pdf`, and 300/600 DPI `.png` with mandatory metadata stripping (`CreationDate=None`, `ModDate=None`, `Date=None`, blank `Creator`/`Producer`/`Author`/`Software`, fixed `svg.hashsalt="pynumbra-deterministic"`).
   - Privacy-gates all titles, axis labels, legend labels, annotations, rendered tick labels, and captions before writing any file.
   - Provides six publication plotters wired directly to live PyNumbra result dataclasses and serialized dicts: calibration (binary & survival with Wilson 95% CIs and optional recalibrated overlay), Kaplan-Meier survival with aligned small-cell-checked number-at-risk table, Vickers DCA (explicitly handling binary vs. survival schemas), selective-abstention risk-coverage curve, biology-vs-shortcut signal audit dotplot, and clean 3-view orthogonal slice montage (scale bar, orientation letters derived from `SpatialGeometry`, unit colorbar, zero DICOM header text).

5. **Staged Publication Bundle Orchestrator & CLI (`src/pynumbra/artifacts/publish.py`, `src/pynumbra/cli/main.py`):**
   - `publish_audit_bundle(...)` stages `tables/`, `figures/`, `checklists/` (`TRIPOD+AI`, `CLAIM 2024`, `FUTURE-AI`, `PROBAST+AI`, plus `checklist_all.json`), `report.json`, and `report.md` in a sibling temporary directory, scans structured payloads and every emitted text/SVG file through `audit_export_privacy(...)`, writes `privacy_gate.json` and `run_manifest.json` (SHA-256 digests of every emitted bundle file plus aggregate digest), and commits atomically via rename (with backup/rollback when `overwrite=True`). Blocked runs never create or modify the target output directory.
   - Keeps `artifacts/` strictly decoupled from `viz/` via an injectable `figure_renderer` callback; `pynumbra report --publish-bundle` wires `viz/publication.py` from `cli/main.py` while adding `--small-cell-k`, `--table-formats`, `--figure-formats`, `--journal-preset`, `--deid-receipt`, and `--skip-figures` (core-only mode without `matplotlib`).
   - Optional `deid_receipt` hook (`load_and_verify_deid_receipt`): validates JSON readability, computes raw SHA-256 digest, privacy-scans receipt contents without recording raw filesystem paths, and records `deid_receipt_sha256` plus sanitized summary keys in `run_manifest.json` for forward compatibility with future Phase 2 de-identification workflows.

## Consequences

- **Positive:**
  - Zero new required runtime dependencies and zero `pyproject.toml` or `uv.lock` changes.
  - Strict package layering and domain hygiene preserved.
  - Fail-closed staged writes prevent partial or leaked publication bundles on disk.
  - Redacted findings and exception messages eliminate secondary leakage through logs or reports.
  - Forward-compatible `deid_receipt_sha256` hook connects Phase 1 publication bundles to future Phase 2 de-identification receipts cleanly.
- **Negative:**
  - Heuristic regex scanning can occasionally produce false positives on legitimate text matching ISO date or phone-like numeric shapes (configurable via `PrivacyGateConfig`).
  - Binary raster/PDF metadata stripping relies on `matplotlib` backend metadata dictionaries; independent external inspection remains advisable for strict institutional release gates.
  - DOCX export requires users to install optional `python-docx` separately when needed.

## Alternatives Considered

- **Import `pynumbra.viz` directly inside `pynumbra.artifacts.publish`:** Rejected because it violates strict package layering (`artifacts/` may only import `core/`, `artifacts/`, and `errors/`). An injectable `figure_renderer` callback keeps layering clean while CLI wires both layers naturally.
- **Duplicate leak-detection regexes in `artifacts/privacy_gate.py` and `viz/publication.py`:** Rejected to avoid pattern drift between table/bundle scanning and figure-label scanning; hoisting `_privacy.py` into `core/` preserves a single source of truth.
- **Write files directly to `output_dir` and delete on failure:** Rejected because interrupted or blocked runs could temporarily expose leaked files in shared directories; sibling staging + atomic rename guarantees fail-closed isolation.
- **Add `python-docx` as a core or optional extra dependency in this branch:** Rejected to keep `pyproject.toml` and `uv.lock` untouched and avoid new required dependencies without explicit owner approval.

## Addendum (Optional Extra and Real-Dependency Verification)

The earlier decision to leave `python-docx` undeclared is superseded: `python-docx` and `matplotlib` are now declared as the optional `publish` extra (`pip install "pynumbra[publish]"`); core `[project].dependencies` are unchanged and all imports remain lazy. `tests/unit/test_publication_tables.py` exports Table 1 and Table 2 with real `python-docx`, reads them back, and inspects `docProps/core.xml`, `docProps/app.xml`, and `word/document.xml` for small-cell suppression, footnotes, and absence of author, host, or path metadata, closing `UR-001`.
