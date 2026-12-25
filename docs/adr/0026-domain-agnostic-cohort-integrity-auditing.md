# ADR-0026: Domain-Agnostic Pre-Modeling Cohort Integrity Auditing

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

Multi-site cohort tables can fail silently before model training or dataset splitting:
duplicate case rows inflate metrics, the same patient identifier can appear under multiple
sites, weak identifiers such as `unknown` or `n/a` can collapse many rows into one pseudo-patient,
site-specific missingness can create hidden selection effects, secondary label sources can disagree
with primary labels, and label prevalence or numeric metadata can shift sharply between sites.
Existing PyNumbra split and evaluation modules assume callers already supplied clean identifiers
and metadata, so there was no single pre-flight audit that reports these failures together.

## Decision

1. **Add a zero-dependency, framework-independent auditor in `pynumbra.core.cohort_audit`:**
   - Add frozen `slots=True` `CohortRow` with required non-empty string `case_id` and
     `patient_id`, optional `site_id`, `timepoint`, `label`, and read-only
     `secondary_labels`/`metadata` mappings. Accept either `CohortRow` sequences or plain
     mappings with strict `InputError` validation of required identifiers and containers.
   - Add `audit_cohort_integrity` with configurable thresholds and deterministic report fields.
2. **Report identity and multiplicity failures:**
   - Detect exact duplicate `case_id` values and emit an `"error"` severity finding alongside
     occurrence counts.
   - Report repeated `patient_id` clusters with sorted case IDs, distinct site labels, and
     longitudinal timepoint counts (including missing timepoint counts).
   - Detect cross-site patient collisions (the same `patient_id` under more than one distinct
     known `site_id`) and emit an `"error"` severity finding.
   - Detect default and user-configured placeholder `patient_id` values and flag patient ID
     collapse when the maximum cases per patient or single-patient case share exceeds
     configurable thresholds.
3. **Report site-stratified missingness:**
   - Treat `None`, empty or whitespace-only strings, and `NaN` as missing for `label` and every
     union metadata key, including keys absent from a row's metadata mapping. If a metadata key
     collides with reserved `"label"` or another generated field name, its report field name is
     repeatedly prefixed with `"metadata."` until unique so no metadata column is dropped.
   - Report overall and per-site missingness rates plus per-field cross-site gaps, emitting
     `site_missingness_disparity` warnings when a gap exceeds `max_missingness_gap` (default
     `0.15`). Rows without a site are grouped under `"__unspecified__"`.
4. **Report cross-source label discordance:**
   - For each secondary label source, compare rows where both primary and secondary labels are
     non-missing; report agreement/discordance rates, exact discordance count, per-site
     discordance breakdown, nested primary-to-secondary confusion counts, and pure-NumPy
     Cohen's kappa. Degenerate comparisons with zero expected disagreement return `None` for
     kappa; zero compared rows return `None` for agreement and kappa. Label identities preserve
     value type and numeric precision (for example integer `1` and string `"1"` are distinct),
     and only colliding display tokens are disambiguated in exported mappings so confusion
     counts, agreement, kappa, and prevalence stay internally consistent.
   - Emit `label_discordance` warnings when discordance rate exceeds `max_label_discordance`.
5. **Report cross-site prevalence and covariate shift:**
   - Compute per-site class counts and prevalence rates for non-missing labels plus maximum
     cross-site class prevalence spread, emitting `site_prevalence_shift` when spread exceeds
     `max_prevalence_spread` (default `0.15`).
   - For metadata fields whose non-missing values are all real numeric scalars (booleans
     excluded), compute per-site finite count, median, IQR, mean, population standard deviation
     (`ddof=0`), and pairwise standardized mean differences using pooled per-site population
     standard deviations. Emit `site_covariate_shift` when the maximum pairwise `|SMD|` is at
     least `max_smd_warning`. Infinite SMDs arise only for zero-variance sites with unequal
     means, trigger the warning, and serialize as `None` in strict JSON exports.
6. **Immutable, safe exports and additive finding severity:**
   - Add frozen `slots=True` report models (`CohortAuditResult`, `PatientCluster`,
     `LabelDiscordanceSummary`, `CovariateSiteStats`, `CovariateShiftSummary`) with
     `MappingProxyType`-backed mappings, deterministic `.to_markdown()`, and strict RFC-8259
     JSON-safe `.to_dict()` that maps non-finite floats to `None` and emits no raw file paths.
   - Extend `FindingSeverity` additively with `"error"` and `"critical"` so integrity failures
     can carry explicit higher severity while preserving existing `"info"` and `"warning"`
     behavior.
   - Re-export public symbols from `pynumbra.core` and `pynumbra`, keeping `core/` limited to
     stdlib, NumPy, and `pynumbra.errors` with no new required dependencies.

## Consequences

- Callers can audit cohort tables before training or splitting with one call and export a
  deterministic Markdown report or strict JSON payload for provenance logs.
- Duplicate case IDs and cross-site patient collisions carry `"error"` severity, while
  placeholder, collapse, missingness, discordance, prevalence, and covariate warnings carry
  `"warning"` severity.
- `pyproject.toml` dependencies remain unchanged and no optional package is imported at module
  import time or during auditing.
- `core/cohort_audit.py` is covered above 95% branch/line coverage by synthetic known-answer
  unit tests for all checks and edge regimes.

## Alternatives Considered

- **Using scikit-learn for Cohen's kappa or overlap weighting for SMD:** Rejected because core
  must not import optional ML libraries; the auditor computes exact confusion-matrix kappa and
  pooled-variance SMD directly with NumPy.
- **Raising exceptions on cohort integrity failures:** Rejected because preprocessing audits must
  report all failures together in one immutable report while still failing loudly on malformed
  input rows or invalid thresholds.
- **Silently dropping rows with missing site IDs or missing metadata keys:** Rejected because
  dropping rows hides selection effects; missing values are counted explicitly and site-less rows
  remain in an explicit unspecified bucket.
- **Keeping only `"info"`/`"warning"` Finding severities:** Rejected because duplicate cases and
  cross-site patient collisions require explicit higher-severity signaling; extending the
  literal is backward-compatible for existing callers.
