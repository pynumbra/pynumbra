# Scientific Method Card: Signal Auditing, Cohort Integrity, and Decision Stability

- **Core modules:** `pynumbra.core.cohort_audit` (`CohortRow`, `PatientCluster`, `LabelDiscordanceSummary`, `CovariateSiteStats`, `CovariateShiftSummary`, `CohortAuditResult`, `audit_cohort_integrity`), `pynumbra.core.tabular` (`CombatParameters.transform`, `FeatureTable.apply_combat`, `FeatureTable.deduplicate_features`)
- **Analysis modules:** `pynumbra.analysis.signal_audit` (`FeatureSignalRecord`, `GroupSignalRecord`, `SignalAuditResult`, `ShortcutTier`, `find_exact_duplicate_features`, `default_balanced_ridge_scorer`, `audit_feature_signals`), `pynumbra.analysis.decision_stability` (`ThresholdCondition`, `DecisionTierRule`, `DecisionPolicy`, `DecisionEvaluation`, `CaseFlipRecord`, `DecisionFlipAuditResult`, `evaluate_decision_policy`, `audit_decision_flips`)
- **ADRs:** [ADR-0022](../adr/0022-signal-audit-attribution-sanity-and-out-of-sample-combat.md), [ADR-0025](../adr/0025-multi-instance-morphometry-decision-flip-audit-and-external-seg-adapters.md), [ADR-0026](../adr/0026-domain-agnostic-cohort-integrity-auditing.md)

## 1. Purpose & Scope

Provide pure-NumPy pre-modeling and post-modeling integrity checks for tabular, multi-omic, and cohort studies:

1. **Label-conditioned feature signal and site-shortcut audit** (`audit_feature_signals`) — separates within-site biological signal from label-confounded site scanner shortcuts, detects duplicate features and cross-site direction flips, and checks leave-site-out transportability.
2. **Out-of-sample ComBat and feature deduplication** (`CombatParameters.transform`, `FeatureTable.apply_combat`, `FeatureTable.deduplicate_features`) — applies previously fitted Empirical Bayes parameters without refitting, rejects unseen batches, and removes exact duplicate columns with lineage.
3. **Declarative decision policy and decision-flip audit** (`DecisionPolicy`, `evaluate_decision_policy`, `audit_decision_flips`) — maps scalar metrics (including `InstanceMorphometryResult.to_metric_dict()`) to ordered clinical/research tiers and measures reference-vs-candidate tier flips, escalation/de-escalation counts, and optional uncertainty-based flip detection.
4. **Pre-modeling cohort integrity audit** (`audit_cohort_integrity`) — audits rows, patients, sites, labels, and metadata for duplicates, cross-site patient collisions, placeholder/collapse identifiers, site-stratified missingness gaps, label discordance, prevalence spread, and covariate shift.

Explicit exclusions: none of these methods establish clinical validity, causal claims, or safe deployment. They surface structured warnings and immutable JSON-safe reports.

## 2. Algorithms & Equations

### Feature Signal and Site-Shortcut Audit (`audit_feature_signals`)

- **Within-site signal:** Per feature, tie-aware Mann-Whitney U AUROC (shared with
  `evaluate_classification`) is computed within each site (`min_site_samples=15` by default) and reported with direction (`"higher"`/`"lower"`).
- **Raw vs. label-conditioned site separability:** Raw site-separability AUROC measures how well a feature alone separates sites. Label-conditioned site-separability AUROC is computed within class-by-site strata (`min_stratum_samples=10` by default) so label confounding is removed.
- **Shortcut tiers (`ShortcutTier`):** `"clean_biological"`, `"moderate_site_shift"` (conditional site separability `>= moderate_shift_threshold=0.65`), and `"scanner_shortcut_risk"` (`>= shortcut_risk_threshold=0.75`). Cross-site directional agreement flags `site_direction_flip` when within-site directions disagree.
- **Duplicate detection (`find_exact_duplicate_features`):** Columns with identical values after treating aligned `NaN` entries as equal are grouped, emitting `duplicate_features_detected`.
- **Leave-site-out transportability:** Optional `feature_groups` are evaluated under strictly out-of-sample leave-site-out folds using `default_balanced_ridge_scorer` (median imputation, standardization, class-balanced L2 linear scorer fit only on training folds) or a custom `FitPredictFn`. A pooled-minus-within-site gap `>= simpson_gap_threshold=0.05` emits `pooled_lso_simpson_shift`.
- **Perturbation stability:** Optional per-feature `perturbation_stability` scores (for example from `summarize_feature_perturbation_stability`) are attached to feature records.

### Out-of-Sample ComBat (`CombatParameters.transform`, `FeatureTable.apply_combat`)

`CombatParameters` stores `feature_names`, `grand_mean`, `pooled_std`, per-batch location `gamma_star`, and scale `delta_star`. `transform(table, batches)` / `apply_combat(parameters, batches)` apply those fitted parameters to a new table without refitting and raise `InputError` for any batch not seen during fitting, preventing silent refit-on-test leakage. `FeatureTable.deduplicate_features(atol=1e-10)` drops duplicate columns and appends a `tabular.deduplicate_features` `ProcessingStep` lineage record.

### Decision Policies and Flip Auditing (`evaluate_decision_policy`, `audit_decision_flips`)

- A `DecisionPolicy(name, rules, default_tier, ordered_tiers)` evaluates ordered `DecisionTierRule` entries (first match wins). Each rule combines `ThresholdCondition(metric, op, value)` entries with `logic="all"` or `"any"`.
- Missing, `None`, or non-finite metric values evaluate to `False` (never silently pass) and are listed in `missing_metrics`, with a `missing_policy_metrics` finding at audit level.
- Optional `ordered_tiers` classifies tier transitions as escalations or de-escalations. `audit_decision_flips` reports flip counts/rates, tier confusion, condition attribution, and per-case `CaseFlipRecord` entries. Optional case-level `uncertainties` (higher = less certain) compute `flip_detection_auroc` and `flip_risk_coverage`.
- Findings: `high_decision_flip_rate` when the flip rate exceeds `max_flip_rate_warning=0.10`; `weak_uncertainty_flip_detection` when flip-detection AUROC is below `min_flip_auroc_warning=0.65`.

### Cohort Integrity Audit (`audit_cohort_integrity`)

Given `CohortRow(case_id, patient_id, site_id, timepoint, label, secondary_labels, metadata)` entries:

- **Row/identifier integrity:** Duplicate `case_id`s (`duplicate_case_ids`), cross-site reuse of one `patient_id` (`cross_site_patient_collision`), default/custom placeholder patient identifiers (`placeholder_patient_ids`), and excessive rows per patient or single-patient share (`patient_id_collapse`; defaults `max_cases_per_patient_warning=5`, `max_patient_share_warning=0.5`).
- **Longitudinal clusters (`PatientCluster`):** Repeated patients across timepoints are clustered without merging distinct patients.
- **Site-stratified missingness:** Collision-safe metadata keys (reserved names prefixed with `metadata.`) report per-site missingness gaps, warning at `> max_missingness_gap=0.15` (`site_missingness_disparity`).
- **Label discordance (`LabelDiscordanceSummary`):** Primary vs. secondary labels are compared with typed, precision-preserving label identities and pure-NumPy Cohen's $\\kappa$ plus nested confusion counts; discordance above `max_label_discordance=0.1` emits `label_discordance`.
- **Site prevalence and covariate shift:** Per-site label prevalence spread above `max_prevalence_spread=0.15` emits `site_prevalence_shift`. Numeric metadata report per-site finite summary statistics and pooled standardized mean difference $\\text{SMD} = (\\bar{x}_s - \\bar{x}) / s_{\\text{pooled}}$; $|\\text{SMD}| \\ge \\text{max\\_smd\\_warning}=0.2$ emits `site_covariate_shift`.
- `CohortAuditResult.to_dict()` is strict RFC-8259 JSON-safe (non-finite floats map to `None`) and `.to_markdown()` renders a deterministic provenance report.

## 3. Parameters & Safeguards

- `audit_feature_signals` requires a `FeatureTable`, binary labels with both classes present, and at least two distinct sites; feature names and rows are validated with explicit `InputError`.
- `audit_cohort_integrity` requires non-empty `case_id`/`patient_id` strings per row and validates all thresholds; invalid rows or containers raise `InputError`.
- `audit_decision_flips` requires non-empty equal-length reference and candidate sequences; flipping is measured only after both conditions are evaluated under the same `DecisionPolicy`.

## 4. Rejection Conditions & Findings

- **Fatal:** malformed rows, missing required identifiers, unknown ComBat batches, invalid thresholds, or mismatched audit inputs raise `InputError`; contract violations raise `ContractViolationError`.
- **Non-fatal findings:** `duplicate_features_detected`, `scanner_shortcut_risk`, `site_direction_flip`, `pooled_lso_simpson_shift`, `high_decision_flip_rate`, `missing_policy_metrics`, `weak_uncertainty_flip_detection`, `duplicate_case_ids`, `cross_site_patient_collision`, `placeholder_patient_ids`, `patient_id_collapse`, `site_missingness_disparity`, `label_discordance`, `site_prevalence_shift`, and `site_covariate_shift` (severities range through `error`/`critical` for cohort integrity failures).

## 5. Known Limitations

- Site-shortcut auditing requires multiple sites and class-by-site strata large enough to estimate AUROC; small strata are skipped rather than guessed.
- Leave-site-out transportability depends on the chosen scorer (`default_balanced_ridge_scorer` is a linear baseline, not a universal model proxy).
- ComBat harmonization assumes batch labels are known and never refits on held-out evaluation batches; using global train+test ComBat remains a leakage risk.
- Cohort integrity checks flag statistical anomalies (missingness, prevalence, SMD, discordance); they do not prove data errors or replace manual chart review.

## 6. Validation Evidence & References

- `tests/unit/test_signal_audit.py`: synthetic shortcut labeling, within-site AUROC, duplicate detection, cross-site direction flips, leave-site-out Simpson-shift detection, and strict validation.
- `tests/unit/test_tabular_and_multimodal.py` and `tests/unit/test_radiobiology_nomenclature_and_radiomics.py`: out-of-sample ComBat transform/apply batch rejection and feature deduplication lineage.
- `tests/unit/test_decision_stability.py`: ordered first-match policy tiers, missing-metric failure, escalation/de-escalation counts, flip-detection AUROC, and risk-coverage.
- `tests/unit/test_cohort_audit.py`: duplicate/collision/placeholder/collapse detection, missingness gaps, label discordance and Cohen's kappa, prevalence spread, covariate SMD, Markdown/JSON export, and threshold validation.
- References:
  - Johnson, W. E., Li, C., & Rabinovic, A. (2007). *Adjusting batch effects in microarray expression data using empirical Bayes methods.* Biostatistics.
  - Song, Q., et al. (2012) / Nguyen, T., et al. (2021): debiased HSIC/CKA formulations reused by related representation checks.
  - Vickers, A. J., & Elkin, E. B. (2006). *Decision curve analysis.* Medical Decision Making (related decision-analytic context).
