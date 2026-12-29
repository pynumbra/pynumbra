# Scientific Method Card: Signal Auditing, Cohort Integrity, and Decision Stability

- **Core modules:** `pynumbra.core.cohort_audit` (`CohortRow`, `PatientCluster`, `LabelDiscordanceSummary`, `CovariateSiteStats`, `CovariateShiftSummary`, `CohortAuditResult`, `audit_cohort_integrity`), `pynumbra.core.tabular` (`CombatParameters.transform`, `FeatureTable.apply_combat`, `FeatureTable.deduplicate_features`)
- **Analysis modules:** `pynumbra.analysis.signal_audit` (`FeatureSignalRecord`, `GroupComparisonRecord`, `GroupSignalRecord`, `SignalAuditResult`, `ShortcutTier`, `find_exact_duplicate_features`, `default_balanced_ridge_scorer`, `audit_feature_signals`), `pynumbra.analysis.fusion` (`FusionModelMetrics`, `FusionFoldSummary`, `FusionComparisonRecord`, `StackedFusionResult`, `evaluate_stacked_late_fusion`), `pynumbra.analysis.decision_stability` (`ThresholdCondition`, `DecisionTierRule`, `DecisionPolicy`, `DecisionEvaluation`, `CaseFlipRecord`, `DecisionFlipAuditResult`, `evaluate_decision_policy`, `audit_decision_flips`)
- **ADRs:** [ADR-0022](../adr/0022-signal-audit-attribution-sanity-and-out-of-sample-combat.md), [ADR-0025](../adr/0025-multi-instance-morphometry-decision-flip-audit-and-external-seg-adapters.md), [ADR-0026](../adr/0026-domain-agnostic-cohort-integrity-auditing.md), [ADR-0029](../adr/0029-statistical-inference-nested-cv-and-late-fusion.md)

## 1. Purpose & Scope

Provide pure-NumPy pre-modeling and post-modeling integrity checks for tabular, multi-omic, and cohort studies:

1. **Label-conditioned feature signal and site-shortcut audit** (`audit_feature_signals`) — separates within-site biological signal from label-confounded site scanner shortcuts, detects duplicate features and cross-site direction flips, and checks leave-site-out transportability.
2. **Out-of-sample ComBat and feature deduplication** (`CombatParameters.transform`, `FeatureTable.apply_combat`, `FeatureTable.deduplicate_features`) — applies previously fitted Empirical Bayes parameters without refitting, rejects unseen batches, and removes exact duplicate columns with lineage.
3. **Declarative decision policy and decision-flip audit** (`DecisionPolicy`, `evaluate_decision_policy`, `audit_decision_flips`) — maps scalar metrics (including `InstanceMorphometryResult.to_metric_dict()`) to ordered clinical/research tiers and measures reference-vs-candidate tier flips, escalation/de-escalation counts, and optional uncertainty-based flip detection.
4. **Pre-modeling cohort integrity audit** (`audit_cohort_integrity`) — audits rows, patients, sites, labels, and metadata for duplicates, cross-site patient collisions, placeholder/collapse identifiers, site-stratified missingness gaps, label discordance, prevalence spread, and covariate shift.
5. **Leak-free stacked late-fusion comparator** (`evaluate_stacked_late_fusion`) — evaluates whether candidate `FeatureTable` blocks add incremental outer-test discrimination (AUROC/AUPRC) and Brier-score accuracy beyond a `baseline_block` under nested CV with inner-OOF calibrators/meta-learners, identical shared outer-test masks, and paired patient-clustered bootstrap CIs.

Explicit exclusions: none of these methods establish clinical validity, causal claims, or safe deployment. They surface structured warnings and immutable JSON-safe reports.

## 2. Algorithms & Equations

### Feature Signal and Site-Shortcut Audit (`audit_feature_signals`)

- **Within-site signal & multiplicity control:** Per feature, tie-aware Mann-Whitney U AUROC (shared with `evaluate_classification`) is computed within each site (`min_site_samples=15` by default) and reported with direction (`"higher"`/`"lower"`). `FeatureSignalRecord` also reports `within_site_p_value` (two-sided site-stratified van Elteren test across qualifying sites) and `fdr_q_value` (Benjamini-Hochberg step-up FDR computed strictly over unique canonical non-duplicate evaluated features, with exact duplicates inheriting their canonical feature's q-value).
- **Raw vs. label-conditioned site separability & rank effect decomposition:** Raw site-separability AUROC measures how well a feature alone separates sites. Label-conditioned site-separability AUROC is computed within class-by-site strata (`min_stratum_samples=10` by default) so label confounding is removed. Alongside AUROC, `FeatureSignalRecord` computes Kruskal-Wallis rank effect sizes ($\eta^2_H$): `label_rank_eta2` (within-site target effect), `raw_site_rank_eta2` (unconditioned site effect), and `site_rank_eta2` (label-stratified site effect). When top unique `scanner_shortcut_risk` features exhibit `site_rank_eta2 > label_rank_eta2`, `audit_feature_signals` emits `site_rank_effect_dominates`.
- **Shortcut tiers (`ShortcutTier`):** `"clean_biological"`, `"moderate_site_shift"` (conditional site separability `>= moderate_shift_threshold=0.65`), and `"scanner_shortcut_risk"` (`>= shortcut_risk_threshold=0.75`). Cross-site directional agreement flags `site_direction_flip` when within-site directions disagree.
- **Duplicate detection (`find_exact_duplicate_features`):** Columns with identical values after treating aligned `NaN` entries as equal are grouped, emitting `duplicate_features_detected`.
- **Leave-site-out transportability, pooled CV & paired bootstrap comparisons:** Optional `feature_groups` are evaluated under strictly out-of-sample leave-site-out folds using `default_balanced_ridge_scorer` (median imputation, standardization, class-balanced L2 linear scorer fit only on training folds) or a custom `FitPredictFn`. A pooled-minus-within-site gap `>= simpson_gap_threshold=0.05` emits `pooled_lso_simpson_shift`. When `compare_pooled_vs_lso=True` (with `n_inner_splits >= 2`), each group is also evaluated via deterministic patient-grouped K-fold CV (`pooled_cv_auroc`, `lso_vs_pooled_delta` on `GroupSignalRecord`, falling back to unstratified folds with `pooled_cv_stratification_fallback` if patient labels conflict or strata are too small) and compared via paired patient-clustered bootstrap (`lso_vs_pooled_cv`). When `baseline_group` is supplied, every other evaluable group is compared against it on their shared finite OOF mask (`candidate_vs_baseline`) using `n_bootstrap`, `ci_level`, `patient_ids` (defaulting to `table.patient_ids`), and `seed`, returning `GroupComparisonRecord` entries on `SignalAuditResult.group_comparisons` with percentile CIs and Phipson-Smyth smoothed two-sided bootstrap p-values (emitting `group_comparison_skipped` or `group_comparison_not_significant` as applicable).
- **Perturbation stability:** Optional per-feature `perturbation_stability` scores (for example from `summarize_feature_perturbation_stability`) are attached to feature records.

### Stacked Late-Fusion Comparator (`evaluate_stacked_late_fusion`)

- **Shared pure-NumPy primitives (`pynumbra.core._metrics`):** Reuses `tie_aware_auroc`, `step_auprc` (hoisted as single source of truth from `pynumbra.evaluation.classification`), `brier_score`, `fit_calibration_intercept`, `fit_logistic_recalibration_2d`, `paired_bootstrap_auroc_diff`, and `paired_bootstrap_brier_diff` (`delta_brier = brier_a - brier_b`, negative favoring model A) with shared canonicalized cluster-index bootstrap resampling and Phipson-Smyth smoothed two-sided p-values.
- **Nested leak-free protocol:** Validates `>= 2` aligned `FeatureTable` blocks (preserving explicit `NaN` missingness) and either validates a caller-supplied `NestedSplitPlan` or deterministically constructs one via `nested_splits` with row-order-independent pseudonymous aliases (zero raw `patient_id` strings in errors, digests, JSON, or findings). Inside each outer fold, base scorers (default `default_balanced_ridge_scorer` or caller `FitPredictFn`) are trained strictly on inner-train folds to build inner OOF scores over `outer_train`. Single-block calibrators (`baseline_only`, each `candidate_only:<block>`) and the multi-block meta-learner (`"logistic"` damped Newton-Raphson L2 logistic regression or `"ridge"` L2 ridge clipped to `[0.0, 1.0]`) are fitted solely on `outer_train` inner OOF scores using training-fold-only median imputation (`all-NaN -> 0.0`) and z-score standardization (dropping zero-variance columns `sd <= 1e-8`). Base scorers are then refitted on full `outer_train` and evaluated on `outer_test`.
- **Shared-mask pooling & diagnostics:** All arms are evaluated on the identical shared finite outer-test mask (retaining single-class outer-test folds for pooled metrics with `fold_aurocs[fold_id] = None`). Reports AUROC, AUPRC, Brier score, observed/expected rate, O:E ratio, CITL intercept, calibration slope, paired patient-clustered bootstrap `delta_auroc` and `delta_brier` comparisons vs. baseline, per-fold summaries with fitted standardized meta weights, and non-PHI findings (`fusion_no_significant_auroc_gain`, `fusion_auroc_degradation`, `fusion_brier_degradation`, `fusion_calibration_drift`, `fusion_degenerate_inner_fold`, `fusion_degenerate_outer_fold`, `fusion_ridge_predictions_clipped`, `fusion_all_outer_folds_skipped`).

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

- `audit_feature_signals` requires a `FeatureTable`, binary labels with both classes present, and at least two distinct sites; feature names, rows, `baseline_group`, `n_inner_splits` (`>= 2`), `n_bootstrap` (`>= 10`), `ci_level` (in `(0.0, 1.0)`), `seed`, `compare_pooled_vs_lso`, and `patient_ids` are validated with explicit `InputError`.
- `audit_cohort_integrity` requires non-empty `case_id`/`patient_id` strings per row and validates all thresholds; invalid rows or containers raise `InputError`.
- `audit_decision_flips` requires non-empty equal-length reference and candidate sequences; flipping is measured only after both conditions are evaluated under the same `DecisionPolicy`.

## 4. Rejection Conditions & Findings

- **Fatal:** malformed rows, missing required identifiers, unknown ComBat batches, invalid thresholds, or mismatched audit inputs raise `InputError`; contract violations raise `ContractViolationError`.
- **Non-fatal findings:** `duplicate_features_detected`, `scanner_shortcut_risk`, `site_rank_effect_dominates`, `site_direction_flip`, `pooled_lso_simpson_shift`, `pooled_cv_stratification_fallback`, `group_comparison_skipped`, `group_comparison_not_significant`, `fusion_no_significant_auroc_gain`, `fusion_auroc_degradation`, `fusion_brier_degradation`, `fusion_calibration_drift`, `fusion_degenerate_inner_fold`, `fusion_degenerate_outer_fold`, `fusion_ridge_predictions_clipped`, `fusion_all_outer_folds_skipped`, `high_decision_flip_rate`, `missing_policy_metrics`, `weak_uncertainty_flip_detection`, `duplicate_case_ids`, `cross_site_patient_collision`, `placeholder_patient_ids`, `patient_id_collapse`, `site_missingness_disparity`, `label_discordance`, `site_prevalence_shift`, and `site_covariate_shift` (severities range through `error`/`critical` for cohort integrity failures).

## 5. Known Limitations

- Site-shortcut auditing requires multiple sites and class-by-site strata large enough to estimate AUROC; small strata are skipped rather than guessed.
- Leave-site-out transportability depends on the chosen scorer (`default_balanced_ridge_scorer` is a linear baseline, not a universal model proxy).
- ComBat harmonization assumes batch labels are known and never refits on held-out evaluation batches; using global train+test ComBat remains a leakage risk.
- Cohort integrity checks flag statistical anomalies (missingness, prevalence, SMD, discordance); they do not prove data errors or replace manual chart review.

## 6. Validation Evidence & References

- `tests/unit/test_signal_audit.py`, `tests/unit/test_statistical_primitives.py`, & `tests/unit/test_fusion.py`: synthetic shortcut labeling, within-site AUROC, site-stratified van Elteren p-values, canonical-only BH-FDR, Kruskal-Wallis `eta2_H` decomposition, duplicate detection, cross-site direction flips, leave-site-out vs. pooled CV comparisons, `step_auprc` tie parity vs. `evaluate_classification`, `brier_score`, paired patient-clustered bootstrap delta AUROC and delta Brier CIs / Phipson-Smyth p-values, spy-scorer proof of zero outer-test leakage in stacked late fusion, noise non-gain vs. complementary-signal gain, shared outer-test masks, logistic/ridge clipping, degenerate folds, row-permutation invariance, blocked-extras pure-NumPy smoke checks, and strict validation.
- `tests/unit/test_tabular_and_multimodal.py` and `tests/unit/test_radiobiology_nomenclature_and_radiomics.py`: out-of-sample ComBat transform/apply batch rejection and feature deduplication lineage.
- `tests/unit/test_decision_stability.py`: ordered first-match policy tiers, missing-metric failure, escalation/de-escalation counts, flip-detection AUROC, and risk-coverage.
- `tests/unit/test_cohort_audit.py`: duplicate/collision/placeholder/collapse detection, missingness gaps, label discordance and Cohen's kappa, prevalence spread, covariate SMD, Markdown/JSON export, and threshold validation.
- References:
  - Johnson, W. E., Li, C., & Rabinovic, A. (2007). *Adjusting batch effects in microarray expression data using empirical Bayes methods.* Biostatistics.
  - Song, Q., et al. (2012) / Nguyen, T., et al. (2021): debiased HSIC/CKA formulations reused by related representation checks.
  - Vickers, A. J., & Elkin, E. B. (2006). *Decision curve analysis.* Medical Decision Making (related decision-analytic context).
