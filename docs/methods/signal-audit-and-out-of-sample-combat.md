# Signal Audit, Attribution Sanity, Out-of-Sample ComBat, and Nested Late Fusion

Implements **ADR-0022** plus statistical inference and nested cross-validation extensions (`UC-006`).

## 1. Purpose & Scope

Framework-independent, pure-NumPy diagnostics for distinguishing transportable biological signal from acquisition/site shortcuts, preventing ComBat cross-validation leakage, quantifying attribution faithfulness across multiple reference baselines, and comparing clinical baselines against auxiliary late fusion without leakage.

- **Public APIs:**
  - `pynumbra.analysis.signal_audit`: `audit_feature_signals`, `find_exact_duplicate_features`, `default_balanced_ridge_scorer`, `compute_benjamini_hochberg_fdr`, `paired_bootstrap_delta_auroc`, `compare_clinical_late_fusion`
  - `pynumbra.analysis.attribution`: `compare_attribution_randomization`, `evaluate_deletion_faithfulness`, `evaluate_insertion_faithfulness`, `compare_faithfulness_baselines`
  - `pynumbra.core.tabular`: `CombatParameters.transform`, `FeatureTable.apply_combat`, `FeatureTable.deduplicate_features`
  - `pynumbra.models.pytorch`: `randomize_pytorch_model` (lazy `torch`, non-mutating copy)
- **Exclusions:** Does not establish causal biology; single-feature ranking does not replace multivariable modeling.

## 2. Algorithm & Equations

- **Label-conditioned site separability:** Evaluates one-vs-rest site AUROC separately within `y == 0` and `y == 1`, weighted by stratum sample count, preventing outcome-prevalence differences across sites from falsely flagging clean biological features as scanner shortcuts.
- **Within-site AUROC & Simpson gap:** Sample-weighted mean symmetrized (folded, `>= 0.5`) tie-aware Mann-Whitney U AUROC (`pynumbra.core._metrics.tie_aware_auroc`). `simpson_gap = weighted_within_site_auroc - pooled_lso_auroc`.
- **Patient-clustered paired-bootstrap delta-AUROC & BH-FDR:** When `n_bootstrap > 0`, resamples patient clusters (`table.patient_ids`) within each site stratum to compute confidence intervals and continuity-corrected two-sided p-values `min(1, 2 * (min(n<=0, n>=0) + 1) / (B + 1))` for `delta_auroc = within_site_auroc - 0.5` (preserving folded direction alignment), adjusted across unique non-duplicate features via monotone Benjamini-Hochberg step-up q-values.
- **Insertion & deletion faithfulness across baselines:** Masks/restores top-`k` `|attribution|` elements versus `n_random_trials` matched random controls across `zero`, `mean`, `noise`, and pure-NumPy separable box-`blur` baselines, summarizing `faithfulness_ratio = top_abs_delta / max(random_abs_delta, 1e-12)` via trapezoidal AUC.
- **Out-of-sample ComBat:** Fits `CombatParameters` strictly on training batches and applies `.transform(table, batches)` to held-out cohorts without refitting; unseen batches raise `ContractViolationError`.
- **Nested late fusion:** Uses `pynumbra.core.splits.nested_splits` to fit clinical-only and auxiliary-only balanced ridge scorers and select the convex blend weight `alpha in [0, 1]` strictly inside inner folds before evaluating out-of-fold on the outer test fold.

## 3. Parameters & Tolerances

- Default shortcut thresholds: `moderate_shift_threshold = 0.65`, `shortcut_risk_threshold = 0.75`, `simpson_gap_threshold = 0.05`.
- Minimum support floors: `min_site_samples = 15`, `min_stratum_samples = 10`.
- Default faithfulness baselines: `("zero", "mean", "noise", "blur")`; fractions `(0.05, 0.10, 0.20, 0.40)`.
- `randomize_pytorch_model` uses `copy.deepcopy` + `torch.random.fork_rng(devices=[])` so the source module and global RNG state are never mutated.

## 4. Rejection Conditions & Findings

- Non-binary/single-class labels, `< 2` sites, non-finite inputs, or mismatched lengths raise `InputError`.
- Unseen batch labels in `CombatParameters.transform` raise `ContractViolationError`.
- Non-fatal findings: `duplicate_features_detected`, `scanner_shortcut_risk`, `site_direction_flip`, `pooled_lso_simpson_shift`, `unsigned_magnitude_input_artifact`, `insertion_faithfulness_below_random`, `attribution_baseline_sensitivity_detected`, `late_fusion_increment_inconclusive`.

## 5. Known Limitations

- Empirical Bayes ComBat assumes location-scale additive/multiplicative batch effects; severe nonlinear domain shift requires separate modeling.
- Bootstrap CIs assume independent patients/sites when `patient_ids` are supplied; very small sites yield wide intervals or omit CIs.

## 6. Validation Evidence & References

- Verified by `tests/unit/test_signal_audit.py`, `tests/unit/test_attribution_sanity.py`, and `tests/unit/test_remediation_regressions.py`.
- Adebayo et al. (2018), *Sanity Checks for Saliency Maps*, NeurIPS.
- Benjamini & Hochberg (1995), *Controlling the False Discovery Rate*, JRSS-B.
- Johnson, Li & Rabinovic (2007), *Adjusting batch effects in microarray expression data using empirical Bayes methods*, Biostatistics.
