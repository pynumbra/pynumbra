# ADR-0029: Pure-NumPy Statistical Inference, Nested CV Splits, and Stacked Late-Fusion Comparator

- **Status:** Accepted
- **Date:** 2026-12-29

## Context

Multi-site biomedical AI studies routinely compare candidate feature blocks (e.g., imaging, radiomics, genomics, or proteomics) against established clinical baselines. Without rigorous statistical inference, nested cross-validation, and apples-to-apples probability calibration, common failure modes silently inflate claims:

1. Reporting pooled AUROCs or unadjusted p-values across repeated patients and correlated/duplicate features exaggerates statistical significance.
2. Comparing a candidate model tuned on the outer test set — or fitted globally before splitting — leaks held-out site or patient information into both base scorers and fusion meta-learners.
3. Comparing uncalibrated raw fusion scores against calibrated baselines conflates probability scaling with true incremental discrimination or Brier-score improvement.
4. Pulling heavyweight external libraries (`scipy`, `scikit-learn`, `pandas`) into `core/` or `analysis/` would break PyNumbra's lightweight dependency footprint (`numpy` + `pydicom`) and strict package layering (`analysis/` isolated from `evaluation/` and `imaging/`).

Track C Milestones 1 and 2 address these gaps in pure NumPy + Python stdlib with zero new runtime dependencies.

## Decision

1. **Shared Pure-NumPy Statistical Primitives (`src/pynumbra/core/_metrics.py`):**
   - Implement dependency-free, tie-aware statistical primitives shared across `core/`, `evaluation/`, and `analysis/` (keeping `analysis/` strictly decoupled from `evaluation/`):
     - `benjamini_hochberg_fdr` (exact step-up FDR q-values excluding `NaN` from `m`).
     - `mann_whitney_u_two_sided_pvalue` (tie-corrected asymptotic Mann-Whitney U with optional continuity correction).
     - `stratified_mann_whitney_pvalue` (van Elteren 1960 site-stratified two-sided rank test).
     - `kruskal_wallis_eta_squared` and `label_stratified_site_rank_eta_squared` (Tomczak & Tomczak 2014 rank effect size `eta2_H`).
     - `step_auprc` (hoisted from `pynumbra.evaluation.classification` as single source of truth; imported back there with identical tie handling).
     - `brier_score` (mean squared probability error validating binary `{0, 1}` labels and finite numeric probabilities in `[0.0, 1.0]`).
     - Canonicalized cluster-index bootstrap helpers shared by `paired_bootstrap_auroc_diff` (`PairedAurocDiffResult`) and `paired_bootstrap_brier_diff` (`PairedBrierDiffResult`), computing percentile CIs and Phipson-Smyth smoothed two-sided bootstrap p-values (`delta_brier = brier_a - brier_b`, negative favoring model A).
   - Reject booleans, strings/bytes, `±inf`, out-of-range probabilities, `n_bootstrap < 10`, and `ci_level` outside `(0, 1)` with `InputError`; emit zero raw `patient_id` strings in `.to_dict()` outputs (strict RFC-8259 JSON with non-finite floats mapped to `None`).

2. **Leakage-Free Nested Cross-Validation (`src/pynumbra/core/splits.py`):**
   - Provide frozen `slots=True` `NestedSplitFold` and `NestedSplitPlan` (with deterministic `.digest()` and `.to_dict()`) plus `nested_splits(..., outer_strategy="leave_site_out" | "group_kfold", n_outer_splits=5, n_inner_splits=5, stratify=False, patient_stratify_labels=None, seed=0)`.
   - Derive order-independent inner seeds via `sha256(f"{seed}:{outer_fold.fold_id}")` and enforce exact containment of every inner fold inside `outer_train` with zero patient overlap across `outer_train`/`outer_test` or inner folds and `outer_test`.

3. **Additive Statistical Inference in Signal Auditing (`src/pynumbra/analysis/signal_audit.py`):**
   - Extend `FeatureSignalRecord` with `within_site_p_value`, `fdr_q_value` (computed strictly over unique canonical non-duplicate features; duplicates inherit their canonical feature's q-value), `label_rank_eta2`, `raw_site_rank_eta2`, and `site_rank_eta2`.
   - Add `GroupComparisonRecord` and extend `GroupSignalRecord`/`SignalAuditResult`/`audit_feature_signals` with optional `baseline_group` paired patient-clustered bootstrap comparisons, `compare_pooled_vs_lso` patient-grouped K-fold CV comparison, and non-PHI diagnostic `Finding` codes (`pooled_cv_stratification_fallback`, `site_rank_effect_dominates`, `group_comparison_skipped`, `group_comparison_not_significant`).

4. **Leak-Free Stacked Late-Fusion Comparator (`src/pynumbra/analysis/fusion.py`):**
   - Provide frozen `slots=True` `FusionModelMetrics`, `FusionFoldSummary`, `FusionComparisonRecord`, `StackedFusionResult`, and `evaluate_stacked_late_fusion(...)`, exported from `pynumbra.analysis` and top-level `pynumbra`.
   - Require `>= 2` aligned `FeatureTable` blocks (including `baseline_block`) sharing identical `sample_ids` and `patient_ids` order while preserving explicit `NaN` missingness.
   - Validate caller-supplied `NestedSplitPlan` against aligned IDs and unique `outer_test` case/patient assignment (or deterministically build a pseudonymous plan via `nested_splits` with row-order-independent aliases so raw `patient_id` strings never leak into errors, digests, JSON, or `Finding` messages).
   - Inside each outer fold, train base scorers (defaulting to `default_balanced_ridge_scorer` or caller `FitPredictFn`) strictly on inner-train folds to build leak-free inner OOF scores on `outer_train`. Fit both single-block regularized calibrators (`baseline_only`, each `candidate_only:<block>`) and the multi-block regularized meta-learner (`"logistic"` damped Newton-Raphson L2 logistic regression or `"ridge"` L2 ridge clipped to `[0.0, 1.0]`) solely on `outer_train` inner OOF scores using training-fold-only median imputation (`all-NaN -> 0.0`) and z-score standardization (dropping columns with `sd <= 1e-8`). Refit base scorers on full `outer_train`, predict on `outer_test`, retain single-class `outer_test` folds for pooled evaluation (`fold_aurocs[fold_id] = None`), and evaluate all arms on the identical shared finite outer-test mask.
   - Report pooled AUROC, AUPRC, Brier score, observed/expected rate, O:E ratio, CITL intercept, calibration slope, paired patient-clustered bootstrap `delta_auroc` and `delta_brier` comparisons vs. baseline, per-fold summaries with fitted standardized meta weights, and honest non-PHI `Finding` diagnostics (`fusion_no_significant_auroc_gain`, `fusion_auroc_degradation`, `fusion_brier_degradation`, `fusion_calibration_drift`, `fusion_degenerate_inner_fold`, `fusion_degenerate_outer_fold`, `fusion_ridge_predictions_clipped`, `fusion_all_outer_folds_skipped`).

## Consequences

- **Positive:**
  - Zero new runtime dependencies; verified offline with optional packages (`scipy`, `sklearn`, `pandas`, `torch`, `lifelines`, `dcurves`, `nibabel`, `SimpleITK`) blocked in subprocess smoke tests.
  - Strict package layering preserved (`analysis/` never imports `evaluation/` or `imaging/`).
  - Single source of truth for `tie_aware_auroc`, `step_auprc`, `brier_score`, calibration, and paired patient-clustered bootstrap primitives.
  - Honest negative/degradation/drift reporting prevents over-claiming incremental multimodal gain.
  - Pseudonymous plan generation guarantees row-permutation invariance and prevents raw `patient_id` leakage.
- **Negative:**
  - Pure-NumPy bootstrap loops are slower than compiled C/GPU implementations for massive cohorts (acceptable for typical biomedical AI audit sizes of tens to thousands of cases).
  - Default linear base scorer (`default_balanced_ridge_scorer`) and linear meta-learners do not capture nonlinear cross-modal interactions unless callers supply a custom `FitPredictFn`.

## Alternatives Considered

- **Depend on `scipy.stats` and `scikit-learn` (`LogisticRegression`, `Ridge`, `average_precision_score`):** Rejected to preserve PyNumbra's lightweight core (`numpy` + `pydicom`, ADR-0002) and avoid pulling heavy transitive dependencies for straightforward analytical formulas and small-dimensional L2 Newton-Raphson fits.
- **Import `pynumbra.evaluation.classification` inside `pynumbra.analysis.fusion`:** Rejected because it violates strict package layering enforced by `tests/unit/test_architecture.py`; hoisting `step_auprc` into `pynumbra.core._metrics` matches ADR-0022's `tie_aware_auroc` precedent.
- **Global train+test calibration or uncalibrated score comparison:** Rejected because it leaks held-out target/score distributions and confounds scaling differences with incremental discrimination or Brier-score gain.
- **Single-class outer-test fold dropping:** Rejected because dropping small leave-site-out sites with only one outcome class biases pooled prevalence and loses held-out predictions; single-class folds are retained for pooled metrics with per-fold AUROC set to `None`.

## Open Questions

- Revisit nonlinear stacking heads (e.g., interaction terms or optional adapter-backed meta-learners) and survival/time-to-event late-fusion comparators (Harrell C-index / IPCW Brier paired bootstrap) if benchmark studies require them.
- Consider optional multiprocessing or vectorized matrix bootstrap if cohort sizes exceed tens of thousands of rows and bootstrap latency becomes noticeable.
