# Multi-Site Splits, TRIPOD+AI Calibration, Survival Parity, Cohort Integrity, and AuditReport

Implements **ADR-0023** plus pre-modeling cohort integrity (`UC-004`), survival external-recalibration parity (`UC-005`), nested CV (`UC-006`), and publication-grade reporting (`UC-007`).

## 1. Purpose & Scope

Pure-NumPy + stdlib framework for leakage-free multi-site evaluation, pre-flight cohort/label integrity auditing, binary and right-censored survival calibration/recalibration, clinical selective abstention triage, and deterministic TRIPOD+AI / CLAIM / FUTURE-AI provenance reporting.

- **Public APIs:**
  - `pynumbra.core.splits`: `CaseRecord.site_id`, `CrossValidationFold`, `CrossValidationPlan`, `group_kfold_cases`, `leave_site_out_splits`, `NestedSplitFold`, `NestedSplitPlan`, `nested_splits`
  - `pynumbra.analysis.uncertainty`: `calibration_metrics`, `fit_probability_recalibrator`, `ProbabilityRecalibrator`, `selective_classification_curve`
  - `pynumbra.evaluation.external`: `evaluate_site_classification`, `SiteClassificationSummary`, `SiteGeneralizationReport`
  - `pynumbra.evaluation.cohort_integrity`: `audit_cohort_integrity`, `CohortIntegrityReport`
  - `pynumbra.evaluation.survival`: `compute_integrated_brier_score`, `evaluate_survival_calibration`, `fit_survival_recalibrator`, `SurvivalRecalibrator`, `evaluate_site_survival`
  - `pynumbra.evaluation.decision`: `evaluate_survival_decision_curve`
  - `pynumbra.artifacts.audit_report`: `build_audit_report`, `write_audit_report`, `AuditReport`
- **Exclusions:** Does not infer clinical deployability; synthetic demo reports are explicitly labeled `is_synthetic_demo=True`.

## 2. Algorithm & Equations

- **Binary calibration (TRIPOD+AI):** `O/E = mean(y) / mean(p)`, calibration-in-the-large intercept `alpha` solving `mean(sigmoid(alpha + logit(p))) = mean(y)`, and 2D logistic calibration slope/intercept (`"intercept"`, `"platt"`, `"temperature"`).
- **Binary reliability semantics:** `bin_accuracies` equals the observed positive-class event rate `mean(y == 1)` per bin (`"Observed Event Rate (fraction)"` vs `"Mean Predicted Probability"`).
- **Survival recalibration (cloglog link):** `S_cal(tau | S_raw) = exp(-exp(alpha + beta * log(-log(S_raw))))` fit by regularized IPCW negative log-likelihood (`"baseline_hazard"` fixes `beta = 1`; `"slope_intercept"` fits both).
- **Integrated Brier Score (IBS):** Time-normalized trapezoidal integral of Graf et al. (1999) IPCW Brier score across sorted valid horizons.
- **Horizon survival DCA:** Vickers et al. (2008) Net Benefit using Kaplan-Meier event risk `1 - S_KM(tau)` overall and within screen-positive (`1 - S(tau) >= p_t`) subgroups.
- **Cohort integrity audit:** Detects duplicate `record_id`, duplicate `(patient_id, timepoint)`, collapsed/placeholder patient IDs (hashed via SHA-256 prefix — never emitting raw IDs), cross-site patient overlap, site-stratified missingness spikes, cross-source label discordance, prevalence gaps, and maximum pairwise standardized mean difference (SMD).
- **AuditReport:** Deterministic SHA-256 digested JSON/Markdown/CSV bundle with automated checklist evaluation for **TRIPOD+AI (2024)**, **CLAIM (2024)**, and **FUTURE-AI (2025)**.

## 3. Parameters & Tolerances

- Probability clipping `eps = 1e-6`; survival probability clipping for cloglog `eps = 1e-6`.
- Default cohort integrity thresholds: `collapse_min_records = 5`, `missingness_spike_delta = 0.20`, `prevalence_gap_threshold = 0.15`, `smd_threshold = 0.25`.
- Default survival drift threshold: `drift_oe_tolerance = 0.15`.

## 4. Rejection Conditions & Findings

- `leave_site_out_splits` raises `MissingMetadataError` on missing `site_id` and `ContractViolationError` on cross-site patient overlap.
- `nested_splits` verifies zero patient/site overlap between every inner fold and the corresponding outer test fold.
- Findings: `calibration_mean_drift`, `calibration_slope_misaligned`, `selective_abstention_rule_out_only`, `selective_abstention_uninformative`, `site_calibration_drift`, `duplicate_record_ids`, `collapsed_patient_ids_detected`, `cross_site_patient_overlap`, `site_missingness_spike`, `cross_source_label_discordance`, `site_prevalence_shift`, `site_covariate_shift`, `survival_calibration_mean_drift`, `pooled_site_c_index_gap`.

## 5. Known Limitations

- IPCW weighting assumes censoring is independent of event times conditional on the cohort (no covariate-dependent censoring model).
- Automated reporting checklist states (`passed`/`failed`/`unverified`) assess machine-verifiable provenance artifacts only, not clinical study design quality.

## 6. Validation Evidence & References

- Verified by `tests/unit/test_splits.py`, `tests/unit/test_calibration_and_abstention.py`, `tests/unit/test_site_classification_and_serialization.py`, `tests/reference/test_calibration_sklearn_parity.py`, and `tests/unit/test_remediation_regressions.py`.
- Collins et al. (2024), *TRIPOD+AI statement*, BMJ.
- Tejani et al. (2024), *CLAIM 2024 update*, Radiology: AI.
- Lekadir et al. (2025), *FUTURE-AI*, BMJ.
- Vickers, Cronin, Elkin & Gonen (2008), *Extensions to decision curve analysis*, BMC Med Inform Decis Mak.
