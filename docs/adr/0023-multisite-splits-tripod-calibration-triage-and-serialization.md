# ADR-0023: Multi-Site Splits, TRIPOD+AI Calibration & Recalibration, Selective Abstention, and Safe Serialization

- **Status:** Accepted
- **Date:** 2026-12-22

## Context

Multi-site validation and uncertainty-guided deployment studies require rigorous, framework-independent primitives beyond single train/val/test splits and reliability bins:

1. **Cross-validation and multi-site leakage prevention:** Benchmarks frequently require deterministic patient-grouped K-fold CV and strict leave-site-out (LSO) splits that reject missing site metadata and detect the same patient appearing across multiple institutions.
2. **TRIPOD+AI calibration, leak-free recalibration, and clinical abstention:** ECE and Brier score alone miss mean shift (O/E ratio / CITL intercept) and over-/under-confidence (logistic calibration slope). Post-hoc recalibration must be frozen and fit strictly on a held-out calibration split, and selective abstention must report retained/deferred PPV, NPV, and sensitivity rather than accuracy alone so rule-out-only triage and uninformative uncertainty are surfaced immediately.
3. **Cohort-level multi-site generalization:** Pooled AUROC and pooled calibration hide cross-site offset/prevalence Simpson's paradox and site-specific drift.
4. **JSON-safe contract serialization:** Frozen dataclasses holding `MappingProxyType` or NumPy arrays fail under naive `dataclasses.asdict()` calls in notebook and export pipelines.

## Decision

1. **Share pure-NumPy logistic calibration primitives in `pynumbra.core._metrics`:** Add `clip_probabilities`, `sigmoid`, `logit`, `binary_predictive_entropy`, `fit_calibration_intercept`, `fit_logistic_recalibration_2d`, `fit_temperature_scaling`, and `compute_binned_calibration` so both `analysis/uncertainty.py` and `evaluation/external.py` reuse a single canonical implementation with zero duplication and intact `analysis/` vs. `evaluation/` isolation. Avoid `np.trapz`/`np.trapezoid` by using explicit vectorized trapezoidal sums for NumPy 1.x/2.x portability.
2. **Extend `pynumbra.core.splits`:** Add optional `CaseRecord.site_id` (validated via `validate_identifier`), frozen `slots=True` `CrossValidationFold` and `CrossValidationPlan`, `group_kfold_cases`, and strict `leave_site_out_splits` raising `MissingMetadataError` on missing `site_id` and `ContractViolationError` on cross-site patient leakage.
3. **Upgrade `pynumbra.analysis.uncertainty`:** Extend `CalibrationResult` / `calibration_metrics` backward-compatibly with `observed_rate`, `expected_rate`, `oe_ratio`, `calibration_intercept`, `calibration_slope`, `converged`, RFC-8259 JSON-safe `.to_dict()`, and `calibration_mean_drift` / `calibration_slope_misaligned` findings. Add frozen `ProbabilityRecalibrator` / `fit_probability_recalibrator` (`"intercept"`, `"platt"`, `"temperature"`) and `SelectiveClassificationPoint` / `SelectiveClassificationResult` / `selective_classification_curve` with `selective_abstention_rule_out_only` and `selective_abstention_uninformative` findings.
4. **Add cohort-level multi-site evaluation in `pynumbra.evaluation.external`:** Keep `evaluate_external_validation` unchanged and add `SiteClassificationSummary`, `SiteGeneralizationReport`, and `evaluate_site_classification` emitting `site_calibration_drift` and `pooled_site_simpson_shift` findings.
5. **Polish contract serialization:** Add metadata-only `.to_dict()` aliases on `PredictionBundle`, `GradientResult`, and `AnalysisResult`, and recursively unwrap nested `MappingProxyType`, NumPy scalars, arrays (metadata-only SHA-256 summaries in `analysis/contracts.py`), and non-finite floats without mutating frozen fields.
6. **Domain-agnostic scope:** Keep core/analysis/evaluation strictly free of optional ML/imaging extras and verify exclusively on synthetic known-answer fixtures plus scikit-learn parity under `tests/reference/`.

## Consequences

- Multi-site K-fold/LSO CV plans, TRIPOD+AI calibration/recalibration, selective triage curves, and cohort-level site audits run purely on NumPy + stdlib with deterministic SHA-256 digests and strict RFC-8259 JSON serialization.
- Existing `CaseRecord`, `SplitAssignment`, `CalibrationResult`, `evaluate_external_validation`, `PredictionBundle`, and `AnalysisResult` callers remain backward compatible.

## Alternatives Considered

- **Fitting recalibration via `scikit-learn` in `analysis/`:** Rejected per ADR-0002 to keep `core/` and `analysis/` dependency-free; `sklearn.linear_model.LogisticRegression` is used solely as a reference cross-check under `tests/reference/`.
- **Relaxing `tests/unit/test_architecture.py` to let `analysis/` import `evaluation/`:** Rejected in favor of shared private primitives in `pynumbra.core._metrics`.
