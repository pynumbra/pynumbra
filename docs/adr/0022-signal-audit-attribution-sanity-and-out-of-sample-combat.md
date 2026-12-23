# ADR-0022: Label-Conditioned Signal Audit, Attribution Sanity Gates, and Out-of-Sample ComBat

- **Status:** Accepted
- **Date:** 2026-12-22

## Context

Multi-site biomedical AI studies routinely suffer from three silent methodological failure modes that escape standard pooled metrics:

1. **Prevalence-confounded shortcut diagnostics and redundant features:** Raw site separability AUROC flags clean biological features whenever outcome prevalence differs across sites, while exact duplicate columns (e.g., identical shape features exported under multiple modality prefixes) distort ranking summaries and multi-feature linear models. Pooled leave-site-out (LSO) metrics can also mask or invert within-site discrimination via Simpson's paradox.
2. **Unsigned attribution magnitude artifacts:** Under parameter-randomization sanity checks (Adebayo-style controls), signed attribution maps can appropriately decorrelate while unsigned `|attribution|` maps remain strongly correlated with `|input - baseline|` (especially with a zero baseline). Relying on signed or unsigned correlation alone without matched random-control deletion faithfulness can overstate interpretability evidence.
3. **Global ComBat cross-validation leakage:** Fitting Empirical Bayes ComBat parameters globally across combined training and held-out cohorts leaks held-out grand mean, pooled variance, and shrinkage priors into training folds.

## Decision

1. **Share pure-NumPy statistical primitives in `pynumbra.core._metrics`:** Move the canonical tie-aware Mann-Whitney U AUROC implementation out of `pynumbra.evaluation.classification` and pair it with exact duplicate-column detection (`NaN`-aligned equality with `rtol=0.0`) inside `src/pynumbra/core/_metrics.py`. Both `evaluation.classification` and `analysis.signal_audit` consume this single source of truth without relaxing `tests/unit/test_architecture.py` (which continues to forbid `analysis/` from importing `evaluation/`).
2. **Add `pynumbra.analysis.signal_audit`:** Provide frozen, `slots=True`, JSON-safe dataclasses (`FeatureSignalRecord`, `GroupSignalRecord`, `SignalAuditResult`), `find_exact_duplicate_features`, `default_balanced_ridge_scorer` (pure-NumPy leak-free median-imputed, standardized, class-balanced L2 linear scorer with intercept), and `audit_feature_signals`. Evaluate site separability conditioned separately within `y == 0` and `y == 1` (`conditional_site_separability_auroc`) alongside unconditioned `raw_site_separability_auroc`, classify `shortcut_tier`, run strict leave-site-out CV per feature group with optional duplicate collapse, and emit structured `Finding` diagnostics (`duplicate_features_detected`, `scanner_shortcut_risk`, `site_direction_flip`, `pooled_lso_simpson_shift`). All invalid inputs fail loudly with `InputError`.
3. **Extend `pynumbra.analysis.attribution` with framework-agnostic sanity checks:** Add `AttributionSanityResult`, `DeletionFaithfulnessPoint`, `DeletionFaithfulnessResult`, `compare_attribution_randomization` (auditing both signed and unsigned `|attr|` Spearman rank correlation plus optional `|attr|` vs. `|input - baseline|`), and `evaluate_deletion_faithfulness` (deterministic top-`k` masking to `baseline` versus matched random controls without mutating caller arrays).
4. **Enforce strict out-of-sample ComBat separation and feature deduplication on `FeatureTable`:** Harden `CombatParameters` validation (`feature_names`, shapes, finiteness, strict positivity, and matching batch keys), add `CombatParameters.transform(table, batches)` and `FeatureTable.apply_combat(parameters, batches)` that reject unseen batch labels with `ContractViolationError` without refitting, document global train+test ComBat leakage explicitly, and add `FeatureTable.deduplicate_features(atol=...)` preserving units and appending a `tabular.deduplicate_features` `ProcessingStep` lineage entry.
5. **Keep all implementations and tests strictly domain-agnostic:** Zero new runtime dependencies, zero optional ML/imaging imports in `core/` or `analysis/`, and unit/contract tests built exclusively on synthetic known-answer fixtures.

## Consequences

- `analysis/` remains strictly independent of `evaluation/`, `imaging/`, `pydicom`, and optional ML extras (`torch`, `monai`, `scikit-learn`, `nibabel`).
- Researchers can verify multi-site signal transportability, shortcut risk, duplicate columns, signed-vs-unsigned attribution randomization behavior, deletion faithfulness, and leak-free ComBat harmonization using pure NumPy + stdlib.
- Existing `evaluate_classification`, `combat_harmonize`, and `integrated_gradients` signatures remain backward compatible.

## Alternatives Considered

- **Allowing `analysis/` to import `evaluation/`:** Rejected to preserve the strict acyclic layering enforced by `tests/unit/test_architecture.py`.
- **Duplicating AUROC logic inside `analysis/signal_audit.py`:** Rejected to avoid numerical divergence between evaluation and auditing layers.
- **Imputing or refitting unseen ComBat batches automatically:** Rejected per scientific integrity rules; unseen batches must fail loudly rather than silently leaking or fabricating harmonization parameters.
