# ADR-0019: Clinical NLP Provenance Auditing, Representation Geometry, and Stability-Checked Failure Discovery

- **Status:** Accepted
- **Date:** 2026-12-12
- **Related:** ADR-0001, ADR-0004, ADR-0006, ADR-0009, ADR-0015, ADR-0016

## Context

`v0.5` expands PyNumbra across clinical text / LLM extraction auditing, internal representation geometry, hypothesis-driven failure discovery, and multi-site external validation. Each area poses distinct scientific integrity risks:

1. **Clinical text & unverified LLM rationales:** Exporting raw notes, quoted spans, or chain-of-thought explanations risks leaking sensitive text into audit logs and falsely equating plausible rationales with verified reasoning.
2. **Representation leakage & high-dimensional CKA bias:** Fitting PCA on combined train+test representations leaks test variance structure, and biased HSIC estimators inflate Linear CKA toward `1.0` when dimensionality exceeds sample size ($D \gg N$).
3. **Exploratory clustering & cross-site cherry-picking:** Unchecked k-means clustering always finds subgroups even in isotropic noise, and comparing external cohorts without patient-clustered CIs exaggerates random fluctuation.

## Decision

1. **Privacy-preserving clinical text & citation verification (`pynumbra.core.text`, `pynumbra.evaluation.extraction`):**
   - `ClinicalDocument`, `EvidenceSpan`, `ExtractedClaim`, and `ExtractionRecord` store raw clinical text, quotes, and optional unverified rationales strictly in memory (`to_summary_dict()` emits SHA-256 digests, character lengths, and span indices only).
   - `evaluate_structured_extraction` checks severity-weighted accuracy, explicit abstention rates (`selective_accuracy`), span offset/quote provenance, and hallucinated citations, while unconditionally emitting `Finding(code="reasoning_not_verified")`.
2. **Frozen reference PCA & debiased CKA (`pynumbra.analysis.representation`):**
   - `fit_reference_pca` computes deterministic SVD strictly on `reference_features`, exposing zero-leakage `.transform()` and `.reconstruction_error()` shift scores.
   - `linear_cka` and `rbf_cka` default to the unbiased U-statistic HSIC estimator (`debiased=True`, Song et al. 2012 / Nguyen et al. 2021).
3. **Stability-checked failure discovery & external validation (`pynumbra.analysis.discovery`, `pynumbra.evaluation.external`):**
   - `discover_failure_modes` pairs pure-NumPy k-means++ with patient-clustered bootstrap Adjusted Rand Index (`adjusted_rand_index`, `unstable_failure_clusters` warning when below threshold), patient-clustered permutation factor enrichments, and an unconditional `Finding(code="hypothesis_generating_only")` caveat.
   - `evaluate_external_validation` computes two-sample patient-clustered bootstrap CIs for external vs. reference deltas (`external_performance_degradation`).

## Consequences

- Downstream clinical NLP, foundation-model representation, and multi-site benchmarking workflows reuse lightweight, deterministic NumPy/stdlib contracts without heavyweight embedding/LLM dependencies in `core/`.
