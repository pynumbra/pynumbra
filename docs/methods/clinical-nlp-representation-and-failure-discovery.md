# Scientific Method Card: Clinical NLP Provenance Auditing, Representation Geometry & Failure Discovery

## 1. Purpose & Scope

Implements `v0.5` core contracts and statistical auditing tools in pure stdlib + NumPy:

- **Evidence-grounded clinical NLP auditing** (`ClinicalDocument`, `EvidenceSpan`, `ExtractedClaim`, `ExtractionRecord`, `evaluate_structured_extraction`, privacy-safe `ClaimProvenanceRow` per-claim audits and KPI denominators)
- **Representation geometry & shift scoring** (`fit_reference_pca`, `ReferencePCA`, `linear_cka`, `rbf_cka`)
- **Stability-checked failure discovery** (`adjusted_rand_index`, `discover_failure_modes`)
- **Cross-site external validation** (`evaluate_external_validation`, `evaluate_site_classification`)

## 2. Algorithms & Equations

### Evidence-Span Provenance (`evaluate_structured_extraction`)

- Every cited `EvidenceSpan(doc_id, start, end, quoted_text)` is checked against `documents[doc_id].text[start:end]` (exact or whitespace-normalized). Missing `doc_id`s or mismatched quotes increment `hallucinated_citation_rate`.
- Overall `exact_accuracy` and `severity_weighted_accuracy` include abstentions cleanly, while `selective_accuracy` evaluates correctness over non-abstained claims alongside `evidence_grounding_rate` and `unsupported_claim_rate`.
- `ExtractionAuditResult.claim_audits` records a `ClaimProvenanceRow` per claim (`case_id`, `doc_id`, `field_name`, `exact_match`, `abstained`, `span_status`, `start`, `end`, `doc_sha256`) without raw document text or quotes; `to_dict()` also reports KPI denominators (`n_answered`, `n_abstained`, `n_verified_grounded`, `n_spans_total`, `n_spans_hallucinated`).

### Reference PCA & Debiased CKA (`fit_reference_pca`, `linear_cka`, `rbf_cka`)

- **Reference PCA shift:** Given reference mean $\mu_{\text{ref}}$ and top-$K$ orthonormal SVD axes $V_K$ fitted strictly on the reference matrix, out-of-subspace drift for query $x$ is $\| (x - \mu_{\text{ref}}) - V_K^\top V_K (x - \mu_{\text{ref}}) \|_2$.
- **Debiased HSIC CKA (`debiased=True`):** Uses zero-diagonal Gram matrices $\tilde{K}, \tilde{L}$ (`Song et al., 2012`; `Nguyen et al., 2021`):
  $$\text{HSIC}_1(\tilde{K}, \tilde{L}) = \frac{1}{n(n-3)}\left[\text{tr}(\tilde{K}\tilde{L}) + \frac{(\mathbf{1}^\top \tilde{K}\mathbf{1})(\mathbf{1}^\top \tilde{L}\mathbf{1})}{(n-1)(n-2)} - \frac{2}{n-2}\mathbf{1}^\top \tilde{K}\tilde{L}\mathbf{1}\right]$$

### Bootstrap ARI Failure Discovery & External Validation

- `discover_failure_modes` clusters high-error embeddings (`error_scores >= threshold`) via deterministic k-means++ and measures cluster reproducibility across `n_resamples` patient-clustered bootstrap samples using the exact combinatorial Adjusted Rand Index (`adjusted_rand_index`). Factor enrichments compute two-sided patient-level permutation p-values.
- `evaluate_external_validation` runs `aggregate_cohort_metrics` on reference vs. external cohorts and computes two-sample patient-clustered bootstrap confidence intervals for $\Delta = \mu_{\text{ext}} - \mu_{\text{ref}}$. By default (`allow_patient_overlap=False`), cross-site `patient_id` overlap raises `ContractViolationError`; passing `allow_patient_overlap=True` emits `Finding(code="cross_site_patient_overlap", severity="error")` with aggregate overlap counts only.
- `evaluate_site_classification` compares pooled vs. per-site AUROC and (when `probabilities_calibrated=True`) pooled/per-site Brier score, ECE, O/E ratio, calibration-in-the-large intercept, and logistic calibration slope over at least two sites (`min_site_samples=10` by default). When `patient_ids` is supplied, it enforces the same cross-site overlap guard (`allow_patient_overlap=False` default) and computes patient-clustered bootstrap AUROC confidence intervals (`pooled_auroc_ci_low`/`pooled_auroc_ci_high` and per-site `auroc_ci_low`/`auroc_ci_high`), defaulting `n_bootstrap` to `200` when `patient_ids` is provided and `n_bootstrap is None` (or skipping bootstrap when both `patient_ids` and `n_bootstrap` are `None`). It reports the sample-weighted within-site minus pooled AUROC gap and emits `site_calibration_drift` and `pooled_site_simpson_shift` (gap `>= simpson_gap_threshold=0.05`) findings, mirroring `evaluate_site_survival` for survival endpoints.

## 3. Known Limitations

- Verified `EvidenceSpan` offsets prove textual provenance only; they do **not** validate clinical reasoning or chain-of-thought faithfulness (`Finding(code="reasoning_not_verified")`).
- Failure clusters and factor enrichments are strictly hypothesis-generating until confirmed on a locked independent held-out cohort (`Finding(code="hypothesis_generating_only")`).
- Per-site calibration summaries require enough events per site (`min_site_samples`); sparse sites are flagged rather than silently dropped, and Simpson-shift warnings describe aggregation effects rather than causation.

## 4. Validation Evidence & References

- `tests/unit/test_text_contracts_and_extraction.py`, `tests/unit/test_site_classification_and_serialization.py`, and `tests/scientific/test_representation_discovery_and_external.py`.
- References:
  - Kornblith, S., et al. (2019). *Similarity of Neural Network Representations Revisited.* ICML.
  - Nguyen, T., et al. (2021). *Do Wide and Deep Networks Learn the Same Things?* ICLR (`debiased CKA`).
  - Hubert, L., & Arabie, P. (1985). *Comparing partitions.* Journal of Classification (`ARI`).
