# Scientific Method Card: Multi-Omic Contracts, Classification, Survival & Modality Ablation

## 1. Purpose & Scope

Provide leakage-free multi-omic/tabular data contracts (`FeatureTable`, `MultimodalCase`), analytical binary classification discrimination and threshold metrics (`evaluate_classification`), right-censored survival discrimination and calibration (`evaluate_survival`), and controlled leave-one-modality-out ablations (`run_modality_ablation`) in pure NumPy.

## 2. Algorithms & Equations

### Leakage-Free Tabular Standardization (`FeatureTable.standardize`)

Given training row indices $\mathcal{I}_{\text{train}}$, per-feature parameters are computed strictly on observed values in $\mathcal{I}_{\text{train}}$:

$$\mu_j = \frac{1}{|\mathcal{I}_{\text{train}, j}|} \sum_{i \in \mathcal{I}_{\text{train}, j}} X_{i,j}, \qquad \sigma_j = \sqrt{\frac{1}{|\mathcal{I}_{\text{train}, j}|} \sum_{i \in \mathcal{I}_{\text{train}, j}} (X_{i,j} - \mu_j)^2}$$

Applied to all rows with missing entries kept explicitly as `np.nan` and constant columns ($\sigma_j = 0$) mapped safely to `0.0` where observed.

### Binary Classification (`evaluate_classification`)

- **Tie-aware AUROC:** Exact Mann–Whitney $U$ statistic over average ascending score ranks $R_i$:
  $$\text{AUROC} = \frac{\sum_{i: y_i=1} R_i - \frac{N_+ (N_+ + 1)}{2}}{N_+ N_-}$$
- **Step-function AUPRC:** Grouped across unique descending score thresholds $t_k$: $\sum_k (r_k - r_{k-1}) p_k$.
- Emits `Finding(code="single_class_cohort")` when $N_+ = 0$ or $N_- = 0$, and `Finding(code="uncalibrated_scores")` unless `probabilities_calibrated=True`.

### Right-Censored Survival (`evaluate_survival`)

- **Harrell's C-index:** Evaluates comparable pairs $(i, j)$ where $(T_i < T_j \land E_i = 1)$ or $(T_i = T_j \land E_i = 1 \land E_j = 0)$, awarding $1.0$ if $r_i > r_j$ and $0.5$ on tied risks $r_i = r_j$.
- **Graf IPCW Brier Score at horizon $\tau > 0$:** Uses Kaplan–Meier censoring survival $\hat{G}(t) = \hat{P}(C > t)$:
  $$\widehat{\text{BS}}_{\text{IPCW}}(\tau) = \frac{1}{N} \sum_{i=1}^N \left[ \frac{\mathbb{I}(T_i \le \tau \land E_i = 1)}{\hat{G}(T_i^-)} (0 - \hat{S}_i(\tau))^2 + \frac{\mathbb{I}(T_i > \tau)}{\hat{G}(\tau)} (1 - \hat{S}_i(\tau))^2 \right]$$

### Controlled Modality Ablation (`run_modality_ablation`)

Drops one present modality at a time via `MultimodalCase.with_ablated_modalities` and reports $\Delta = f(x \setminus \{m\}) - f(x)$, while marking initially absent modalities as `"already_missing"` with `None` delta.

## 3. Known Limitations

- IPCW Brier relies on non-informative (independent) censoring given the marginal cohort; covariate-dependent censoring is not yet adjusted.
- Single-modality removal evaluates predictive sensitivity under explicit missingness rather than biological causality or conditional expectation over omitted modalities.

## 4. Validation Evidence & References

- `tests/unit/test_tabular_and_multimodal.py`: leakage isolation, NaN preservation, zero-variance features, and first-class missing modalities.
- `tests/scientific/test_classification_survival_ablation.py`: closed-form hand-derived AUROC ties, AUPRC, Harrell C, Graf IPCW Brier (including identity with ordinary Brier when uncensored), and additive multi-omic oracle ablation.
- References:
  - Harrell, F. E., Califf, R. M., Pryor, D. B., Lee, K. L., & Rosati, R. A. (1982). *Evaluating the yield of medical tests.* JAMA.
  - Graf, E., Schmoor, C., Sauerbrei, W., & Schumacher, M. (1999). *Assessment and comparison of prognostic classification schemes for survival data.* Statistics in Medicine.
  - Zwanenburg, A., et al. (2020). *The Image Biomarker Standardization Initiative: Standardized Quantitative Radiomics for High-Throughput Image-based Phenotyping.* Radiology.
