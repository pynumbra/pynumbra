# Scientific Method Card: Multi-Omic Contracts, Classification, Survival & Modality Ablation

## 1. Purpose & Scope

Provide leakage-free multi-omic/tabular data contracts (`FeatureTable`, `MultimodalCase`), analytical binary classification discrimination, threshold metrics, tie-aware ROC/PR curves, and stratified bootstrap CIs (`evaluate_classification`, `compute_classification_curves`, `bootstrap_classification_ci`), right-censored survival discrimination, calibration, Kaplan–Meier step curves with Greenwood pointwise CIs (`evaluate_survival`, `compute_kaplan_meier`), leak-free external survival recalibration and horizon calibration (`fit_survival_recalibrator`, `apply_survival_recalibrator`, `evaluate_horizon_survival_calibration`), multi-site survival evaluation with patient-clustered bootstrap CIs (`evaluate_site_survival`), Vickers survival Decision Curve Analysis (`survival_decision_curve_analysis`), and controlled leave-one-modality-out ablations (`run_modality_ablation`) in pure NumPy.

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

- **Tie-aware ROC & Precision–Recall Curves (`compute_classification_curves`):** Aggregates counts across unique descending score thresholds $t_k$ (`np.argsort(-scores, kind="mergesort")`), returning immutable `ClassificationCurves` with `(fpr, tpr, roc_thresholds)` (starting at `(0, 0)` with `roc_thresholds[0] = np.inf`, serialized as `None` in `to_dict()` for strict RFC 8259 JSON), `(precision, recall, pr_thresholds)` anchored at `(recall=0.0, precision=1.0)` matching step-function AUPRC ($\sum_k (r_k - r_{k-1}) p_k$), positive class `prevalence`, and operating-point coordinates (`operating_fpr`, `operating_tpr`, `operating_precision`, `operating_recall`) at `threshold`. Single-class cohorts return empty curve arrays and `Finding(code="single_class_cohort")` rather than fabricated curves.
- **Stratified Bootstrap CIs (`bootstrap_classification_ci`):** Optional deterministic pure-NumPy stratified resampling (preserving exact `n_positive` and `n_negative` per replicate under explicit `n_bootstrap >= 10`, `ci_level in (0, 1)`, and integer `seed`) returning percentile CIs for both AUROC and AUPRC (`ClassificationCI`). Never computed or fabricated implicitly when omitted.

### Right-Censored Survival (`evaluate_survival`, `compute_kaplan_meier`)

- **Kaplan–Meier Step Curve & Greenwood CIs (`compute_kaplan_meier`):** Uses standard **events-before-censoring** tie handling: subjects censored at time $t$ stay in the risk set $n_k$ for events at $t$, and censoring ticks (`censored_times`, `censored_survival`) are placed at the post-event survival level $\hat{S}(t)$. Returns frozen `KaplanMeierResult` with explicit `time_unit`, step arrays `(times, survival, ci_low, ci_high)` extended flatly to maximum follow-up time, `at_risk_table` (`time`, `n_at_risk`, `n_events`, `n_censored`), `median_survival` (`None` when $\hat{S}(t)$ never reaches $\le 0.5$), and Greenwood pointwise Wald bounds using stdlib `statistics.NormalDist().inv_cdf`:
  $$\mathrm{Var}(\hat{S}(t)) = \hat{S}(t)^2 \sum_{t_k \le t} \frac{d_k}{n_k (n_k - d_k)}$$
  clamped to $[0, 1]$. When $d_k = n_k$ ($\hat{S}(t_k) = 0$), the zero-denominator term is skipped and bounds collapse cleanly to $[0, 0]$ without `NaN`/`Inf`. All-censored cohorts emit `Finding(code="km_all_censored")`.
- **Harrell's C-index:** Evaluates comparable pairs $(i, j)$ where $(T_i < T_j \land E_i = 1)$ or $(T_i = T_j \land E_i = 1 \land E_j = 0)$, awarding $1.0$ if $r_i > r_j$ and $0.5$ on tied risks $r_i = r_j$.
- **Graf IPCW Brier Score at horizon $\tau > 0$:** Uses Kaplan–Meier censoring survival $\hat{G}(t) = \hat{P}(C > t)$:
  $$\widehat{\text{BS}}_{\text{IPCW}}(\tau) = \frac{1}{N} \sum_{i=1}^N \left[ \frac{\mathbb{I}(T_i \le \tau \land E_i = 1)}{\hat{G}(T_i^-)} (0 - \hat{S}_i(\tau))^2 + \frac{\mathbb{I}(T_i > \tau)}{\hat{G}(\tau)} (1 - \hat{S}_i(\tau))^2 \right]$$

### External Survival Recalibration & Horizon Calibration

- **Complementary log-log proportional-hazards recalibration (`fit_survival_recalibrator`, `apply_survival_recalibrator`):** Uses $S(t \mid x) = \exp(-\exp(\alpha + \beta \eta(x)))$ at a positive horizon $\tau$, where $\eta(x)$ is the supplied risk score (higher means higher hazard) or $\eta = \log(-\log(S_{\text{raw}}(\tau \mid x)))$ when `predicted_survival` is supplied. `method="intercept"` fixes $\beta = 1$ and solves $\alpha$ by damped Newton/bisection so mean predicted event risk equals Kaplan–Meier observed event risk at $\tau$; `method="slope_intercept"` fits $(\alpha, \beta)$ by damped Newton–Raphson on the IPCW-weighted Bernoulli cloglog likelihood at $\tau$ with L2-penalty fallback $(10^{-8}, 10^{-4}, 10^{-2})$, requiring nonconstant $\eta$ and a finite positive fitted slope. IPCW weights follow the Graf convention: events with $T_i \le \tau$ receive weight $1/\hat{G}(T_i^-)$ and subjects with $T_i > \tau$ receive weight $1/\hat{G}(\tau)$. Fitting strictly on a calibration split and applying to held-out scores or survival probabilities uses no target labels or events in `apply_survival_recalibrator` and returns clipped survival probabilities strictly in $(0, 1)$. The fitted `input_source` records whether `risk_scores` or `predicted_survival` defined $\eta$, and `apply_survival_recalibrator` raises `ContractViolationError` on a mismatched input mode.
- **Horizon calibration assessment (`evaluate_horizon_survival_calibration`):** Reports Kaplan–Meier observed event probability at $\tau$, mean predicted event probability, observed/expected event-risk ratio $\text{O/E} = \hat{p}_{\text{KM}} / \bar{p}_{\text{pred}}$, calibration-in-the-large difference $\hat{p}_{\text{KM}} - \bar{p}_{\text{pred}}$ plus cloglog intercept solving for equal mean event risk, IPCW-weighted cloglog calibration slope, Graf IPCW Brier score at $\tau$, and quantile risk bins comparing mean predicted event risk with within-bin Kaplan–Meier observed event risk. Findings warn on O/E outside $[0.80, 1.25]$ (`survival_miscalibration_oe`), calibration slope outside $[0.70, 1.30]$ (`survival_calibration_slope_extreme`), and censoring-before-horizon fraction $> 0.25$ (`high_censoring_before_horizon`). Undefined ratios/slopes/intercepts return `None` and serialize as JSON `null`; when no horizon outcome is observable (zero events at or before $\tau$ and zero survivors beyond it), O/E and IPCW Brier return `None` instead of `0.0`.

### Multi-Site Survival Evaluation (`evaluate_site_survival`)

Mirrors site-stratified classification evaluation with pooled and per-site sample counts, observed events, crude event rates, and Harrell C-index plus deterministic patient-clustered percentile bootstrap confidence intervals (`patient_ids` clusters resample all rows from the same patient together; when omitted, each row is its own cluster). When `horizon_time` is supplied, reports pooled and per-site IPCW time-dependent cumulative/dynamic AUROC at $\tau$:

$$\widehat{\text{AUC}}_{\text{IPCW}}(\tau) = \frac{\sum_{i: T_i \le \tau, E_i=1} \sum_{j: T_j > \tau} \frac{1}{\hat{G}(T_i^-)} \frac{1}{\hat{G}(\tau)} \left[\mathbb{I}(r_i > r_j) + \frac{1}{2}\mathbb{I}(r_i = r_j)\right]}{\left(\sum_{i: T_i \le \tau, E_i=1} \frac{1}{\hat{G}(T_i^-)}\right)\left(\sum_{j: T_j > \tau} \frac{1}{\hat{G}(\tau)}\right)}$$

alongside Graf IPCW Brier score and O/E ratio when `predicted_survival` is provided. Cross-site summaries include the sample-weighted within-site C-index, pooled-versus-within-site gap (`simpson_gap`), worst finite site C-index, and event-rate spread, with findings `sparse_event_site` (per-site events below `min_site_events`, default `5`), `site_event_rate_heterogeneity` (spread $\ge$ threshold, default `0.15`), `pooled_site_simpson_shift` (weighted-within minus pooled C-index gap $\ge$ threshold, default `0.05`), and `site_insufficient_horizon_followup` (a site whose maximum follow-up is below $\tau$). Sites with zero known horizon outcomes report `None` for horizon AUROC, Brier, and O/E.

### Survival Decision Curve Analysis (`survival_decision_curve_analysis`)

Implements Vickers survival net benefit at $\tau$ for probability thresholds $p_t \in (0, 1)$ (default 19 evenly spaced thresholds `0.05` through `0.95`) using Kaplan–Meier event probability among screen-positive rows $\hat{p}_+ = 1 - \hat{S}_{\text{KM}}(\tau \mid \hat{p} \ge p_t)$ and overall $\hat{p} = 1 - \hat{S}_{\text{KM}}(\tau)$:

$$\text{NB}(p_t) = P(\hat{p} \ge p_t)\left[(1 - \hat{S}_{\text{KM}}(\tau \mid \hat{p} \ge p_t)) - \hat{S}_{\text{KM}}(\tau \mid \hat{p} \ge p_t)\frac{p_t}{1-p_t}\right]$$

compared with treat-all net benefit $(1 - \hat{S}_{\text{KM}}(\tau)) - \hat{S}_{\text{KM}}(\tau)\frac{p_t}{1-p_t}$ and treat-none $0$. Returns frozen arrays for model/treat-all/treat-none net benefit and net interventions avoided per 100 rows, the positive-net-benefit threshold range, and findings `high_censoring_before_horizon`, `model_fails_to_beat_treat_none`, `model_fails_to_beat_treat_all`, and `subgroup_insufficient_horizon_followup` when a non-empty screen-positive subgroup has maximum follow-up below $\tau$.

### Controlled Modality Ablation (`run_modality_ablation`)

Drops one present modality at a time via `MultimodalCase.with_ablated_modalities` and reports $\Delta = f(x \setminus \{m\}) - f(x)$, while marking initially absent modalities as `"already_missing"` with `None` delta.

### Pseudonymized Tabular & cBioPortal Cohort Loading (`TabularCohort`, `load_cohort_csv`, Studio)

- `pynumbra.imaging.datasets.load_cohort_csv` parses CSV cohorts using only stdlib `csv` into an immutable `TabularCohort` backed by `FeatureTable` with `ProcessingStep` lineage.
- Explicit NA tokens (`""`, `"NA"`, `"N/A"`, `"NaN"`, `"null"`, `"none"`, `"[Not Available]"`, `"[Discrepancy]"`, `"unknown"`, `"."`) remain `np.nan` and are never silently coerced to `0.0`.
- All sample and patient identifiers are sequentially pseudonymized (`CASE_0000`, `PAT_0000`); raw source IDs, names, MRNs, and host paths are never stored in contracts, lineage, manifests, or exceptions.
- Optional `time_col`/`event_col` (paired, finite non-negative times and binary `{0, 1}` events), `label_col` (binary `{0, 1}`), `score_col` (finite numeric), and `subgroup_col` (missing entries preserved as `None` / `"MISSING"` bucket) are validated explicitly.
- When loaded into PyNumbra Studio (`pynumbra studio --cbioportal` / `--cohort-csv` or `POST /api/workspace/load-tabular`), `StudioSession` runs with `cases={}` and zero fabricated 3D images or risk scores: `compute_kaplan_meier` runs whenever time/event columns exist, while `evaluate_survival` (Harrell C-index), `evaluate_classification`, `compute_classification_curves`, and `decision_curve_analysis` (skipped with `dca_skipped_scores_out_of_unit_interval` if scores lie outside `[0, 1]`) run **only** when explicit `label_col`/`score_col` columns are supplied. Per-modality missingness reuses `FeatureTable.missing_fraction_by_feature()` with non-NaN numeric statistics (`None` in strict JSON for all-NaN columns).
- `load_cohort_csv(..., site_col=...)` stores optional `site_ids` on `TabularCohort` without conflating site identity with `subgroup_col`; a requested column missing from the CSV header raises `InputError`. Studio full-row assembly (never the 200-row preview) adds `tabular_cohort["cohort_audit"]` with pseudonymized identifiers and at most 25 deterministic sorted metadata columns (`cohort_audit_meta.metadata_columns_truncated` plus a `cohort_audit_metadata_truncated` finding when capped), and nullable `site_survival`, `survival_dca`, and `survival_recalibration` fields in `analytics_payload()`. Horizon selection is explicit (`horizon_source="explicit"`) or the median observed follow-up (`"median_followup_default"`). `evaluate_site_survival` requires at least two complete sites and finite scores (`n_bootstrap=100`, `seed=0`); `fit_survival_recalibrator(method="slope_intercept")` runs strictly out of sample via `leave_site_out_splits` with `evaluation_mode="leave_site_out_oof"` and fold provenance; survival DCA uses in-unit scores or held-out recalibrated event risk (`risk_source`). Missing prerequisites or failed fold fits set the affected payload to `None` and append an explicit skip `Finding`. Legacy v2.0 sessions without the new keys load cleanly with `None`.

## 3. Known Limitations

- IPCW Brier, IPCW cloglog recalibration, IPCW AUROC, and Kaplan–Meier survival decision curves rely on non-informative (independent) censoring given the marginal cohort; covariate-dependent censoring is not yet adjusted.
- Survival recalibration is horizon-specific and models the complementary log-log proportional-hazards link at the stated horizon; it does not replace a full time-varying or parametric baseline-hazard model across all follow-up times.
- Multi-site bootstrap confidence intervals use patient-cluster resampling and remain sensitive to very small numbers of clusters or sparse events; sparse sites are retained and flagged rather than silently dropped.
- Single-modality removal evaluates predictive sensitivity under explicit missingness rather than biological causality or conditional expectation over omitted modalities.

## 4. Validation Evidence & References

- `tests/unit/test_tabular_and_multimodal.py`: leakage isolation, NaN preservation, zero-variance features, and first-class missing modalities.
- `tests/scientific/test_classification_survival_ablation.py`: closed-form hand-derived AUROC ties, AUPRC, ROC/PR curve integrals, deterministic stratified bootstrap CIs, Kaplan–Meier events-before-censoring ties, Greenwood pointwise CIs (including zero-survival and all-censored edge cases), Harrell C, Graf IPCW Brier (including identity with ordinary Brier when uncensored), and additive multi-omic oracle ablation.
- `tests/unit/test_survival_external_and_dca.py`: synthetic exponential proportional-hazards external shift (baseline hazard plus calibration slope) improving out-of-sample O/E and IPCW Brier with C-index invariance under monotonic recalibration; horizon calibration known-answer metrics, quantile bins, findings, degenerate targets, strict RFC-8259 JSON; multi-site survival Simpson-shift/sparse-site fixture with repeated patient IDs and deterministic patient-clustered bootstrap CIs; zero-censoring parity between survival DCA and binary DCA within `1e-12`; censored Kaplan–Meier DCA known-answer net benefit and failure warnings; and validation-edge coverage.
- `tests/reference/test_survival_reference_parity.py`: independent parity against `lifelines` (`concordance_index`, `KaplanMeierFitter`) and a textbook Graf–KM IPCW reference across tie-heavy and right-censored synthetic cohorts for Harrell C, horizon Kaplan–Meier, IPCW Brier, and IPCW AUROC.
- `tests/scientific/test_multimodality_dicom_seg_and_datasets.py`: `load_cohort_csv` NaN preservation, sequential pseudonymization, `ProcessingStep` lineage, and strict rejection of malformed CSV headers/rows, non-numeric features, all-NaN tables, and invalid binary/survival/score columns.
- `tests/integration/test_studio_server.py`: tabular-only `StudioSession` zero-`.npz` round-trip, real `hnsc_tcga_sample.json` CLI/HTTP loading with zero TCGA/path leakage assertions, and CSV curve/missingness/subgroup verification.
- References:
  - Harrell, F. E., Califf, R. M., Pryor, D. B., Lee, K. L., & Rosati, R. A. (1982). *Evaluating the yield of medical tests.* JAMA.
  - Graf, E., Schmoor, C., Sauerbrei, W., & Schumacher, M. (1999). *Assessment and comparison of prognostic classification schemes for survival data.* Statistics in Medicine.
  - Vickers, A. J., & Elkin, E. B. (2006). *Decision curve analysis: a novel method for evaluating prediction models.* Medical Decision Making.
  - Vickers, A. J., Cronin, A. M., Elkin, E. B., & Gonen, M. (2008). *Extensions to decision curve analysis, a novel method for evaluating diagnostic tests, prediction models and molecular markers.* BMC Medical Informatics and Decision Making.
  - Zwanenburg, A., et al. (2020). *The Image Biomarker Standardization Initiative: Standardized Quantitative Radiomics for High-Throughput Image-based Phenotyping.* Radiology.
