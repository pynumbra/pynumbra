# 4. Multiaxial Omics, Radiomics, and Shortcuts

PyNumbra is **imaging-optional**: clinical covariates, genomics/mutation profiles, proteomics and assay tables, and optional 3D radiomics are treated as first-class axes under shared missingness, integrity, harmonization, and shortcut-auditing contracts. This chapter builds intuition for how multi-center oncology models silently learn site and batch shortcuts instead of biology, walks through a concrete three-site synthetic cohort, derives the exact harmonization and signal-audit math, and shows how PyNumbra enforces leakage-free validation.

---

## 1. Clinical Intuition

Multi-center biomedical AI models routinely combine—or run independently on—**clinical covariates** (performance status, comorbidities, prior treatments, staging), **genomics** (whole-exome sequencing summaries, mutation matrices, transcriptomics), **proteomics** (circulating biomarkers, panel microarrays), and optionally **3D radiomics**. Across all four axes, four silent failures regularly inflate reported performance while destroying external generalization:

1. **Site, assay, and protocol shortcuts.** Different hospitals use different assay kits, plate runs, sequencing panels, clinical coding practices, or scanner kernels. Whenever outcome prevalence differs between centers, a model can achieve high accuracy by recognizing *which site or batch* a sample came from rather than learning transferable biology (Geirhos et al., 2020).
2. **Pre-modeling cohort integrity failures.** Duplicate case rows, the same patient enrolled under two different sites, placeholder identifiers (such as `"unknown"` or `"n/a"`) collapsing unrelated patients into one cluster, site-skewed missingness, and discordant secondary labels silently invalidate train/test splits before model fitting even begins.
3. **Simpson's paradox in pooled multi-site validation.** Pooling out-of-site predictions across centers with differing baseline risks and feature offsets can fail in both directions: a pure batch artifact can look predictive when pooled, while a genuinely informative biological marker can invert and collapse in pooled leave-site-out evaluation despite ranking patients accurately inside every site.
4. **Leakage from global harmonization and duplicate features.** Fitting batch harmonization (such as ComBat) or standardization across combined train and test cohorts leaks held-out batch moments into training folds. Likewise, exact duplicate columns—such as identical mask-only radiomic shape features exported once per imaging channel—inflate feature importance summaries and distort regularized linear models.

Treating missingness explicitly, auditing cohort integrity before splitting, harmonizing strictly out of sample, and separating within-site biology from label-conditioned site separability shuts down these silent shortcuts.

---

## 2. Concrete Synthetic Example

Consider a deterministic **imaging-optional** three-site synthetic oncology cohort (`seed = 42`, `n = 100` samples per site, `300` rows total) with shifted outcome prevalence across centers:

- **`SITE_A`:** `20%` positive outcome prevalence
- **`SITE_B`:** `50%` positive outcome prevalence
- **`SITE_C`:** `80%` positive outcome prevalence

Each sample carries four synthetic features representing common multiaxial failure patterns:

- **`proteomic_bio`:** a clean circulating proteomic biomarker with a genuine `+1.4 SD` elevation in positive cases and **zero** site shift.
- **`assay_batch`:** a pure assay/scanner batch shortcut with large site mean/variance shifts (`SITE_A`: mean `-2.5`, SD `0.7`; `SITE_B`: mean `0.0`, SD `1.0`; `SITE_C`: mean `+2.5`, SD `1.6`) and **zero** true biological signal.
- **`assay_batch_dup`:** an exact duplicate copy of `assay_batch` (mimicking a redundantly exported feature).
- **`shifted_bio`:** a true biological marker (`+1.2 SD` in positive cases) paired with an opposing site offset (`SITE_A`: `+2.0`, `SITE_B`: `0.0`, `SITE_C`: `-2.0`).

### 2.1 Feature Signal vs. Label-Conditioned Site Separability

Running `audit_feature_signals` on this cohort separates genuine biology from prevalence-confounded and batch-driven shortcuts:

| Feature | Within-Site AUROC | All Sites Agree? | Raw Site Sep. AUROC | Label-Conditioned Site Sep. AUROC | Shortcut Tier | Duplicate Of |
| --- | --- | --- | --- | --- | --- | --- |
| **`proteomic_bio`** | **`0.842`** | Yes | `0.675` *(false alarm if unconditioned)* | **`0.576`** | `clean_biological` | — |
| **`shifted_bio`** | `0.752` | Yes | `0.933` | `0.959` | `scanner_shortcut_risk` | — |
| **`assay_batch`** | `0.542` | **No** (`site_direction_flip`) | `0.982` | `0.986` | `scanner_shortcut_risk` | — |
| **`assay_batch_dup`** | `0.542` | **No** (`site_direction_flip`) | `0.982` | `0.986` | `scanner_shortcut_risk` | `assay_batch` |

Notice why **label-conditioning** matters: because positive prevalence rises from `20%` (`SITE_A`) to `80%` (`SITE_C`), even the completely clean `proteomic_bio` biomarker exhibits an unconditioned `raw_site_separability_auroc` of `0.675`—high enough to cross the `0.65` moderate-shift warning threshold. Evaluating site separability *within each label class* drops it to `0.576`, correctly classifying it as `clean_biological`.

### 2.2 Pooled vs. Within-Site Leave-Site-Out (LSO) Simpson's Paradox

| Feature Group | Features (Raw → Unique) | Pooled LSO AUROC | Weighted Within-Site AUROC | Simpson Gap (`within − pooled`) | Interpretation |
| --- | --- | --- | --- | --- | --- |
| **`clean_proteomic`** | `1 → 1` | `0.842` | `0.842` | `-0.001` | Clean transport across centers |
| **`batch_shortcut`** | `2 → 1` *(duplicate collapsed)* | **`0.774`** | **`0.542`** | `-0.232` | False optimism: pooled LSO rides batch-prevalence alignment |
| **`simpson_shifted`** | `1 → 1` | **`0.234`** | **`0.558`** | **`+0.324`** | Triggers `pooled_lso_simpson_shift`: opposing offsets invert pooled ranking |

### 2.3 Global vs. Leak-Free Out-of-Sample ComBat Harmonization

Take the `SITE_A` and `SITE_B` subset (`200` samples) split `70 / 30` per site into `140` training rows and `60` held-out test rows:

| Harmonization Strategy | Held-Out Test Mean Gap (`SITE_A` vs. `SITE_B`) on `assay_batch` | Train-Only vs. Global `grand_mean` | Max Abs. Held-Out Shift from Global Fit Leakage |
| --- | --- | --- | --- |
| **Unharmonized raw features** | `2.450` | — | — |
| **Leak-free out-of-sample ComBat** (`fit_indices=train_idx` + `apply_combat`) | **`0.215`** (`91%` reduction) | `-1.3262` *(train-only)* | `0.0000` (test unseen during fit) |
| **Global train+test ComBat** *(leaked)* | — | `-1.3251` *(contaminated)* | **`0.1527`** (held-out moments leaked into training parameters) |

Applying the `SITE_A`/`SITE_B`-fitted `CombatParameters` to an unseen batch (`SITE_C`) fails loudly with `ContractViolationError` rather than silently fabricating parameters.

---

## 3. Mathematical & Physical Formulation

### 3.1 Multiaxial Contracts, Explicit Missingness, Cohort Integrity, and Splits

- **Typed feature tables and missing modalities:** `FeatureTable` enforces immutable `float64` arrays of shape `(n_samples, n_features)`, rejects `±inf`, and preserves missing measurements strictly as `np.nan` (never coerced to `0.0`). `MultimodalCase` tracks `expected_modalities`, `present_modalities`, and `missing_modalities` without zero-filling absent modalities so imaging-optional cohorts and ablation studies operate on true availability.
- **Pre-modeling cohort integrity (`audit_cohort_integrity`):**
  - **Cross-site covariate shift (SMD):** For each numeric metadata field (excluding booleans), using per-site mean $\bar{x}_s$ and population standard deviation $s_s$ (`ddof=0`), pairwise standardized mean difference across sorted site pair $(a, b)$ is:
    $$\text{SMD}_{a,b} = \frac{\bar{x}_a - \bar{x}_b}{\sqrt{(s_a^2 + s_b^2) / 2}}$$
    Flags `site_covariate_shift` when $\max |\text{SMD}| \ge 0.2$ (default).
  - **Primary-vs-secondary label discordance:** Pure-NumPy Cohen's $\kappa$ (Cohen, 1960) compares typed, precision-preserving label identities:
    $$\kappa = \frac{p_o - p_e}{1 - p_e}$$
    Flags `label_discordance` when discordance rate exceeds `0.10` (default).
  - **Multiplicity, missingness, and prevalence:** Detects duplicate `case_id` values (`duplicate_case_ids`, `error`), cross-site patient collisions (`cross_site_patient_collision`, `error`), placeholder IDs (`placeholder_patient_ids`), patient ID collapse (`patient_id_collapse`), cross-site missingness range (`> 0.15` → `site_missingness_disparity`), and class prevalence spread (`> 0.15` → `site_prevalence_shift`).
- **Zero-leakage patient-grouped splits:** `group_split_cases`, `group_kfold_cases`, and `leave_site_out_splits` group all rows by `patient_id` so repeated longitudinal samples never cross fold boundaries. `leave_site_out_splits` explicitly rejects any cohort where one `patient_id` appears under multiple sites (`ContractViolationError`).

### 3.2 Empirical Bayes ComBat Harmonization and Global-Fit Leakage

Following Johnson et al. (2007), Fortin et al. (2018), and multicenter guidance by Orlhac et al. (2022), PyNumbra fits Empirical Bayes location/scale ComBat strictly on the training index subset $\mathcal{I}_{\text{train}}$:

1. **Standardization on training rows only:** For feature $j$, compute $\hat{\alpha}_j$ (`nanmean`) and $\hat{\sigma}_j = \max(\text{nanstd}_{\text{ddof}=1},\, 10^{-6})$ on $\mathcal{I}_{\text{train}}$:

$$Z_{ij} = \frac{Y_{ij} - \hat{\alpha}_j}{\hat{\sigma}_j}$$

2. **Batch moment estimates and Empirical Bayes priors:** For each training batch $b$ (requiring $n_{bj} \ge 2$ finite observations per feature), compute empirical location $\hat{\gamma}_{bj} = \text{nanmean}_{i \in b}(Z_{ij})$ and variance $\hat{\delta}_{bj}^2 = \max(\text{nanvar}_{i \in b,\text{ddof}=1}(Z_{ij}),\, 10^{-4})$. Estimate Normal prior moments $(\bar{\gamma}_b, \tau_b^2)$ across features and Inverse-Gamma hyperparameters from sample variance $s_{v,b}^2$ and mean $m_{v,b}$ of $\hat{\delta}_{bj}^2$:

$$\lambda_b = \frac{m_{v,b}^2}{s_{v,b}^2} + 2, \qquad \theta_b = m_{v,b}(\lambda_b - 1)$$

3. **Iterative Empirical Bayes posterior updates (`n_iter = 15`):**

$$\gamma_{bj}^* = \frac{n_{bj}\tau_b^2\,\hat{\gamma}_{bj} + \delta_{bj}^{*2}\,\bar{\gamma}_b}{n_{bj}\tau_b^2 + \delta_{bj}^{*2}}, \qquad \delta_{bj}^{*2} = \frac{\theta_b + \tfrac{1}{2}\sum_{i \in b} (Z_{ij} - \gamma_{bj}^*)^2}{\tfrac{1}{2}n_{bj} + \lambda_b - 1}$$

4. **Leak-free out-of-sample transform (`apply_combat` / `CombatParameters.transform`):** For any known batch $b$ present in the fitted parameters, map observations back to original units while preserving `np.nan`:

$$Y_{ij}^{\text{ComBat}} = \frac{Z_{ij} - \gamma_{bj}^*}{\sqrt{\delta_{bj}^{*2}}}\,\hat{\sigma}_j + \hat{\alpha}_j$$

**Why global train+test ComBat leaks:** Fitting on pooled train and test rows contaminates $\hat{\alpha}_j$, $\hat{\sigma}_j$, $(\bar{\gamma}_b, \tau_b^2, \lambda_b, \theta_b)$, and $(\gamma_{bj}^*, \delta_{bj}^{*2})$ with held-out distribution information. Freezing `CombatParameters` strictly on training folds guarantees out-of-sample isolation, and rejecting unseen batches avoids fabricating uncalibrated shifts.

### 3.3 Exact Duplicate Collapsing

`FeatureTable.deduplicate_features(atol=1e-10)` and `find_exact_duplicate_features` identify identical feature columns using `rtol = 0.0` and absolute tolerance `atol` while treating aligned `np.nan` positions as equal. The first-seen column is kept as canonical, feature units are preserved, and a `tabular.deduplicate_features` `ProcessingStep` is appended to lineage.

### 3.4 Label-Conditioned vs. Raw Site Separability and LSO Simpson's Paradox

All rank discrimination metrics reuse PyNumbra's canonical tie-aware Mann–Whitney $U$ AUROC (`tie_aware_auroc`). For feature $j$:

- **Within-site biological signal:** Compute binary AUROC within each site meeting `min_site_samples` (`15`) with both classes present, take the sample-weighted mean $\bar{A}_j$, report symmetrized signal $\max(\bar{A}_j, 1 - \bar{A}_j) \in [0.5, 1.0]$, and track directional agreement (`all_sites_agree`).
- **Raw vs. label-conditioned site separability:** Symmetrized one-vs-rest site separability is:

$$\text{Sep}_{\text{raw}}(j) = \max_{s} \max\!\bigl(\text{AUC}(S = s;\, X_j),\; 1 - \text{AUC}(S = s;\, X_j)\bigr)$$

Label-conditioned site separability computes $\text{Sep}_{y=c}(j)$ separately inside $y = 0$ and $y = 1$ strata (meeting `min_stratum_samples = 10`) and averages weighted by stratum size:

$$\text{Sep}_{\text{cond}}(j) = \frac{\sum_{c \in \{0,1\}} n_c\,\text{Sep}_{y=c}(j)}{\sum_{c \in \{0,1\}} n_c}$$

Shortcut risk tiers classify `Sep_cond(j)`: `clean_biological` ($< 0.65$), `moderate_site_shift` ($[0.65, 0.75)$), and `scanner_shortcut_risk` ($\ge 0.75$).

- **Leave-site-out (LSO) transportability and Simpson gap:** For each feature group (optionally deduplicated), out-of-site predictions are produced fold-by-fold by `default_balanced_ridge_scorer` (training-fold median imputation, standardization with `sd > 1e-8`, class-balanced L2 ridge linear model with intercept, `alpha = 20.0`) or a custom `FitPredictFn`. Following Simpson (1951), PyNumbra reports:

$$\Delta_{\text{Simpson}} = \overline{\text{AUC}}_{\text{within-site}} - \text{AUC}_{\text{pooled-LSO}}$$

emitting `pooled_lso_simpson_shift` whenever $\Delta_{\text{Simpson}} \ge 0.05$ (default).

### 3.5 Optional Imaging Axis: IBSI Radiomics Families and Contour-Perturbation Stability

When 3D imaging *is* present, `extract_radiomics_features` computes 18 pure-NumPy IBSI-aligned features (Zwanenburg et al., 2020; Haralick et al., 1973) on aligned `SpatialImage` inputs with fixed `bin_width` (default `25.0`) and `max_glcm_levels` (default `64`):

- **First-order intensity (10 features):** `fo_mean`, `fo_std`, `fo_median`, `fo_p10`, `fo_p90`, `fo_iqr`, `fo_skewness`, `fo_kurtosis`, `fo_entropy` (Shannon entropy in bits), and `fo_energy` ($\sum x^2 V_{\text{vox}}$).
- **Voxel-mesh 3D shape (4 features):** `shape_volume_cc`, `shape_surface_area_mm2`, `shape_surface_to_volume_ratio`, and `shape_sphericity` $= \pi^{1/3}(6V)^{2/3} / A$.
- **Symmetric 3D GLCM texture (4 features, unit offsets along `(z, y, x)`):** `glcm_contrast`, `glcm_homogeneity`, `glcm_energy`, and `glcm_correlation`.

For multi-modal, multi-ROI cohorts, `extract_multimodal_radiomics(..., deduplicate_shape=True)` emits mask-only `shape_*` features **once per ROI** (`{roi}__shape_*`) instead of repeating them per modality, optionally appends pairwise mean differences (`xmod__{roi}__{m2}_minus_{m1}_mean`), and skips ROIs below `min_voxels` (`roi_below_min_voxels`). `build_radiomics_feature_table` assembles a cohort `FeatureTable` with explicit `np.nan` for skipped ROIs.

To guard against contour-sensitive radiomics, `summarize_feature_perturbation_stability` computes the worst-case minimum finite Spearman rank correlation $\rho$ across perturbed feature tables generated with `perturb_mask_mm` and plugs directly into `audit_feature_signals(..., perturbation_stability=...)`.

### 3.6 Edge Cases and Caveats

- **ComBat sample floor and linearity:** Fitting requires at least `2` finite observations per batch/feature in `fit_indices`. ComBat corrects additive location and multiplicative scale shifts only; it cannot repair nonlinear batch effects, unmeasured confounding, or mismatched feature definitions.
- **Stratum fallback in signal auditing:** If neither class stratum meets `min_stratum_samples`, `audit_feature_signals` falls back to raw site separability (or `0.5` if insufficient samples exist).
- **Genomic mutation profiling provenance:** In `load_cbioportal_study_json`, providing `sequenced_patient_ids` or a `sample_by_patient` mapping marks unprofiled patients explicitly as `np.nan` rather than wild-type `0.0` (`mutation_panel_coverage_assumed`); omitting both emits `mutation_sampling_unverified`.
- **GLCM connectivity scope:** Pure-NumPy 3D GLCM uses 6-connected orthogonal unit offsets rather than full 26-connected multi-distance IBSI wavelet or LoG filter banks.

### 3.7 Verified Primary References

1. Simpson, E. H. (1951). The Interpretation of Interaction in Contingency Tables. *Journal of the Royal Statistical Society: Series B (Methodological)*, 13(2), 238–241. <https://doi.org/10.1111/j.2517-6161.1951.tb00088.x>
2. Cohen, J. (1960). A Coefficient of Agreement for Nominal Scales. *Educational and Psychological Measurement*, 20(1), 37–46. <https://doi.org/10.1177/001316446002000104>
3. Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural Features for Image Classification. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-3(6), 610–621. <https://doi.org/10.1109/TSMC.1973.4309314>
4. Johnson, W. E., Li, C., & Rabinovic, A. (2007). Adjusting batch effects in microarray expression data using empirical Bayes methods. *Biostatistics*, 8(1), 118–127. <https://doi.org/10.1093/biostatistics/kxj037>
5. Fortin, J.-P., Cullen, N., Sheline, Y. I., Taylor, W. D., Aselcioglu, I., Cook, P. A., ... & Shinohara, R. T. (2018). Harmonization of cortical thickness measurements across scanners and sites. *NeuroImage*, 167, 104–120. <https://doi.org/10.1016/j.neuroimage.2017.11.024>
6. Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R. S., Brendel, W., Bethge, M., & Wichmann, F. A. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2, 665–673. <https://doi.org/10.1038/s42256-020-00257-z>
7. Zwanenburg, A., Vallières, M., Abdalah, M. A., Aerts, H. J. W. L., Andrearczyk, V., Apte, A., ... & Löck, S. (2020). The Image Biomarker Standardization Initiative: Standardized Quantitative Radiomics for High-Throughput Image-based Phenotyping. *Radiology*, 295(2), 328–338. <https://doi.org/10.1148/radiol.2020191145>
8. Orlhac, F., Eertink, J. J., Cottereau, A.-S., Zijlstra, J. M., Thieblemont, C., Meignan, M., Boellaard, R., & Buvat, I. (2022). A Guide to ComBat Harmonization of Imaging Biomarkers in Multicenter Studies. *Journal of Nuclear Medicine*, 63(2), 172–179. <https://doi.org/10.2967/jnumed.121.262464>

---

## 4. How PyNumbra Enforces This

### 4.1 Verified Python API Example

```python
from pynumbra.analysis import (
    audit_feature_signals,
    perturb_mask_mm,
    summarize_feature_perturbation_stability,
)
from pynumbra.core import (
    CaseRecord,
    CaseRef,
    CohortRow,
    FeatureTable,
    MultimodalCase,
    audit_cohort_integrity,
    build_radiomics_feature_table,
    extract_multimodal_radiomics,
    leave_site_out_splits,
)
from pynumbra.imaging import load_cbioportal_study_json, load_cohort_csv

# 1. Imaging-optional cohort loading (pseudonymized IDs, explicit np.nan missingness)
csv_cohort = load_cohort_csv(
    "path/to/cohort.csv",
    label_col="outcome",
    site_col="site_id",
    patient_col="subject_id",
)
omic_cohort = load_cbioportal_study_json("path/to/study_bundle.json")

# Explicit missing-modality container (imaging optional)
case = MultimodalCase(
    case=CaseRef(case_id="CASE_0000", patient_id="PAT_0000"),
    expected_modalities=("clinical", "mutations", "transcriptomics", "ct"),
    tables={"clinical": omic_cohort.clinical.subset_samples(["CASE_0000"])},
)  # case.missing_modalities == ("mutations", "transcriptomics", "ct")

# 2. Pre-modeling cohort integrity audit (duplicates, collisions, missingness, kappa, SMD)
audit_rows = [
    CohortRow(case_id=r.case_id, patient_id=r.patient_id, site_id=r.site_id, label=r.label)
    for r in cohort_records
]
integrity = audit_cohort_integrity(audit_rows)

# 3. Zero-leakage leave-site-out cross-validation splits (rejects cross-site patients)
lso_plan = leave_site_out_splits(cohort_records)
first_fold = lso_plan.folds[0]

# 4. Exact duplicate collapsing & leak-free out-of-sample ComBat harmonization
table: FeatureTable = csv_cohort.features
dedup_table, dup_groups = table.deduplicate_features(atol=1e-10)
train_idx = [dedup_table.sample_ids.index(rec.case_id) for rec in first_fold.train]
test_ids = [rec.case_id for rec in first_fold.test]
train_batches = [site_by_case[cid] for cid in dedup_table.sample_ids]
test_batches = [site_by_case[cid] for cid in test_ids]

harm_all, combat_params = dedup_table.combat_harmonize(train_batches, fit_indices=train_idx)
test_table = dedup_table.subset_samples(test_ids)
# Apply frozen training parameters to held-out rows without refitting:
# test_harm = test_table.apply_combat(combat_params, test_batches)
# Equivalent helper: combat_params.transform(test_table, test_batches)

# 5. Biology-vs-shortcut and LSO Simpson-shift auditing
signal_report = audit_feature_signals(
    dedup_table,
    y_true=labels,
    site_ids=site_ids,
    feature_groups={"clinical": ("age", "biomarker_a"), "assay_panel": ("assay_x", "assay_y")},
)

# 6. Optional imaging axis: deduplicated multimodal radiomics & contour-perturbation stability
# base_rad = extract_multimodal_radiomics({"ct": ct_img, "mr": mr_img}, {"roi": mask_img})
# erod_mask = perturb_mask_mm(mask_img, mode="erode", radius_mm=1.0).perturbed_mask
# erod_rad = extract_multimodal_radiomics({"ct": ct_img, "mr": mr_img}, {"roi": erod_mask})
# rad_table, rad_groups = build_radiomics_feature_table([("CASE_0000", "PAT_0000", base_rad)])
# erod_table, _ = build_radiomics_feature_table([("CASE_0000", "PAT_0000", erod_rad)])
# stability = summarize_feature_perturbation_stability(rad_table, {"erode_1mm": erod_table})
```

### 4.2 Exceptions and Structured `Finding` Diagnostics

| Mechanism | Symbol / Code | Severity / Type | Trigger |
| --- | --- | --- | --- |
| Exception | `ContractViolationError` | Fatal | Infinite values or invalid shapes in `FeatureTable`, unseen batch labels in `apply_combat` / `CombatParameters.transform`, passing both `fit_indices` and `parameters`, `< 2` finite rows per batch in ComBat, cross-site patient leakage in `leave_site_out_splits`, non-mask/non-aligned radiomics inputs |
| Exception | `InputError` | Fatal | Malformed CSV/JSON inputs, missing `site_col`, invalid `CohortRow` or threshold values, `< 2` distinct sites or single-class `y_true` in `audit_feature_signals`, empty radiomics records |
| Exception | `MissingMetadataError` | Fatal | One or more `CaseRecord` entries missing `site_id` in `leave_site_out_splits` |
| Exception | `GeometryError` | Fatal | Mismatched shape, axes, coordinate system, or affine (`> 1e-4` mm) across images and ROI masks in `extract_multimodal_radiomics` |
| Finding | `duplicate_case_ids` | `error` | Duplicate `case_id` rows detected in `audit_cohort_integrity` |
| Finding | `cross_site_patient_collision` | `error` | Same `patient_id` appears under more than one known `site_id` |
| Finding | `placeholder_patient_ids` | `warning` | Default or configured placeholder patient IDs (e.g., `"unknown"`, `"n/a"`) detected |
| Finding | `patient_id_collapse` | `warning` | Single `patient_id` exceeds row count or cohort share thresholds |
| Finding | `site_missingness_disparity` | `warning` | Cross-site missingness gap exceeds `max_missingness_gap` (`0.15`) |
| Finding | `label_discordance` | `warning` | Primary vs. secondary label discordance exceeds `max_label_discordance` (`0.10`) |
| Finding | `site_prevalence_shift` | `warning` | Cross-site label prevalence spread exceeds `max_prevalence_spread` (`0.15`) |
| Finding | `site_covariate_shift` | `warning` | Numeric metadata field exhibits pairwise `|SMD| >= max_smd_warning` (`0.2`) |
| Finding | `duplicate_features_detected` | `warning` | Exact duplicate columns (`NaN`-aligned) detected in `audit_feature_signals` |
| Finding | `scanner_shortcut_risk` | `warning` | Top unique feature exceeds label-conditioned site separability `>= shortcut_risk_threshold` (`0.75`) |
| Finding | `site_direction_flip` | `info` | Top unique feature reverses effect direction between sites |
| Finding | `pooled_lso_simpson_shift` | `warning` | Feature group `weighted_within_site_auroc - pooled_lso_auroc >= simpson_gap_threshold` (`0.05`) |
| Finding | `mutation_panel_coverage_assumed` | `info` | cBioPortal loader marked unprofiled patients as `np.nan` using `sequenced_patient_ids` / `sample_by_patient` |
| Finding | `mutation_sampling_unverified` | `info` | cBioPortal bundle lacked sampling metadata; zero mutation rows encoded as `0.0` (wild-type) |
| Finding | `roi_below_min_voxels` | `warning` | ROI skipped in `extract_multimodal_radiomics` for having fewer than `min_voxels` voxels |

### 4.3 Studio Boundary & Companion Resources

In **PyNumbra Studio**, imaging-optional CSV and cBioPortal cohorts load directly with `cases={}` and zero fabricated 3D images (`pynumbra studio --cohort-csv ...` or `--cbioportal ...`). Full-row `cohort_audit` diagnostics, missingness breakdowns, and cross-site metrics are computed exclusively in Python and serialized as strict RFC-8259 JSON for display.

- **Method Cards & ADRs:**
  - [Multi-Omic Contracts, Classification, Survival & Modality Ablation](../methods/multiomics-classification-and-survival.md)
  - [Signal Auditing, Cohort Integrity & Decision Stability](../methods/signal-audit-cohort-integrity-and-decision-stability.md)
  - [Radiobiology, Multi-Modality & Clinical QA](../methods/radiobiology-multimodality-and-clinical-qa.md)
  - [ADR-0022](../adr/0022-signal-audit-attribution-sanity-and-out-of-sample-combat.md)
  - [ADR-0024](../adr/0024-contour-perturbation-preprocessing-multimodal-radiomics-and-roi-attribution.md)
  - [ADR-0026](../adr/0026-domain-agnostic-cohort-integrity-auditing.md)
- **Interactive Curriculum Notebooks:**
  - {doc}`/_generated/notebooks/09_multiomics_classification_and_survival`
  - {doc}`/_generated/notebooks/14_multi_instance_cohort_and_survival_audit`
