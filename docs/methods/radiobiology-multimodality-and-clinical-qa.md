# Method Card: Radiobiology, Multi-Modality Ingestion, DVF Warping, and Clinical QA Metrics

## 1. Purpose & Scope

Covers the pure-NumPy and DICOM/RT extensions added under `core/`, `imaging/`, `evaluation/`, and optional `viz/`:

- **Radiobiology (`core/radiobiology.py`):** Linear-Quadratic `compute_bed`, `compute_eqd2`, co-registered `accumulate_eqd2_doses`, and `evaluate_dose_constraints`.
- **Nomenclature (`core/nomenclature.py`):** AAPM TG-263 ROI auditing (`audit_tg263_names`) without silent laterality inference, plus explicit lineage-tracked renaming (`map_roi_names`).
- **DVF Warping, Preprocessing & Radiomics/ComBat (`core/resampling.py`, `core/image.py`, `core/radiomics.py`, `core/tabular.py`, `core/identity.py`):** Pull-mapping 3D displacement warping (`warp_image_dvf`), 18 IBSI-aligned 3D first-order/shape/GLCM features (`extract_radiomics_features`), deduplicated multimodal/multi-ROI radiomics (`extract_multimodal_radiomics`, `build_radiomics_feature_table`), training-fit-only Empirical Bayes ComBat (`FeatureTable.combat_harmonize`; out-of-sample `CombatParameters.transform` / `FeatureTable.apply_combat`), affine-preserving intensity normalization & cropping (`normalize_intensity`, `compute_mask_bounding_box_mm`, `crop_spatial_image`, `crop_to_mask_mm`), and collision-checked identifier sanitization (`sanitize_identifiers`).
- **Multi-Modality DICOM & SEG (`imaging/dicom_series.py`, `imaging/seg.py`, `imaging/pipeline.py`, `imaging/datasets.py`):** `load_mr_series`, `load_pet_series`, `load_cbct_series`, `load_dicom_seg`, `align_rt_volume`, `load_cbioportal_study_json`, `load_cohort_csv` (`TabularCohort`), and `load_openkbp_case_csv`.
- **Clinical QA & Utility Evaluation (`evaluation/`):** `compute_gamma_index`, `SegmentationMetrics.added_path_length_mm`, `decision_curve_analysis`, `evaluate_competing_risks`, and `compute_inter_rater_agreement`.

## 2. Algorithm & Equations

- **Linear-Quadratic BED / EQD2:**
  $$\text{BED} = D \left(1 + \frac{D / n}{\alpha/\beta}\right), \qquad \text{EQD2} = \frac{\text{BED}}{1 + \frac{2}{\alpha/\beta}}$$
- **3D Gamma Index ($\gamma$):** For every reference voxel $\mathbf{r}$ above `(dose_threshold_pct / 100) * max(D_ref)`,
  $$\gamma(\mathbf{r}) = \min_{\mathbf{p} \in \mathcal{N}(\mathbf{r})} \sqrt{\frac{\|\mathbf{p} - \mathbf{r}\|_2^2}{\Delta d^2} + \frac{(D_{\text{pred}}(\mathbf{p}) - D_{\text{ref}}(\mathbf{r}))^2}{\Delta D^2}}$$
  where $\Delta d$ is `dta_mm` in physical LPS millimeters and $\Delta D$ is `(dd_pct / 100) * D_norm` (global max or local $D_{\text{ref}}(\mathbf{r})$).
- **Added Path Length (APL):** Sum of slice-wise exposed 2D reference contour perimeter lengths (`mm`) across boundary voxels whose 3D Euclidean distance to the nearest predicted surface voxel exceeds `tolerance_mm`.
- **Decision Curve Net Benefit:** $\text{NB}(p_t) = \frac{\text{TP}}{N} - \frac{\text{FP}}{N}\frac{p_t}{1 - p_t}$ for thresholds $p_t \in (0, 1)$.
- **Aalen–Johansen CIF:** $\widehat{\text{CIF}}_k(t) = \sum_{t_j \le t} \hat{S}(t_j^-) \frac{d_{k,j}}{n_j}$, using overall survival $\hat{S}(t_j^-)$ across all event types rather than naive cause-specific $1 - \widehat{\text{KM}}_k(t)$.
- **Cohen's $\kappa$:** $\kappa = 1 - \frac{1 - p_o}{1 - p_e}$ (or $1 - \frac{\sum w_{ij} p_{ij}}{\sum w_{ij} e_{ij}}$ for linear/quadratic weights) with optional patient-clustered bootstrap percentile CIs.
- **Affine-preserving preprocessing (`normalize_intensity`, `crop_spatial_image`, `crop_to_mask_mm`):** `normalize_intensity` supports `"zscore"`, `"minmax"`, and `"window_clip"` while preserving geometry; `crop_spatial_image` translates `geometry.affine[:3, 3]` by `A[:3, :3] @ [slice_start, row_start, col_start]` so every cropped voxel retains its exact LPS world coordinate, and `crop_to_mask_mm` pads the mask bounding box by `margin_mm` clamped to volume bounds.
- **Multimodal radiomics (`extract_multimodal_radiomics`, `build_radiomics_feature_table`):** Extracts features per modality/ROI on matched affines (`affine_atol=1e-4` mm), deduplicates mask-only `shape_*` features once per ROI as `{roi}__shape_*` when `deduplicate_shape=True`, optionally appends pairwise mean deltas `xmod__{roi}__{m2}_minus_{m1}_mean`, emits `roi_below_min_voxels` warnings, and assembles cohort `FeatureTable` rows with explicit `np.nan` for skipped/absent ROI features.

## 3. Parameters & Tolerances

- Geometry matching defaults to `GeometryTolerance(position_mm=0.01, orientation=1e-4)` and `affine_atol=1e-4`.
- `warp_image_dvf` enforces `require_non_folding=True` (`min(det(J)) > 0`) and `interpolation="nearest"` for boolean masks.
- `compute_gamma_index` defaults to `3% / 3 mm`, `10%` global dose threshold, and `search_radius_factor=1.5`.
- `crop_to_mask_mm` requires a non-negative `margin_mm` and aligned image/mask geometry; `extract_multimodal_radiomics` requires non-empty distinct modality and ROI names and co-registered masks.

## 4. Rejection Conditions & Findings

- Mismatched `FrameOfReferenceUID` or grids raise `GeometryError`.
- Enhanced multiframe MR/PET, non-`BINARY` DICOM SEG, and compressed transfer syntaxes raise `UnsupportedInputError`.
- `load_cbct_series` emits `cbct_hu_calibration_caveat`; `load_mr_series` emits `mr_arbitrary_intensity_units`; `compute_gamma_index` emits `deliverability_not_inferred`; `evaluate_competing_risks` flags `naive_km_competing_risk_upward_bias` when competing events inflate `1 - KM`; `extract_multimodal_radiomics` warns `roi_below_min_voxels` for small ROIs; `sanitize_identifiers` rejects collisions after sanitization.

## 5. Known Limitations

- Pure-NumPy 3D GLCM uses 6-connected axial/orthogonal offsets (`(0, 0, 1)`, `(0, 1, 0)`, `(1, 0, 0)`, symmetric, merged, unweighted) rather than IBSI-1 13-direction 26-connected (`IAZD`) or multi-distance interpolation; `glcm_homogeneity` implements inverse difference `1 / (1 + |i - j|)` (`IB1Z`). Users needing full IBSI wavelets/LoG filters should pair with a dedicated radiomics backend.
- Verified IBSI-1 digital phantom intentional definitional deltas (`tests/reference/test_radiomics_ibsi1_parity.py`, 5×4×4 voxels at `2.0 × 2.0 × 2.0 mm`, 74 active ROI voxels, `bin_width=1.0`):
  - `fo_kurtosis` computes Pearson (raw) kurtosis rather than IBSI-1 excess kurtosis (`IPH6`), so `fo_kurtosis - 3.0 == IPH6` (`-0.3546` vs. consensus mode `-0.355`).
  - `fo_energy` multiplies by voxel volume (`sum(x^2) * vox_vol_mm3`, units `intensity^2*mm^3`) rather than IBSI-1 unweighted energy `N8CA` (`4536.0 / 8.0 == 567.0`).
  - `shape_surface_area_mm2` (`488.0 mm^2`), `shape_surface_to_volume_ratio` (`0.824 mm^-1`), and `shape_sphericity` (`0.699`) use an axis-aligned exposed voxel-face mesh rather than IBSI-1 marching-cubes meshes (`C0JK`: `388`, `2PR5`: `0.698`, `QCFX`: `0.843`); voxel-count volume matches `YEKZ` exactly (`shape_volume_cc * 1000.0 == 592.0 mm^3`).
  - Matching statistics agree exactly with hand-derived ground truth and IBSI-1 3-sig-fig consensus modes: `fo_mean` (`Q4LE`: `2.149` vs. `2.15`), `fo_std**2` (`ECT3`, `ddof=0`: `3.045` vs. `3.05`), `fo_skewness` (`KE2A`: `1.084` vs. `1.08`), `fo_median` (`Y12H`: `1`), `fo_p10` (`QG58`: `1`), `fo_p90` (`8DWT`: `4`), `fo_iqr` (`SALO`: `3`), and `fo_entropy` (`TLU2`, base-2 bits: `1.266` vs. `1.27`).
- Multimodal radiomics features are extracted on the native grid; resample modalities to a common grid explicitly before comparison when acquisition spacing differs markedly.
- `compute_gamma_index` searches integer voxel offsets within `dta_mm * search_radius_factor` without sub-voxel dose interpolation.
- `load_cbioportal_study_json` maps standard `SEX`, `HPV*`, and `CLINICAL_STAGE` attributes heuristically and preserves unmapped numeric strings via float parsing (`NaN` otherwise).

## 6. Validation Evidence & References

- Analytical known-answer, rejection contract, SimpleITK reference parity, and IBSI-1 digital phantom benchmark tests in `tests/unit/test_radiobiology_nomenclature_and_radiomics.py`, `tests/scientific/test_dvf_gamma_decision_and_competing_risks.py`, `tests/scientific/test_multimodality_dicom_seg_and_datasets.py`, `tests/reference/test_simpleitk_parity.py`, `tests/reference/test_radiomics_ibsi1_parity.py`, and `tests/reference/test_dca_dcurves_parity.py`.
- Preprocessing, multimodal radiomics, and identifier sanitization tests in `tests/unit/test_contour_perturbation_and_preprocessing.py` and `tests/unit/test_multimodal_radiomics_and_roi_attribution.py`.
- Smoke-validated against public TCIA (`Vestibular-Schwannoma-SEG`, `NSCLC-Radiomics`) and cBioPortal (`hnsc_tcga`) artifacts.
- References: AAPM TG-263 (Mayo et al., *Med Phys* 2018); Low et al. Gamma evaluation (*Med Phys* 1998); Vickers & Elkin Decision Curve Analysis (*Med Decis Making* 2006); Zwanenburg et al. IBSI (*Radiology* 2020).
