# Method Card: Radiobiology, Multi-Modality Ingestion, DVF Warping, and Clinical QA Metrics

## 1. Purpose & Scope

Covers the pure-NumPy and DICOM/RT extensions added under `core/`, `imaging/`, `evaluation/`, and optional `viz/`:

- **Radiobiology (`core/radiobiology.py`):** Linear-Quadratic `compute_bed`, `compute_eqd2`, co-registered `accumulate_eqd2_doses`, and `evaluate_dose_constraints`.
- **Nomenclature (`core/nomenclature.py`):** AAPM TG-263 ROI auditing (`audit_tg263_names`) without silent laterality inference, plus explicit lineage-tracked renaming (`map_roi_names`).
- **DVF Warping & Radiomics/ComBat (`core/resampling.py`, `core/radiomics.py`, `core/tabular.py`):** Pull-mapping 3D displacement warping (`warp_image_dvf`), 18 IBSI-aligned 3D first-order/shape/GLCM features (`extract_radiomics_features`), and training-fit-only Empirical Bayes ComBat (`FeatureTable.combat_harmonize`).
- **Multi-Modality DICOM & SEG (`imaging/dicom_series.py`, `imaging/seg.py`, `imaging/pipeline.py`, `imaging/datasets.py`):** `load_mr_series`, `load_pet_series`, `load_cbct_series`, `load_dicom_seg`, `align_rt_volume`, `load_cbioportal_study_json`, and `load_openkbp_case_csv`.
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

## 3. Parameters & Tolerances

- Geometry matching defaults to `GeometryTolerance(position_mm=0.01, orientation=1e-4)` and `affine_atol=1e-4`.
- `warp_image_dvf` enforces `require_non_folding=True` (`min(det(J)) > 0`) and `interpolation="nearest"` for boolean masks.
- `compute_gamma_index` defaults to `3% / 3 mm`, `10%` global dose threshold, and `search_radius_factor=1.5`.

## 4. Rejection Conditions & Findings

- Mismatched `FrameOfReferenceUID` or grids raise `GeometryError`.
- Enhanced multiframe MR/PET, non-`BINARY` DICOM SEG, and compressed transfer syntaxes raise `UnsupportedInputError`.
- `load_cbct_series` emits `cbct_hu_calibration_caveat`; `load_mr_series` emits `mr_arbitrary_intensity_units`; `compute_gamma_index` emits `deliverability_not_inferred`; `evaluate_competing_risks` flags `naive_km_competing_risk_upward_bias` when competing events inflate `1 - KM`.

## 5. Known Limitations

- Pure-NumPy 3D GLCM uses 6-connected axial/orthogonal offsets (`dz/dy/dx` unit steps) rather than full 26-connected multi-distance interpolation; users needing full IBSI wavelets/LoG filters should pair with a dedicated radiomics backend.
- `compute_gamma_index` searches integer voxel offsets within `dta_mm * search_radius_factor` without sub-voxel dose interpolation.
- `load_cbioportal_study_json` maps standard `SEX`, `HPV*`, and `CLINICAL_STAGE` attributes heuristically and preserves unmapped numeric strings via float parsing (`NaN` otherwise).

## 6. Validation Evidence & References

- Analytical known-answer, rejection contract, and SimpleITK reference parity tests in `tests/unit/test_radiobiology_nomenclature_and_radiomics.py`, `tests/scientific/test_dvf_gamma_decision_and_competing_risks.py`, `tests/scientific/test_multimodality_dicom_seg_and_datasets.py`, and `tests/reference/test_simpleitk_parity.py`.
- Smoke-validated against public TCIA (`Vestibular-Schwannoma-SEG`, `NSCLC-Radiomics`) and cBioPortal (`hnsc_tcga`) artifacts.
- References: AAPM TG-263 (Mayo et al., *Med Phys* 2018); Low et al. Gamma evaluation (*Med Phys* 1998); Vickers & Elkin Decision Curve Analysis (*Med Decis Making* 2006); Zwanenburg et al. IBSI (*Radiology* 2020).
