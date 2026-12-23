# Contour Perturbation QA, Affine-Preserving Preprocessing, Multimodal Radiomics, and ROI Attribution

Implements **ADR-0024** plus vectorized pure-NumPy EDT optimization (`UC-011`).

## 1. Purpose & Scope

Geometry-safe physical-millimeter preprocessing, contour perturbation robustness QA, deduplicated multi-modal/multi-ROI radiomics extraction, and quantitative ROI attribution localization without mandatory `scipy`.

- **Public APIs:**
  - `pynumbra.analysis.interventions`: `perturb_mask_mm`, `evaluate_perturbation_stability`, `summarize_feature_perturbation_stability`
  - `pynumbra.core.image`: `BoundingBox3D`, `normalize_intensity`, `compute_mask_bounding_box_mm`, `crop_spatial_image`, `crop_to_mask_mm`
  - `pynumbra.core.radiomics`: `MultimodalRadiomicsResult`, `extract_multimodal_radiomics`, `build_radiomics_feature_table`
  - `pynumbra.analysis.attribution`: `ROIAttributionSummary`, `AttributionLocalizationResult`, `summarize_attribution_by_roi`
  - `pynumbra.core.identity`: `sanitize_identifiers`
- **Exclusions:** Does not replace clinical margin guidelines or deformable registration QA.

## 2. Algorithm & Equations

- **Physical-mm contour perturbation:** Computes anisotropic Euclidean distance transforms using physical LPS `spacing = (dz, dy, dx)` mm (`scipy.ndimage.distance_transform_edt` when installed, otherwise exact pure-NumPy `_edt_3d_numpy`). Erosion pads all six volume faces with 1 voxel of `False` (`border_value=0`).
- **Vectorized pure-NumPy 3D EDT (`_edt_3d_numpy`):**
  1. Active bounding-box pre-crop (when the foreground mask is strictly separated from volume borders by `False`).
  2. Exact `O(N)` vectorized forward/backward cumulative nearest-zero scan along axis 0.
  3. Exact chunked-vectorized 1D squared-distance passes along axes 1 and 2 (capped to 32 MB temporary working buffer; falls back to O(n) Felzenszwalb-Huttenlocher lines for dimensions `> 256`).
- **Perturbation stability metrics:** Spearman rank correlation, two-way random-effects absolute agreement ICC(A,1), absolute delta quantiles, and threshold reclassification rate.
- **Affine-preserving cropping:** Updates `affine[:3, 3]` as `affine @ [slice_start, row_start, col_start, 1]^T`, preserving voxel-to-world coordinates across oblique and anisotropic grids.
- **Deduplicated multimodal radiomics:** Emits `{roi}__shape_*` once per ROI when `deduplicate_shape=True`, preventing redundant mask-geometry columns from distorting linear models or feature rankings.
- **ROI attribution enrichment:** `enrichment_ratio = abs_mass_fraction / volume_fraction` (with per-channel absolute shares for 4D `(C, D, H, W)` attributions).

## 3. Parameters & Tolerances

- Parity target vs `scipy.ndimage.distance_transform_edt`: `< 1e-10 mm`.
- Measured pure-NumPy `_edt_3d_numpy` benchmark (anisotropic `(3.0, 1.1, 0.9)` mm sphere, inner + outer transforms, no `scipy`):
  - `64^3`: `0.061 s`, peak `42.8 MB`, max error `1.42e-14 mm`
  - `96^3`: `0.209 s`, peak `63.2 MB`, max error `2.84e-14 mm`
  - `128^3`: `0.624 s`, peak `109.1 MB`, max error `2.84e-14 mm`
- Default perturbation stability warning thresholds: `min_spearman_warning = 0.85`, `max_reclassification_warning = 0.15`.

## 4. Rejection Conditions & Findings

- Non-boolean masks or non-matching `SpatialGeometry` fail loudly with `ContractViolationError` / `InputError`.
- Findings: `roi_below_min_voxels`, `zero_attribution_map`, and stability warnings when Spearman drops or reclassification spikes.

## 5. Known Limitations

- Trilinear sub-voxel shifts smooth sharp binary boundaries before thresholding at `0.5`.
- Volumes with any dimension `> 256` fall back to line-wise Felzenszwalb-Huttenlocher EDT when `scipy` is absent.

## 6. Validation Evidence & References

- Verified by `tests/unit/test_contour_perturbation_and_preprocessing.py`, `tests/unit/test_multimodal_radiomics_and_roi_attribution.py`, `tests/reference/test_simpleitk_parity.py`, and `tests/unit/test_remediation_regressions.py`.
- Felzenszwalb & Huttenlocher (2012), *Distance Transforms of Sampled Functions*, Theory of Computing.
- McGraw & Wong (1996), *Forming inferences about some intraclass correlation coefficients*, Psychological Methods.
