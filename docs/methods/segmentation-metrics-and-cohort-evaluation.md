# Scientific Method Card: Segmentation Metrics & Patient-Clustered Cohort Evaluation

## 1. Purpose & Scope

Quantify 3D volumetric segmentation agreement in **physical millimeter (mm) and milliliter (mL) units**, construct spatial failure overlays (`TN/TP/FP/FN`), and aggregate multi-case/multi-lesion cohorts using **patient-clustered bootstrap confidence intervals** without hiding empty masks or missing values.

## 2. Algorithm & Equations

### Volumetric Overlap & Volumes

Given binary 3D masks $P, R \in \{0, 1\}^{S \times R \times C}$ sharing an aligned `SpatialGeometry` with voxel volume $V_{\text{vox}} = |\det(A_{3\times 3})| / 1000\text{ mL}$:

$$\text{Dice}(P, R) = \frac{2|P \cap R|}{|P| + |R|}, \qquad \Delta V = (|P| - |R|)\, V_{\text{vox}}$$

### Physical-Area-Weighted Surface Dice & Hausdorff Distances

1. Identify all 6-connected boundary voxels $b \in \partial P$ and $\partial R$. Each exposed voxel face perpendicular to axis $k \in \{0, 1, 2\}$ contributes physical area $a_k = \prod_{j \ne k} s_j\text{ mm}^2$ using exact `geometry.spacing` (`s_0, s_1, s_2`).
2. Map surface voxel centers into world coordinates ($\text{mm}$) via `geometry.index_to_world`, preserving anisotropic and oblique transforms.
3. For each point $p \in \partial P$, compute exact nearest Euclidean distance $d(p, \partial R) = \min_{r \in \partial R} \|p - r\|_2$ (and symmetrically $d(r, \partial P)$).
4. **Surface Dice** at tolerance $\tau \ge 0\text{ mm}$:
   $$\text{SD}_\tau(P, R) = \frac{\sum_{p \in \partial P} a_p \mathbb{I}[d(p, \partial R) \le \tau] + \sum_{r \in \partial R} a_r \mathbb{I}[d(r, \partial P) \le \tau]}{\sum_{p \in \partial P} a_p + \sum_{r \in \partial R} a_r}$$
5. **HD95** and **Max Hausdorff**: 95th percentile and maximum of the pooled bidirectional surface distances $d(p, \partial R) \cup d(r, \partial P)$ ($\text{mm}$).

### Patient-Clustered Bootstrap Confidence Intervals

When multiple lesions/timepoints belong to the same patient (`patient_id`), cases are resampled at the **patient cluster** level (`n_bootstrap` replicates with replacement), pooling all finite observations from sampled patients to compute the $(1 - \alpha)/2$ and $1 - (1 - \alpha)/2$ percentiles.

## 3. Parameters & Safeguards

- `evaluate_segmentation(..., tolerance_mm=2.0)`: defaults to 2.0 mm physical boundary tolerance; rejects misaligned affines (`atol=1e-4` mm) via `GeometryError`.
- `aggregate_cohort_metrics(..., ci_level=0.95, n_bootstrap=1000)`: omits CIs and warns when fewer than 2 patients have finite values.

## 4. Rejection Conditions & Findings

- `both_empty`: `dice=1.0`, `surface_dice=1.0`, surface distances `0.0` mm, emits `Finding(code="both_masks_empty", severity="info")`.
- `pred_empty` / `ref_empty`: `dice=0.0`, `surface_dice=0.0`, distances `inf`, emits `Finding(code="empty_mask_mismatch", severity="warning")`; JSON serialization sets non-finite metrics to `None` and records field names in `nonfinite_metrics`.

## 5. Known Limitations

- Discrete 6-connected boundary voxel centers differ slightly (`<= 1/2` voxel diagonal) from continuous marching-cubes subvoxel mesh surfaces on curved geometries, though max surface-voxel Hausdorff aligns with voxel-based reference Hausdorff filters (`SimpleITK.HausdorffDistanceImageFilter`).
- High Dice scores on large structures can still mask small, clinically critical focal errors near organs at risk; inspect `hd95_mm`, `surface_dice`, and `build_error_map` jointly.

## 6. Validation Evidence & References

- `tests/scientific/test_segmentation_and_cohort.py`: analytical identical/shifted/disjoint anisotropic boxes, oblique affines, all 3 empty-mask regimes, patient-clustered bootstrap determinism.
- `tests/reference/test_simpleitk_parity.py::test_sitk_parity_segmentation_hausdorff`: exact match against `SimpleITK.HausdorffDistanceImageFilter` (`< 1e-5` mm).
- References:
  - Maier-Hein L et al. *Metrics reloaded: recommendations for image analysis validation.* Nature Methods 2024;21:195–212.
  - Nikolov S et al. *Clinically Applicable Segmentation of Head and Neck Anatomy for Radiotherapy.* J Med Internet Res 2021;23(7):e26151.
