# Scientific Method Card: Segmentation Metrics & Patient-Clustered Cohort Evaluation

## 1. Purpose & Scope

Quantify 3D volumetric segmentation agreement in **physical millimeter (mm) and milliliter (mL) units**, construct spatial failure overlays (`TN/TP/FP/FN`), and aggregate multi-case/multi-lesion cohorts using **patient-clustered bootstrap confidence intervals** without hiding empty masks or missing values. Also covers 3D multi-instance morphometry (`analyze_mask_instances`, `label_connected_components_3d`), component-matched size-stratified instance evaluation (`evaluate_instance_segmentation`), and cohort micro-pooling (`aggregate_cohort_instance_segmentation`).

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

When multiple lesions/timepoints belong to the same patient (`patient_id`), cases are resampled at the **patient cluster** level (`n_bootstrap` replicates with replacement), pooling all finite observations from sampled patients to compute the $(1 - \alpha)/2$ and $1 - (1 - \alpha)/2$ percentiles. `CaseMetricRecord` supports an optional identifier-validated `site_id` (kept strictly distinct from clinical/biological `subgroup`), provides `CaseMetricRecord.from_case_record(...)` to preserve `CaseRef`, `patient_id`, and `site_id` from `CaseRecord`, and populates per-site `CohortResult.by_site` summaries in `aggregate_cohort_metrics` whenever any included record carries a `site_id` (omitted from `CohortResult.to_dict()` when empty).

### Multi-Instance 3D Morphometry (`label_connected_components_3d`, `analyze_mask_instances`)

- Boolean 3D masks in `("slice", "row", "column")` order are decomposed with 6-, 18-, or 26-connectivity (default `26`). `label_connected_components_3d` uses lazy `scipy.ndimage.label` when `scipy` is installed and an exact pure-NumPy fallback otherwise, then re-indexes components deterministically by descending voxel count and ascending physical centroid.
- Per instance, `analyze_mask_instances` computes voxel count and physical volume (mL), exact anisotropic/oblique physical maximum Feret diameter (mm) between surface-voxel centers through `geometry.index_to_world`, equivalent spherical diameter (mm), centroid (mm, LPS), and surface-voxel metrics. Optional `container_mask` reports container volume and out-of-container instances (`instances_outside_container_mask`); optional `reference_structures` report exact physical surface-to-surface distances (mm).
- Components below `min_voxels` are filtered with `instances_filtered_below_min_voxels`; empty masks emit `empty_instance_mask`; empty containers emit `empty_container_mask`. `label_map` serializes metadata and SHA-256 only.

### Component-Matched & Size-Stratified Instance Evaluation (`evaluate_instance_segmentation`, `aggregate_cohort_instance_segmentation`)

- Both masks are decomposed with `analyze_mask_instances`. Raw voxel-overlap incidence is recorded before matching to detect merged predictions (`merged_predicted_instances`) and split references (`split_reference_instances`).
- Deterministic greedy 1-to-1 matching uses `match_criterion` in `{"any_overlap", "iou", "dice", "centroid_distance_mm"}` (default `"any_overlap"`) with `match_threshold` (IoU/Dice minimum or centroid distance maximum in mm). Matched pairs receive exact physical HD95 (mm) and Surface Dice at every tolerance in `surface_tolerances_mm` (default `(1.0, 2.0)` mm).
- Instances are binned by `max_diameter_mm` (default) or `equivalent_spherical_diameter_mm` over half-open bins `size_bins_mm` (default `((0.0, 3.0), (3.0, 5.0), (5.0, 10.0), (10.0, inf))` mm) with per-bin precision/recall/F1 and penalized instance Dice.
- Explicit empty regimes: `both_masks_empty`, `reference_mask_empty`, `prediction_mask_empty`; cohort micro-pooling aggregates per-case results (`aggregate_cohort_instance_segmentation`) and emits `cohort_reference_empty` / `cohort_prediction_empty` when applicable. Passing `patient_ids` (`Mapping[str, str]` or aligned 1D sequence) reports `n_patients` and defaults `n_bootstrap` to `200` (when `n_bootstrap is None`) to compute patient-clustered percentile bootstrap CIs for `f1_score` (`f1_score_ci_low`, `f1_score_ci_high`) and `mean_penalized_instance_dice` (`mean_penalized_instance_dice_ci_low`, `mean_penalized_instance_dice_ci_high`) on `CohortInstanceSegmentationResult`.

## 3. Parameters & Safeguards

- `evaluate_segmentation(..., tolerance_mm=2.0)`: defaults to 2.0 mm physical boundary tolerance; rejects misaligned affines (`atol=1e-4` mm) via `GeometryError`.
- `aggregate_cohort_metrics(..., ci_level=0.95, n_bootstrap=1000)`: omits CIs and warns when fewer than 2 patients have finite values.
- `evaluate_instance_segmentation` requires aligned boolean masks (`intensity_unit == "mask"`, affine tolerance `1e-4` mm), unique non-negative `surface_tolerances_mm`, and non-overlapping `size_bins_mm`; `aggregate_cohort_instance_segmentation` requires identical bin structure across cases.

## 4. Rejection Conditions & Findings

- `both_empty`: `dice=1.0`, `surface_dice=1.0`, surface distances `0.0` mm, emits `Finding(code="both_masks_empty", severity="info")`.
- `pred_empty` / `ref_empty`: `dice=0.0`, `surface_dice=0.0`, distances `inf`, emits `Finding(code="empty_mask_mismatch", severity="warning")`; JSON serialization sets non-finite metrics to `None` and records field names in `nonfinite_metrics`.

## 5. Known Limitations

- Discrete 6-connected boundary voxel centers differ slightly (`<= 1/2` voxel diagonal) from continuous marching-cubes subvoxel mesh surfaces on curved geometries, though max surface-voxel Hausdorff aligns with voxel-based reference Hausdorff filters (`SimpleITK.HausdorffDistanceImageFilter`).
- High Dice scores on large structures can still mask small, clinically critical focal errors near organs at risk; inspect `hd95_mm`, `surface_dice`, and `build_error_map` jointly.
- Instance matching is deterministic greedy 1-to-1 matching, not a globally optimal assignment; inspect merged/split findings and size-stratified bins when instances touch or vary widely in size. Default size bins are domain-configurable and carry no clinical meaning on their own.

## 6. Validation Evidence & References

- `tests/scientific/test_segmentation_and_cohort.py`: analytical identical/shifted/disjoint anisotropic boxes, oblique affines, all 3 empty-mask regimes, patient-clustered bootstrap determinism.
- `tests/unit/test_instance_morphometry.py` and `tests/unit/test_instance_segmentation.py`: anisotropic/oblique Feret diameters, container/reference distances, filtering and empty regimes, greedy matching criteria, merged/split diagnostics, size bins, and cohort micro-pooling.
- `tests/reference/test_simpleitk_parity.py::test_sitk_parity_segmentation_hausdorff`: exact match against `SimpleITK.HausdorffDistanceImageFilter` (`< 1e-5` mm).
- References:
  - Maier-Hein L et al. *Metrics reloaded: recommendations for image analysis validation.* Nature Methods 2024;21:195–212.
  - Nikolov S et al. *Clinically Applicable Segmentation of Head and Neck Anatomy for Radiotherapy.* J Med Internet Res 2021;23(7):e26151.
