# Extract Instances and Stress-Test Contours

Decompose 3D binary masks into physical-space connected components, run
size-stratified 1-to-1 instance evaluation across single cases and cohorts, and
stress-test contour robustness with spacing-aware `±1–2 mm` perturbations.

```{note}
For the math behind Dice volume bias, Surface Dice, HD95, and 1-to-1 instance
matching, see [Segmentation Metrics](../../concepts/03-segmentation-metrics.md).
```

## 1. Extract 3D Connected Components in Physical Units

`analyze_mask_instances` computes connected components on a boolean
`SpatialImage` (`intensity_unit="mask"`) and measures physical volume (mm³ / cc),
3D Feret diameter (mm), equivalent spherical diameter (mm), and nearest-neighbor
surface distance (mm) through `mask.geometry.index_to_world`.

```python
import numpy as np

from pynumbra.analysis import evaluate_perturbation_stability, perturb_mask_mm
from pynumbra.core import SpatialGeometry, SpatialImage, analyze_mask_instances
from pynumbra.evaluation import (
    aggregate_cohort_instance_segmentation,
    evaluate_instance_segmentation,
)

# Anisotropic 3D grid: 2.0 mm slice, 1.0 mm row, 1.0 mm column
geom = SpatialGeometry(
    shape=(20, 40, 40),
    affine=np.diag([2.0, 1.0, 1.0, 1.0]),
    axes=("slice", "row", "column"),
    coordinate_system="LPS",
)

ref_arr = np.zeros(geom.shape, dtype=np.bool_)
ref_arr[4:9, 6:16, 6:16] = True  # Large component
ref_arr[12:14, 26:30, 26:30] = True  # Small component

pred_arr = np.zeros(geom.shape, dtype=np.bool_)
pred_arr[4:9, 7:17, 6:16] = True  # Slight boundary shift on large component
pred_arr[15:16, 33:35, 33:35] = True  # Tiny false positive; small ref missed

ref_mask = SpatialImage(array=ref_arr, geometry=geom, intensity_unit="mask")
pred_mask = SpatialImage(array=pred_arr, geometry=geom, intensity_unit="mask")

morph = analyze_mask_instances(ref_mask, connectivity=26, min_voxels=1)
print("instance_count:", morph.instance_count, "total_volume_cc:", round(morph.total_volume_cc, 4))
for rec in morph.instances:
    print(
        f"  id={rec.instance_id}: vox={rec.voxel_count}, vol_cc={rec.volume_cc:.4f}, "
        f"max_diam_mm={rec.max_diameter_mm:.2f}, nn_mm={rec.nearest_neighbor_mm:.2f}"
    )
```

Output:

```text
instance_count: 2 total_volume_cc: 1.064
  id=1: vox=500, vol_cc=1.0000, max_diam_mm=15.03, nn_mm=17.49
  id=2: vox=32, vol_cc=0.0640, max_diam_mm=4.69, nn_mm=17.49
```

## 2. Evaluate Size-Stratified 1-to-1 Instance Matching

Aggregate whole-mask Dice can stay high even when small components are missed.
`evaluate_instance_segmentation` matches components 1-to-1, reports penalized
instance Dice, flags merged/split instances, and stratifies sensitivity,
precision, and F1 by physical size bin. Pool per-case results with
`aggregate_cohort_instance_segmentation` (pass optional `patient_ids` and
`n_bootstrap` to report `n_patients` and patient-clustered percentile CIs for
`f1_score` and `mean_penalized_instance_dice`).

```python
inst_eval = evaluate_instance_segmentation(
    pred_mask,
    ref_mask,
    connectivity=26,
    match_criterion="any_overlap",
    surface_tolerances_mm=(1.0, 2.0),
)
print(
    f"TP={inst_eval.true_positives}, FP={inst_eval.false_positives}, "
    f"FN={inst_eval.false_negatives}, F1={inst_eval.f1_score:.3f}, "
    f"penalized_dice={inst_eval.penalized_instance_dice:.3f}, "
    f"mean_matched_hd95_mm={inst_eval.mean_matched_hd95_mm:.2f}"
)
for label, metrics in inst_eval.size_stratified.items():
    print(
        f"  {label}: ref={metrics.reference_count}, TP={metrics.true_positives}, "
        f"FN={metrics.false_negatives}, FP={metrics.false_positives}, sens={metrics.sensitivity:.2f}"
    )

cohort_inst = aggregate_cohort_instance_segmentation(
    [("CASE_001", inst_eval), ("CASE_002", inst_eval)]
)
print(
    f"cohort n={cohort_inst.n_cases}: precision={cohort_inst.precision:.3f}, "
    f"recall={cohort_inst.recall:.3f}, "
    f"mean_fp_per_case={cohort_inst.mean_false_positives_per_case:.2f}"
)
```

Output:

```text
TP=1, FP=1, FN=1, F1=0.500, penalized_dice=0.300, mean_matched_hd95_mm=1.00
  [0, 3) mm: ref=0, TP=0, FN=0, FP=1, sens=0.00
  [3, 5) mm: ref=1, TP=0, FN=1, FP=0, sens=0.00
  [5, 10) mm: ref=0, TP=0, FN=0, FP=0, sens=0.00
  [10, inf) mm: ref=1, TP=1, FN=0, FP=0, sens=1.00
cohort n=2: precision=0.500, recall=0.500, mean_fp_per_case=1.00
```

## 3. Stress-Test Contours with Spacing-Aware `±1–2 mm` Perturbations

`perturb_mask_mm` uses anisotropic Euclidean distance transforms
(`sampling=mask.geometry.spacing`) so a `2.0 mm` dilation or erosion applies
the same physical margin along both 2.0 mm slice axes and 1.0 mm in-plane axes.
Feed baseline and perturbed model scores into `evaluate_perturbation_stability`
to measure Spearman `rho`, `ICC(A,1)`, and binary reclassification rate.

```python
dilated = perturb_mask_mm(ref_mask, mode="dilate", radius_mm=2.0)
eroded = perturb_mask_mm(ref_mask, mode="erode", radius_mm=2.0, preserve_non_empty=True)
shifted = perturb_mask_mm(ref_mask, mode="shift", shift_mm=(2.0, 0.0, 0.0))

print(
    f"dilate: {dilated.original_voxels} -> {dilated.perturbed_voxels} "
    f"({dilated.volume_change_fraction:+.2%})"
)
print(
    f"erode:  {eroded.original_voxels} -> {eroded.perturbed_voxels} "
    f"({eroded.volume_change_fraction:+.2%}), findings={[f.code for f in eroded.findings]}"
)
print(
    f"shift:  {shifted.original_voxels} -> {shifted.perturbed_voxels} "
    f"({shifted.volume_change_fraction:+.2%})"
)

baseline_scores = np.array([0.12, 0.31, 0.48, 0.52, 0.74, 0.89])
perturbed_scores = np.array([0.15, 0.28, 0.54, 0.47, 0.71, 0.86])
stability = evaluate_perturbation_stability(
    baseline_scores,
    perturbed_scores,
    perturbation_name="dilate_2mm",
    threshold=0.5,
)
print(
    f"stability: rho={stability.spearman_rho:.3f}, icc={stability.icc_agreement:.3f}, "
    f"reclassified={stability.n_reclassified}/{stability.n_samples} "
    f"({stability.reclassification_rate:.1%}), "
    f"findings={[f.code for f in stability.findings]}"
)
```

Output:

```text
dilate: 532 -> 1256 (+136.09%)
erode:  532 -> 108 (-79.70%), findings=[]
shift:  532 -> 532 (+0.00%)
stability: rho=0.943, icc=0.989, reclassified=2/6 (33.3%), findings=['perturbation_reclassification_high']
```

## Common Pitfalls

- **Non-boolean masks or missing `intensity_unit="mask"`.** All three
  functions (`analyze_mask_instances`, `evaluate_instance_segmentation`, and
  `perturb_mask_mm`) reject `uint8`/`float32` masks with
  `ContractViolationError`.
- **Mismatched `size_bins_mm` across cases.**
  `aggregate_cohort_instance_segmentation` raises `InputError` if cases use
  different bin edges.
- **Voxel-space morphological operations on anisotropic grids.** Never replace
  `perturb_mask_mm` with isotropic voxel dilation/erosion when slice spacing
  differs from in-plane spacing.
- **Small ROIs emptied by erosion.** Set `preserve_non_empty=True` if downstream
  feature extraction requires a non-empty mask; PyNumbra still records the
  `erosion_emptied_mask` warning finding.

## Related Documentation

- [Segmentation Metrics & Cohort Evaluation](../../methods/segmentation-metrics-and-cohort-evaluation.md)
- [Load DICOM, RT, SEG, and NIfTI Volumes](load-dicom-rt-and-nifti.md)
