# First Imaging & Segmentation Audit

Run an end-to-end imaging and radiation oncology quality-assurance audit on deterministic synthetic anisotropic data—no external downloads required, using only PyNumbra's core install (`numpy`, `pydicom`).

By the end of this walkthrough you will have:

1. Generated and validated a synthetic DICOM CT series from the CLI and exported an identifier-free manifest.
2. Loaded the volume in Python and mapped voxel indices to physical millimeters (`SpatialGeometry`).
3. Measured multi-instance 3D masks in physical space (`analyze_mask_instances`).
4. Evaluated candidate segmentations by physical target size (`evaluate_instance_segmentation`).
5. Stress-tested `±2.0 mm` isotropic contour sensitivity on an anisotropic grid (`perturb_mask_mm`).

> **Research Use Only (`0.1.0.dev0`):** All volumes and masks in this tutorial are synthetic geometric test objects.

## Step 1 — Generate and Validate a Synthetic CT via CLI

Create a 24-slice anisotropic synthetic DICOM CT phantom, discover it, and export an identifier-free JSON case manifest:

```sh
uv run pynumbra ct phantom /tmp/pynumbra_imaging_audit/ct
uv run pynumbra discover /tmp/pynumbra_imaging_audit/ct
uv run pynumbra ct inspect /tmp/pynumbra_imaging_audit/ct \
  --case-id IMG-TUTORIAL-01 \
  --manifest /tmp/pynumbra_imaging_audit/case.manifest.json
```

Verified output:

```text
Wrote 24 synthetic CT DICOM slices to /tmp/pynumbra_imaging_audit/ct
KEY            MOD       INST       SHAPE  SOP CLASS
----------------------------------------------------
27345a31cd6a   CT          24       48x40  CT Image Storage
Skipped files: none
PyNumbra CT Series Summary (research use only)
  Modality / SOP : CT / CT Image Storage
  Shape (S,R,C)  : (24, 48, 40) axes=('slice', 'row', 'column')
  Spacing (mm)   : [2.5, 0.8, 0.6]
  Extent (mm)    : [60.0, 38.4, 24.0]
  Origin (mm)    : [-20.0, -15.0, -30.0] (LPS)
  Orientation    : SPL (max obliquity 0.000 deg)
  Intensity (HU) : min=-1000.00, p01=-1000.00, p50=-1000.00, p99=1000.00, max=1000.00, mean=-690.62, std=494.18
  TransferSyntax : 1.2.840.10008.1.2.1
  Findings: none
```

Notice that the three axes have **different physical spacings** (`2.5 mm` between slices, `0.8 mm` along rows, `0.6 mm` along columns), and the manifest stores SHA-256 fingerprints with zero raw patient identifiers or file paths.

## Step 2 — Load the CT and Inspect `SpatialGeometry`

Load the validated series in Python and verify how voxel indices map to physical LPS world coordinates (in millimeters):

```python
import numpy as np
from pynumbra import load_ct_series

ct = load_ct_series("/tmp/pynumbra_imaging_audit/ct")
geom_ct = ct.image.geometry

print("CT shape:", geom_ct.shape, "axes:", geom_ct.axes)
print("CT spacing (mm):", geom_ct.spacing)
print("CT coords:", geom_ct.coordinate_system, "orientation:", geom_ct.orientation_codes)

pts_mm = geom_ct.index_to_world(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
print("Voxel (0,0,0) -> LPS mm:", pts_mm[0].tolist())
print("Voxel (1,1,1) -> LPS mm:", pts_mm[1].tolist())
```

Verified output:

```text
CT shape: (24, 48, 40) axes: ('slice', 'row', 'column')
CT spacing (mm): (2.5, 0.8, 0.6)
CT coords: LPS orientation: SPL
Voxel (0,0,0) -> LPS mm: [-20.0, -15.0, -30.0]
Voxel (1,1,1) -> LPS mm: [-19.4, -14.2, -27.5]
```

Stepping by `(1, 1, 1)` voxels advances `+2.5 mm` along the slice axis (LPS `S`, coordinate `Z`: `-30.0 → -27.5`), `+0.8 mm` along the row axis (LPS `P`, coordinate `Y`: `-15.0 → -14.2`), and `+0.6 mm` along the column axis (LPS `L`, coordinate `X`: `-20.0 → -19.4`).

## Step 3 — Analyze Multi-Instance 3D Masks in Physical Space

Whole-mask overlap scores can look reassuring even when a model misses a small target or merges neighboring ones. Here we build a synthetic anisotropic grid with **`2.0 mm` slice spacing** and **`1.0 mm` in-plane spacing**, then place four reference targets spanning all four default physical size bins (`[0, 3) mm`, `[3, 5) mm`, `[5, 10) mm`, and `[10, inf) mm`) alongside a container volume and a nearby `critical_organ` structure:

```python
from pynumbra import (
    SpatialGeometry,
    SpatialImage,
    analyze_mask_instances,
    evaluate_instance_segmentation,
    perturb_mask_mm,
)

SHAPE = (16, 28, 28)
geom = SpatialGeometry(
    shape=SHAPE,
    affine=np.diag([2.0, 1.0, 1.0, 1.0]),
    coordinate_system="LPS",
)


def box_mask(z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    arr = np.zeros(SHAPE, dtype=np.bool_)
    arr[z0:z1, y0:y1, x0:x1] = True
    return arr


def as_mask(arr: np.ndarray) -> SpatialImage:
    return SpatialImage(array=arr, geometry=geom, intensity_unit="mask")


# Four reference targets spanning all four default physical size bins
ref_arr = (
    box_mask(2, 4, 2, 4, 2, 3)       # [0, 3) mm
    | box_mask(2, 5, 6, 8, 2, 4)     # [3, 5) mm
    | box_mask(2, 7, 10, 14, 2, 6)   # [5, 10) mm
    | box_mask(2, 9, 16, 24, 2, 10)  # [10, inf) mm
)

# Candidate prediction: exact small, shifted medium, truncated large,
# missed largest target, plus one small false positive
pred_arr = (
    box_mask(2, 4, 2, 4, 2, 3)
    | box_mask(2, 5, 6, 8, 3, 5)
    | box_mask(2, 7, 10, 14, 2, 5)
    | box_mask(12, 14, 2, 4, 2, 3)
)

ref_mask = as_mask(ref_arr)
pred_mask = as_mask(pred_arr)
container_mask = as_mask(box_mask(0, 14, 0, 26, 0, 12))
organ_mask = as_mask(box_mask(2, 5, 9, 10, 2, 4))

morph = analyze_mask_instances(
    ref_mask,
    container_mask=container_mask,
    reference_structures={"critical_organ": organ_mask},
)
print(
    f"Instances: {morph.instance_count} | total={morph.total_volume_cc:.3f} cc | "
    f"container={morph.container_volume_cc:.3f} cc | "
    f"fraction={morph.container_volume_fraction:.4f}"
)
for rec in morph.instances:
    print(
        f"  id={rec.instance_id}: voxels={rec.voxel_count}, vol={rec.volume_cc:.3f} cc, "
        f"max_diam={rec.max_diameter_mm:.2f} mm, "
        f"nn={rec.nearest_neighbor_mm:.2f} mm, "
        f"dist_organ={rec.structure_distances_mm['critical_organ']:.2f} mm"
    )
```

Verified output:

```text
Instances: 4 | total=1.088 cc | container=8.736 cc | fraction=0.1245
  id=1: voxels=448, vol=0.896 cc, max_diam=15.56 mm, nn=3.00 mm, dist_organ=7.00 mm
  id=2: voxels=80, vol=0.160 cc, max_diam=9.06 mm, nn=3.00 mm, dist_organ=1.00 mm
  id=3: voxels=12, vol=0.024 cc, max_diam=4.24 mm, nn=3.00 mm, dist_organ=2.00 mm
  id=4: voxels=4, vol=0.008 cc, max_diam=2.24 mm, nn=3.00 mm, dist_organ=6.00 mm
```

Notice that every distance (`nn=3.00 mm`, `dist_organ=1.00 mm`) and volume (`cc`) respects the `2.0 × 1.0 × 1.0 mm` voxel grid automatically.

## Step 4 — Evaluate Size-Stratified Instance Segmentation

Compare `pred_mask` against `ref_mask` using deterministic 1-to-1 component matching:

```python
seg = evaluate_instance_segmentation(pred_mask, ref_mask)
print(
    f"Overall: TP={seg.true_positives}, FP={seg.false_positives}, FN={seg.false_negatives}, "
    f"precision={seg.precision:.3f}, recall={seg.recall:.3f}, F1={seg.f1_score:.3f}"
)
for bin_name, m in seg.size_stratified.items():
    print(
        f"  {bin_name:<12}: TP={m.true_positives}, FP={m.false_positives}, "
        f"FN={m.false_negatives}, sensitivity={m.sensitivity:.3f}, precision={m.precision:.3f}"
    )
```

Verified output:

```text
Overall: TP=3, FP=1, FN=1, precision=0.750, recall=0.750, F1=0.750
  [0, 3) mm   : TP=1, FP=1, FN=0, sensitivity=1.000, precision=0.500
  [3, 5) mm   : TP=1, FP=0, FN=0, sensitivity=1.000, precision=1.000
  [5, 10) mm  : TP=1, FP=0, FN=0, sensitivity=1.000, precision=1.000
  [10, inf) mm: TP=0, FP=0, FN=1, sensitivity=0.000, precision=0.000
```

Overall F1 is `0.750`, and the size-stratified table immediately pinpoints *where* the errors occurred: one extra false positive in the smallest bin (`[0, 3) mm`) and one missed target in the largest bin (`[10, inf) mm`).

## Step 5 — Test `±2.0 mm` Physical Contour Sensitivity

Finally, apply spacing-aware isotropic physical dilation (`+2.0 mm`) and erosion (`-2.0 mm`) using `perturb_mask_mm`. Unlike voxel-space morphology, PyNumbra accounts for the `2.0 mm` slice spacing vs. `1.0 mm` in-plane spacing:

```python
dilated = perturb_mask_mm(ref_mask, mode="dilate", radius_mm=2.0)
eroded = perturb_mask_mm(ref_mask, mode="erode", radius_mm=2.0)

dil_morph = analyze_mask_instances(dilated.perturbed_mask)
ero_morph = analyze_mask_instances(eroded.perturbed_mask)
dil_seg = evaluate_instance_segmentation(dilated.perturbed_mask, ref_mask)
ero_seg = evaluate_instance_segmentation(eroded.perturbed_mask, ref_mask)

print(
    f"+2.0 mm dilate: {dilated.original_voxels} -> {dilated.perturbed_voxels} voxels "
    f"({dilated.volume_change_fraction:+.1%}), instances={dil_morph.instance_count}, "
    f"merged_pred={dil_seg.merged_prediction_count}, "
    f"findings={[f.code for f in dil_seg.findings]}"
)
print(
    f"-2.0 mm erode:  {eroded.original_voxels} -> {eroded.perturbed_voxels} voxels "
    f"({eroded.volume_change_fraction:+.1%}), instances={ero_morph.instance_count}, "
    f"TP={ero_seg.true_positives}, FN={ero_seg.false_negatives}, "
    f"findings={[f.code for f in eroded.findings]}"
)
```

Verified output:

```text
+2.0 mm dilate: 544 -> 1398 voxels (+157.0%), instances=1, merged_pred=1, findings=['merged_predicted_instances']
-2.0 mm erode:  544 -> 80 voxels (-85.3%), instances=1, TP=1, FN=3, findings=[]
```

Here is what the `±2.0 mm` audit reveals:

- **`+2.0 mm` dilation** bridges the gaps between neighboring targets and collapses all 4 components into **1 merged prediction**, automatically raising `merged_predicted_instances`.
- **`-2.0 mm` erosion** removes the three smaller targets completely and shrinks the largest target to its `80`-voxel interior core (`-85.3%` total volume).

To test rigid misregistration instead of margin shifts, pass `mode="shift", shift_mm=(dz_mm, dy_mm, dx_mm)` to `perturb_mask_mm`. For tiny targets where erosion can empty the entire mask, set `preserve_non_empty=True` if you want the warning finding emitted while keeping the original mask intact.

## Next Steps and Deeper Theory

- **Conceptual background (4-layer chapters):**
  - [Chapter 1: Medical Image Geometry](../concepts/01-medical-image-geometry.md)
  - [Chapter 2: RT Physics and Dosimetry](../concepts/02-rt-physics-and-dosimetry.md)
  - [Chapter 3: Segmentation Metrics](../concepts/03-segmentation-metrics.md)
- **Interactive notebooks:**
  - {doc}`/_generated/notebooks/01_dicom_ct_geometry`
  - {doc}`/_generated/notebooks/02_dicom_rt_and_dvh`
  - {doc}`/_generated/notebooks/04_slicer_interchange_and_rt_pipeline`
  - {doc}`/_generated/notebooks/07_segmentation_metrics_and_cohort_evaluation`
  - {doc}`/_generated/notebooks/14_multi_instance_cohort_and_survival_audit`
- **Visual inspection:** Open the synthetic RT phantom in [Clinician Tour: PyNumbra Studio](clinician-tour-studio.md).
