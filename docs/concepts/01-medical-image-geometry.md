# 1. Medical Image Geometry

Every 3D medical volume is a physical measurement anchored in patient space, not an unpositioned stack of 2D images. This chapter builds intuition for why voxel indices alone cannot be trusted, walks through a concrete anisotropic/oblique phantom, derives the exact coordinate transforms and distance-transform math, and shows how PyNumbra enforces spatial invariants explicitly.

---

## 1. Clinical Intuition

Imagine overlaying a contour drawn on one scan onto a second scan of the same patient—or expanding a region of interest by "2 mm" to evaluate how sensitive a model is to boundary uncertainty. If software treats a 3D volume as a plain grid of cubes, four quiet failures happen routinely without raising an error:

1. **Silent left–right or anterior–posterior flips.** DICOM files record coordinates facing from the patient's right toward their **Left**, anterior toward **Posterior**, and feet toward **Superior** (LPS). Neuroimaging and viewing tools such as NIfTI and 3D Slicer display coordinates toward **Right**, **Anterior**, and **Superior** (RAS). Mixing the two silently mirrors anatomy across the midline—every array shape looks valid, yet the target sits on the wrong side of the body.
2. **Uneven "millimeter" margins on anisotropic scans.** Clinical scans rarely have cubic voxels. Slices are often several times thicker than in-plane pixels. Expanding a contour by "2 voxels" in every direction produces a thin margin inside the slice plane and an overly wide margin across slices, distorting volume changes, radiomic texture features, and contour sensitivity checks.
3. **Blurred masks and invented labels.** When a grayscale CT or dose map is shifted onto a new grid, averaging neighboring voxels gives smooth, realistic intensities. Applying that same averaging to a binary mask or multi-class segmentation destroys sharp boundaries and invents meaningless fractional values—or even phantom label classes sitting halfway between two real labels.
4. **Scrambled anatomy or warped distances from bad slice ordering.** Filenames and DICOM instance numbers do not reliably follow physical position in the scanner. Loading slices out of order, silently dropping a missing middle slice, or ignoring gantry tilt bends straight anatomy and corrupts every downstream volume and distance measurement.

When physical coordinates, units, and interpolation rules are carried explicitly with every array, these failures become impossible to commit silently.

---

## 2. Concrete Synthetic Example

Consider a synthetic anisotropic, double-oblique-ready 3D CT phantom stored in PyNumbra's canonical `("slice", "row", "column")` axis order:

- **Array shape:** `(10, 64, 64)` (`10` slices, `64` rows, `64` columns)
- **Voxel spacing:** `(2.0, 0.5, 0.5)` mm — a **4 : 1 anisotropy** between slice spacing and in-plane pixels (voxel volume `0.5 mm³` = `0.0005 cc`)
- **Orientation:** axial stack rotated `15°` counter-clockwise about the Superior–Inferior axis (`cos 15° ≈ 0.9659`, `sin 15° ≈ 0.2588`)
- **ROI:** a spherical boolean mask centered inside the volume
- **Reference world point:** `p_LPS = (-40.0, 25.0, 120.0)` mm

The table below contrasts naive array-space operations with geometry-aware operations on this phantom:

| Operation | Naive Array Assumption | Physical Error Introduced | Geometry-Aware Behavior |
| --- | --- | --- | --- |
| **Isotropic `2.0 mm` dilation** | Dilate by `2` voxels on all axes | `+1.0 mm` in-plane (**50% under-expansion**); `+4.0 mm` through-plane (**100% over-expansion**) | Physical-mm EDT (`perturb_mask_mm`) expands `+4` voxels in-plane (`2.0 mm`) and `+1` slice through-plane (`2.0 mm`) |
| **LPS vs. RAS coordinate transfer** | Pass `(-40.0, 25.0, 120.0)` mm straight into an LPS grid without flipping | Point lands `80.0 mm` L–R and `50.0 mm` A–P away (**`94.3 mm` total Euclidean shift**) | Explicit flip maps `(-40.0, 25.0, 120.0)` LPS ↔ `(+40.0, -25.0, 120.0)` RAS (`0.0 mm` error) |
| **Resample mask to shifted `1.5 mm` grid** | Trilinear interpolation | Fractional boundary values in `(0, 1)` or fabricated intermediate class labels (e.g., `1` between `0` and `2`) | Nearest-neighbor strictly enforced for masks; `"linear"` rejected loudly with `ContractViolationError` |
| **Shuffled slices / missing interior slice** | Sort by filename or `InstanceNumber` | Scrambled slice stack or compressed z-axis distances with no error | Physical sorting by normal projection; interior gap raises `GeometryError`; non-consecutive tags emit `instance_number_gaps` |

---

## 3. Mathematical & Physical Formulation

All formulas below use PyNumbra's canonical `("slice", "row", "column")` array axis order indexed as $(k, j, i)$, with world coordinates in **millimeters (mm)**.

### 3.1 DICOM Direction Cosines and Orthonormality

DICOM PS3.3 Section C.7.6.2 defines each slice plane via `ImageOrientationPatient` (`0020,0037`) containing two 3D direction cosines in LPS space:

- $\mathbf{X} \in \mathbb{R}^3$ (`IOP[0:3]`): unit vector along increasing **column** index $i$ (first row direction).
- $\mathbf{Y} \in \mathbb{R}^3$ (`IOP[3:6]`): unit vector along increasing **row** index $j$ (first column direction).

The right-handed slice normal is:

$$\mathbf{n} = \mathbf{X} \times \mathbf{Y}$$

A stack is rejected unless $|\|\mathbf{X}\|_2 - 1| \le \varepsilon_\theta$, $|\|\mathbf{Y}\|_2 - 1| \le \varepsilon_\theta$, and $|\mathbf{X}^\top \mathbf{Y}| \le \varepsilon_\theta$ (default $\varepsilon_\theta = 10^{-4}$). Vectors are validated without silent renormalization.

### 3.2 Physical Slice Sorting, Uniformity, and Collinearity

For slice $m \in \{0, \dots, N-1\}$ with `ImagePositionPatient` (`0020,0032`) vector $\mathbf{p}_m \in \mathbb{R}^3$ (mm), project onto the slice normal:

$$d_m = \mathbf{p}_m^\top \mathbf{n}$$

Sort slices stably in ascending order of $d_m$ to obtain ordered positions $\mathbf{p}_{(0)}, \dots, \mathbf{p}_{(N-1)}$ and projections $d_{(0)} < \dots < d_{(N-1)}$. Define the global mean slice step:

$$\Delta_s = \frac{d_{(N-1)} - d_{(0)}}{N - 1}$$

A valid uniform collinear stack must satisfy three checks within tolerance $\varepsilon_p$ (default $0.01\ \text{mm}$):

1. **No duplicates/overlaps:** $\min_k \bigl(d_{(k+1)} - d_{(k)}\bigr) > \varepsilon_p$.
2. **No drift or interior gaps:** $\max_k \bigl|d_{(k)} - (d_{(0)} + k \Delta_s)\bigr| \le \varepsilon_p$.
3. **Collinearity (no gantry-tilt shear):** Letting $\hat{\mathbf{n}} = \mathbf{n}/\|\mathbf{n}\|_2$ and $\boldsymbol{\delta}_k = \mathbf{p}_{(k)} - \mathbf{p}_{(0)}$, the perpendicular offset satisfies $\max_k \bigl\|\boldsymbol{\delta}_k - (\boldsymbol{\delta}_k^\top \hat{\mathbf{n}})\hat{\mathbf{n}}\bigr\|_2 \le \varepsilon_p$.

### 3.3 Homogeneous 4×4 Voxel-to-World Affine and Basis Conversions

Given row spacing $s_{\text{row}} = \texttt{PixelSpacing[0]}$ (mm), column spacing $s_{\text{col}} = \texttt{PixelSpacing[1]}$ (mm), slice step $\Delta_s$ (mm), and first sorted origin $\mathbf{p}_{(0)}$, the 4×4 affine $A \in \mathbb{R}^{4\times 4}$ maps voxel indices $[k, j, i, 1]^\top$ to LPS world coordinates $[x, y, z, 1]^\top$ (mm):

$$
\begin{bmatrix} x \\ y \\ z \\ 1 \end{bmatrix}
=
\underbrace{\begin{bmatrix}
\Delta_s n_x & s_{\text{row}} Y_x & s_{\text{col}} X_x & p_{(0),x} \\
\Delta_s n_y & s_{\text{row}} Y_y & s_{\text{col}} X_y & p_{(0),y} \\
\Delta_s n_z & s_{\text{row}} Y_z & s_{\text{col}} X_z & p_{(0),z} \\
0 & 0 & 0 & 1
\end{bmatrix}}_{A_{\text{LPS}}}
\begin{bmatrix} k \\ j \\ i \\ 1 \end{bmatrix}
$$

Key derived quantities:

- **Spacing per axis:** $s_a = \|A_{0:3,\,a}\|_2$ for $a \in \{0, 1, 2\}$ (mm).
- **Voxel volume:** $V_{\text{vox}} = |\det(A_{0:3,\,0:3})|$ mm$^3$ ($V_{\text{vox}} / 1000$ cc). Because columns are ordered $[\mathbf{n}, \mathbf{Y}, \mathbf{X}]$ with $\mathbf{n} = \mathbf{X} \times \mathbf{Y}$, $\det(A_{0:3,\,0:3}) < 0$ (left-handed in `(k, j, i)` array order).
- **Maximum obliquity:** $\theta_{\max} = \max_{a \in \{0,1,2\}} \arccos\!\bigl(\max_c |d_{ca}|\bigr)$ where $d_{ca} = A_{c,a} / s_a$ are the unit direction cosines.
- **LPS $\leftrightarrow$ RAS basis flip:** Using the self-inverse diagonal matrix $F = \operatorname{diag}(-1, -1, 1, 1)$:

$$A_{\text{RAS}} = F \, A_{\text{LPS}}, \qquad F^{-1} = F$$

- **NIfTI-1 interchange:** NIfTI-1 stores arrays in `(column, row, slice)` order with RAS world coordinates (Cox et al., 2004). Export transposes voxel axes `(2, 1, 0)` and maps the affine via:

$$A_{\text{NIfTI}} = F \, A_{\text{LPS}}[:,\, [2, 1, 0, 3]]$$

writing both `sform` and `qform` with scanner code `1`.

### 3.4 Pull-Mapping Resampling, Mask Invariant, and `FrameOfReferenceUID`

To resample a source volume ($A_{\text{src}}$) onto a target grid ($A_{\text{tgt}}$) under an invertible world transform $T$ mapping source world coordinates to target world coordinates (AAPM TG-132; Brock et al., 2017), pull-mapping computes the continuous source index for every target voxel $\mathbf{x}_{\text{tgt}} = [k, j, i, 1]^\top$:

$$\mathbf{x}_{\text{src}} = A_{\text{src}}^{-1} \, T^{-1} \, A_{\text{tgt}} \, \mathbf{x}_{\text{tgt}}$$

- **Continuous volumes (`"HU"`, `"Gy"`):** Trilinear interpolation over the 8 bracketing voxels inside $[0, s_a - 1]$. Default out-of-FOV fill values are `-1000.0` for `"HU"` and `0.0` for `"Gy"` and other continuous units.
- **Masks (`intensity_unit="mask"` or `dtype=bool`):** Strictly nearest-neighbor (`round` to integer index) to preserve the discrete label alphabet and avoid creating invalid intermediate classes.
- **Deformable warping:** Pull-mapping with a displacement field $\mathbf{u}$ (mm) samples $\bigl(k + u_0/s_0,\, j + u_1/s_1,\, i + u_2/s_2\bigr)$ and can reject non-physical folding where $\min \det(J) \le 0$.
- **Frame of reference:** DICOM PS3.3 Section C.7.4.1 requires matching `FrameOfReferenceUID` (`0020,0052`) before treating two objects (e.g., CT and `RTSTRUCT`) as spatially co-registered without explicit registration.

### 3.5 Anisotropic Physical-mm Euclidean Distance Transform (EDT)

Let $M \subset \mathbb{Z}^3$ be a binary ROI mask on a grid with physical spacing $\mathbf{s} = (s_0, s_1, s_2)$ mm. The exact spacing-weighted Euclidean distance from voxel $\mathbf{q} = (q_0, q_1, q_2)$ to a target voxel set $\Omega$ is:

$$d_{\mathbf{s}}(\mathbf{q}, \Omega) = \min_{\mathbf{p} \in \Omega} \sqrt{\sum_{a=0}^{2} s_a^2 (q_a - p_a)^2}$$

Because the squared distance decomposes additively across axes, $d_{\mathbf{s}}^2$ is computed exactly in $O(N)$ linear time using separable 1D parabolic lower-envelope minimization (Felzenszwalb & Huttenlocher, 2012) or, when SciPy is installed, `scipy.ndimage.distance_transform_edt(..., sampling=spacing)` (Maurer et al., 2003). For an isotropic physical margin $r \ge 0$ mm:

- **Physical dilation:** $M_{\text{dil}}(r) = M \cup \{\mathbf{q} : d_{\mathbf{s}}(\mathbf{q}, M) \le r\}$ (computed on the complement `~M`).
- **Physical erosion:** $M_{\text{ero}}(r) = M \cap \{\mathbf{q} : d_{\mathbf{s}}(\mathbf{q}, M^c_{\text{pad}}) > r\}$, where $M^c_{\text{pad}}$ pads all six volume boundaries with one voxel of `False` so ROIs touching a volume face erode cleanly inward rather than sticking to the border.
- **Physical translation shift:** A shift $(\Delta z, \Delta y, \Delta x)$ mm converts to continuous voxel offsets $(\Delta z/s_0,\, \Delta y/s_1,\, \Delta x/s_2)$ before trilinear shifting and thresholding at `0.5`.

### 3.6 Edge Cases

- **Fewer than 2 slices:** Slice spacing cannot be inferred from geometry alone and is rejected.
- **Missing *end* slices:** Uniform spacing checks detect missing *interior* slices, but cannot detect missing first or last slices when `InstanceNumber` is absent or truncated.
- **Gantry-tilt shear & variable spacing:** Non-collinear or mixed-spacing stacks are rejected unless resampled externally onto a uniform rectilinear grid.
- **`SliceThickness` vs. geometric spacing:** DICOM `SliceThickness` (`0018,0050`) may differ from physical `IPP` spacing (e.g., overlapping or gapped slices). Geometry always uses `IPP` spacing while emitting a warning finding.
- **Small masks under erosion or large shifts:** Erosion exceeding the ROI's physical radius or a shift leaving the volume empties the mask and emits a warning (optionally restoring the original mask when `preserve_non_empty=True`).

### 3.7 Verified Primary References

1. **NEMA DICOM Standard PS3.3** — Information Object Definitions:
   - [C.7.4.1 Frame of Reference Module](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.4.1.html) (`FrameOfReferenceUID` `0020,0052`).
   - [C.7.6.2 Image Plane Module](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html) (`PixelSpacing` `0028,0030`, `ImageOrientationPatient` `0020,0037`, `ImagePositionPatient` `0020,0032`, `SliceThickness` `0018,0050`).
   - [C.8.2 CT Image Module](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.2.html) (linear modality rescale to Hounsfield Units).
2. Cox, R. W., Ashburner, J., Breman, H., Fissell, K., Haselgrove, C., Holmes, C. J., Lancaster, J. L., Rex, D. E., Smith, S. M., Woodward, J. B., & Strother, S. C. (2004). *A (sort of) new image data format standard: NIfTI-1.* 10th Annual Meeting of the Organization for Human Brain Mapping (OHBM), Budapest (NIfTI Data Format Working Group). *(Conference abstract / technical specification.)*
3. Brock, K. K., Mutic, S., McNutt, T. R., Li, H., & Kessler, M. L. (2017). Use of image registration and fusion algorithms and techniques in radiotherapy: Report of the AAPM Radiation Therapy Committee Task Group No. 132. *Medical Physics*, 44(7), e43–e76. <https://doi.org/10.1002/mp.12256>
4. Zwanenburg, A., Vallières, M., Abdalah, M. A., Aerts, H. J. W. L., Andrearczyk, V., Apte, A., ... & Löck, S. (2020). The Image Biomarker Standardization Initiative: Standardized Quantitative Radiomics for High-Throughput Image-based Phenotyping. *Radiology*, 295(2), 328–338. <https://doi.org/10.1148/radiol.2020191145>
5. Felzenszwalb, P. F., & Huttenlocher, D. P. (2012). Distance Transforms of Sampled Functions. *Theory of Computing*, 8(19), 415–428. <https://doi.org/10.4086/toc.2012.v008a019>
6. Maurer, C. R., Qi, R., & Raghavan, V. (2003). A linear time algorithm for computing exact Euclidean distance transforms of binary images in arbitrary dimensions. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 25(2), 265–270. <https://doi.org/10.1109/TPAMI.2003.1177156>

---

## 4. How PyNumbra Enforces This

### 4.1 Verified Python API Example

```python
from pynumbra.analysis import perturb_mask_mm
from pynumbra.core import (
    AffineTransform,
    GeometryTolerance,
    lps_to_ras_points,
    resample_image,
    warp_image_dvf,
)
from pynumbra.imaging import load_ct_series, load_nifti, load_rtdose, load_rtstruct, save_nifti

# 1. Load & validate DICOM CT geometry (LPS mm, ("slice", "row", "column"))
ct = load_ct_series(
    "path/to/ct_dir", tolerance=GeometryTolerance(position_mm=0.01, orientation=1e-4)
)
geom = ct.image.geometry
print(geom.spacing, geom.origin, geom.orientation_codes, geom.max_obliquity_deg)

# 2. Explicit world/index & LPS <-> RAS conversions
world_lps = geom.index_to_world([5, 32, 32])
index_back = geom.world_to_index(world_lps)
world_ras = lps_to_ras_points([-40.0, 25.0, 120.0])  # -> [40.0, -25.0, 120.0]
geom_ras = geom.to_coordinate_system("RAS")

# 3. Rigid pull-mapping resampling (linear for continuous volumes, nearest for masks)
rigid = AffineTransform.rigid(
    translation_mm=(0.0, 0.0, 0.0),
    rotation_deg_xyz=(0.0, 0.0, 15.0),
    coordinate_system="LPS",
)
ct_rot = resample_image(ct.image, geom, interpolation="linear", transform=rigid)

# 4. DICOM-RT loading, FrameOfReferenceUID-checked rasterization & NIfTI interchange
rtstruct = load_rtstruct("path/to/rtstruct.dcm")
mask = rtstruct.rasterize("TARGET", geom, require_frame_of_reference_match=True)
rtdose = load_rtdose("path/to/rtdose.dcm")
dose_on_ct = resample_image(rtdose.image, geom, interpolation="linear")
mask_rot = resample_image(mask, geom, interpolation="nearest", transform=rigid)
save_nifti(ct.image, "ct_lps_to_nifti_ras.nii.gz", overwrite=True)
ct_roundtrip = load_nifti(
    "ct_lps_to_nifti_ras.nii.gz", intensity_unit="HU", coordinate_system="LPS"
)

# 5. Deformable pull-mapping warp with Jacobian folding guard
# warped = warp_image_dvf(ct.image, disp_field_mm, require_non_folding=True)

# 6. Spacing-aware isotropic physical-mm contour perturbation QA
dilated = perturb_mask_mm(mask, mode="dilate", radius_mm=2.0)
eroded = perturb_mask_mm(mask, mode="erode", radius_mm=2.0, preserve_non_empty=False)
shifted = perturb_mask_mm(mask, mode="shift", shift_mm=(2.0, 0.0, -1.0))
```

### 4.2 Exceptions and Structured `Finding` Diagnostics

PyNumbra separates **fatal geometric/contract failures** (raised immediately) from **non-fatal diagnostic findings** (recorded on loaded objects and manifests):

| Mechanism | Symbol / Code | Severity / Type | Trigger |
| --- | --- | --- | --- |
| Exception | `GeometryError` | Fatal | Non-orthonormal `IOP`, `< 2` slices, duplicate/overlapping positions, irregular spacing/missing interior slice, gantry-tilt shear, mixed `FrameOfReferenceUID`, Jacobian folding in `warp_image_dvf`, mismatched coordinate systems in `resample_image`, non-coplanar contours in `rasterize` |
| Exception | `ContractViolationError` | Fatal | Invalid affine shape/singularity, invalid `coordinate_system`, passing `interpolation="linear"` for a mask in `resample_image`, non-boolean/non-`"mask"` input to `perturb_mask_mm` |
| Exception | `MissingMetadataError` | Fatal | Missing required DICOM tags (`ImagePositionPatient`, `ImageOrientationPatient`, `PixelSpacing`, `FrameOfReferenceUID`, etc.) |
| Exception | `UnsupportedInputError` | Fatal | Enhanced/multiframe CT, compressed transfer syntaxes, non-HU `RescaleType`, non-`CLOSED_PLANAR` contours, non-`"GY"` `DoseUnits` |
| Finding | `orientation_not_exactly_orthonormal` | `info` | `IOP` deviates by `> 1e-6` while remaining within `GeometryTolerance.orientation` |
| Finding | `slice_thickness_differs_from_spacing` | `warning` | `SliceThickness` disagrees with geometric `IPP` slice spacing beyond `position_mm` |
| Finding | `inconsistent_slice_thickness` | `warning` | `SliceThickness` varies across slices in the series |
| Finding | `pixel_padding_present` | `warning` | Raw voxels match `PixelPaddingValue`; HU values are preserved unaltered |
| Finding | `instance_number_order_differs` | `info` | Physical normal-projection order differs from ascending `InstanceNumber` |
| Finding | `instance_number_gaps` | `warning` | Non-consecutive or duplicated `InstanceNumber` values (verify end slices) |
| Finding | `rtdose_frames_reordered` | `info` | `RTDOSE` frames were reordered to ascend along the slice normal |
| Finding | `multiple_frames_of_reference` | `warning` | `RTSTRUCT` references more than one `FrameOfReferenceUID` across ROIs |
| Finding | `empty_input_mask` | `warning` | Empty mask passed to `perturb_mask_mm` (returned unchanged) |
| Finding | `erosion_emptied_mask` | `warning` | Physical erosion emptied the ROI mask |
| Finding | `shift_emptied_mask` | `warning` | Physical translation moved the ROI outside the volume |

### 4.3 Studio Boundary & Companion Resources

In **PyNumbra Studio**, all coordinate math, resampling, and geometry validation execute exclusively in the Python engine; the browser interface only displays pre-computed orthogonal slices and surfaces structured `Finding` diagnostics without re-implementing spatial transforms in JavaScript.

- **Architecture & Method Cards:**
  - [Coordinate Conventions](../architecture/coordinate-conventions.md)
  - [DICOM CT Series Loading](../methods/dicom-ct-series-loading.md)
  - [Spatial Resampling & NIfTI Interchange](../methods/spatial-resampling-and-nifti.md)
  - [DICOM-RT Loading & Analytical DVH](../methods/dicom-rt-and-dvh.md)
- **Interactive Curriculum Notebooks:**
  - {doc}`/_generated/notebooks/01_dicom_ct_geometry`
  - {doc}`/_generated/notebooks/03_registration_resampling_and_overlays`
  - {doc}`/_generated/notebooks/04_slicer_interchange_and_rt_pipeline`
  - {doc}`/_generated/notebooks/14_multi_instance_cohort_and_survival_audit`
