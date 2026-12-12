# Tutorial 01: DICOM CT Geometry and Hounsfield Units

> **Interactive notebook:** Prefer running code cell-by-cell? Open [`examples/notebooks/01_dicom_ct_geometry.ipynb`](../../examples/notebooks/01_dicom_ct_geometry.ipynb) in JupyterLab or VS Code.
>
> **Note for learners:** Reading this guide and the agent-generated implementation does **not** complete the Week 1 learning exercise. Complete the independent exercise at the bottom yourself and record your own calculations and viewer checks.

## 1. DICOM Study, Series, and Instance Hierarchy

DICOM organizes imaging hierarchically:
- **Patient** → **Study** (`StudyInstanceUID`, one clinical exam) → **Series** (`SeriesInstanceUID`, one acquisition/reconstruction such as a CT scan or an RTSTRUCT) → **SOP Instance** (`SOPInstanceUID`, typically one 2D axial CT slice file in conventional CT Image Storage).
- A single directory often mixes multiple series (e.g., different CT kernels, scout localizers, MR series, or RT objects). Filename order (`IM0001.dcm` or `slice_0007.dcm`) and even `InstanceNumber` are **not** reliable guarantees of physical spatial order.

## 2. CT Pixel Data, Rescale Slope/Intercept, and Hounsfield Units

CT scanners store integer samples (`int16` or `uint16`, `BitsAllocated = 16`, `MONOCHROME2`), not calibrated physical attenuation directly. To recover physical values:

$$\text{HU} = m \times \text{SV} + b$$

where $\text{SV}$ is the stored integer voxel, $m$ is `RescaleSlope` (`0028,1053`), and $b$ is `RescaleIntercept` (`0028,1052`, commonly `-1024`).

- On the Hounsfield scale, air is approximately `-1000 HU`, pure water is `0 HU`, soft tissue is roughly `+20` to `+80 HU`, and dense cortical bone is `+400` to `+1000+ HU` (Hounsfield GN, *Br J Radiol* 1973;46(552):1016–1022).
- **Important DICOM subtlety:** Under DICOM PS3.3 Section C.8.2.1, `RescaleType` (`0028,1054`) is Type 1C (*"Required if the Rescale Type is not HU"*). If `RescaleType` is present and equals something else (e.g., `MGML` for spectral iodine maps), PyNumbra rejects treating those numbers as Hounsfield Units (`UnsupportedInputError`).
- Furthermore, `RescaleSlope` and `RescaleIntercept` are slice-level attributes and can vary across slices in a series! PyNumbra reads and applies each slice's own slope and intercept in [`src/pynumbra/imaging/ct.py`](../../src/pynumbra/imaging/ct.py).

## 3. Pixel Spacing, Image Orientation, and Image Position (LPS)

Three DICOM tags in the Image Plane Module ([C.7.6.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html)) define 3D geometry in **DICOM Patient LPS** coordinates (`+x = Left`, `+y = Posterior`, `+z = Superior`, in millimeters):

1. **`PixelSpacing` (`0028,0030`) = `[row_spacing, col_spacing]`**
   - First value: spacing between centers of adjacent **rows** (downward along `j`).
   - Second value: spacing between centers of adjacent **columns** (rightward along `i`).
   - **Common bug:** Confusing `(row_spacing, col_spacing)` with `(x, y)` or `(col, row)`! On anisotropic scans, swapping these silently stretches structures.
2. **`ImageOrientationPatient` (`0020,0037`) = `[X_x, X_y, X_z, Y_x, Y_y, Y_z]`**
   - `X` (`IOP[:3]`): unit vector of increasing **column** index (`i`, left-to-right across a row).
   - `Y` (`IOP[3:6]`): unit vector of increasing **row** index (`j`, top-to-bottom down a column).
   - Notice `X` is the direction of a row, so it multiplies `col_index * col_spacing` (`PixelSpacing[1]`), while `Y` multiplies `row_index * row_spacing` (`PixelSpacing[0]`).
3. **`ImagePositionPatient` (`0020,0032`) = `[P_x, P_y, P_z]`**
   - World LPS coordinate (mm) of the center of the top-left voxel `(row=0, col=0)` of that slice.

## 4. Physical Slice Ordering and the 3D Affine Matrix

1. Compute the right-handed slice normal $\mathbf{n} = \mathbf{X} \times \mathbf{Y}$.
2. Project every slice origin onto $\mathbf{n}$: $p_k = \mathbf{IPP}_k \cdot \mathbf{n}$, and sort ascending by $p_k$ (implemented in [`src/pynumbra/imaging/dicom_geometry.py`](../../src/pynumbra/imaging/dicom_geometry.py)).
   - Never sort by `SliceLocation` (optional/vendor-dependent) or filenames, and never trust `SliceThickness` as slice spacing (slices can overlap or have inter-slice gaps!).
3. Check that consecutive projections are strictly separated, match the uniform line $p_0 + k \Delta$ within tolerance (`0.01 mm`), and have negligible perpendicular drift (catching gantry-tilt shear).
4. Assemble the `("slice", "row", "column")` voxel-to-LPS affine matrix `A`:
   $$\mathbf{p}_{\text{LPS}}(k, j, i) = \mathbf{IPP}_0 + k \Delta \mathbf{n} + j \, \text{PixelSpacing}[0] \, \mathbf{Y} + i \, \text{PixelSpacing}[1] \, \mathbf{X}$$

## 5. LPS vs. RAS and Coordinate Pitfalls

- **DICOM / SimpleITK / ITK** operate in **LPS** (`+Left, +Posterior, +Superior`).
- **3D Slicer & NIfTI/NiBabel** commonly display **RAS** (`+Right, +Anterior, +Superior`).
- Converting a physical point between LPS and RAS negates the first two components: $(x, y, z)_{\text{RAS}} = (-x, -y, z)_{\text{LPS}}$ (`lps_to_ras_points` in [`src/pynumbra/core/geometry.py`](../../src/pynumbra/core/geometry.py)).
- **Common mistakes avoided by PyNumbra:** inferring orientation from array shape, ignoring per-slice rescale tags, silently renormalizing skewed cosines, or letting SimpleITK vs. NumPy axis reversal (`(x, y, z)` vs `(z, y, x)`) transpose the affine.

## 6. Relevant Source Files and Tests

- Core geometry contract: [`src/pynumbra/core/geometry.py`](../../src/pynumbra/core/geometry.py)
- DICOM geometry & CT loader: [`src/pynumbra/imaging/dicom_geometry.py`](../../src/pynumbra/imaging/dicom_geometry.py), [`src/pynumbra/imaging/ct.py`](../../src/pynumbra/imaging/ct.py)
- Analytical & SimpleITK parity tests: [`tests/scientific/test_ct_geometry_and_rescale.py`](../../tests/scientific/test_ct_geometry_and_rescale.py), [`tests/reference/test_simpleitk_parity.py`](../../tests/reference/test_simpleitk_parity.py)

## 7. Independent Owner Exercise (Required for Week 1 Completion)

1. **Hand calculation (double-oblique voxel):**
   Given `X = (0.36, 0.48, 0.8)`, `Y = (0.8, -0.6, 0.0)`, `origin = (10, -20, 30)`, `PixelSpacing = [0.5, 0.75]`, and `slice_spacing = 2.0`:
   - Compute `n = X x Y` by hand.
   - Compute the LPS world coordinates of voxel `(k=2, j=1, i=3)` and its RAS coordinates.
   - Verify your hand calculation against `pynumbra` (`examples/inspect_synthetic_ct.py` or a Python snippet).
2. **Public CT inspection in PyNumbra and 3D Slicer:**
   - Download one public de-identified CT series (e.g., a `.tcia` manifest from The Cancer Imaging Archive) into a directory **outside** this repository.
   - If you have a `.tcia` manifest and installed the optional extra (`uv sync --extra tcia`), you can download and discover directly via PyNumbra (downloads into `<manifest>_dicom` by default, or pass `--download-dir`):
     `uv run pynumbra discover /path/to/cohort.tcia`
   - Inspect a discovered CT series with `uv run pynumbra ct inspect /path/to/cohort_dicom --recursive --manifest /tmp/ct.manifest.json`.
   - Load the same directory in **3D Slicer**, hover over a landmark voxel, and compare Slicer's displayed **RAS** coordinates against `ct.image.geometry.to_coordinate_system("RAS").index_to_world(...)`.
3. **Failure experiment (swap `PixelSpacing`):**
   - Temporarily swap `pixel_spacing[0]` and `pixel_spacing[1]` in `stack_affine` in a scratch branch/edit, run `uv run pytest`, and observe which scientific and SimpleITK parity tests catch the bug. Revert immediately afterwards.
4. **What to record in your curriculum notes:**
   - Your hand calculation steps and check against `SpatialGeometry.index_to_world`,
   - Public dataset ID, Slicer vs. PyNumbra coordinate comparison (LPS vs. RAS sign check),
   - Which tests failed when `PixelSpacing` was swapped and why,
   - Any open questions before Week 2 (`RTSTRUCT` / `RTDOSE` / `RTPLAN`).

## Authoritative References

- DICOM PS3.3 — Image Plane Module ([C.7.6.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html)) and CT Image Module ([C.8.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.2.html))
- pydicom documentation: [https://pydicom.github.io/pydicom/stable/](https://pydicom.github.io/pydicom/stable/)
- SimpleITK fundamental concepts: [https://simpleitk.readthedocs.io/en/master/fundamentalConcepts.html](https://simpleitk.readthedocs.io/en/master/fundamentalConcepts.html)
- 3D Slicer coordinate systems: [https://slicer.readthedocs.io/en/latest/user_guide/coordinate_systems.html](https://slicer.readthedocs.io/en/latest/user_guide/coordinate_systems.html)
- NiBabel coordinate systems & DICOM orientation: [coordinate_systems](https://nipy.org/nibabel/coordinate_systems.html), [dicom_orientation](https://nipy.org/nibabel/dicom/dicom_orientation.html)
- Hounsfield GN. Computerized transverse axial scanning (tomography): Part 1. Description of system. *Br J Radiol*. 1973;46(552):1016–1022.
