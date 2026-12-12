# Method: Spatial Resampling, Affine Transforms, and NIfTI / 3D Slicer Interchange

- **Core modules:** `pynumbra.core.transforms` (`AffineTransform`), `pynumbra.core.resampling` (`resample_image`)
- **Imaging modules:** `pynumbra.imaging.nifti` (`save_nifti`, `load_nifti`), `pynumbra.imaging.pipeline` (`align_rt_case`, `export_for_slicer`)

## Resampling Algorithm & Equations

Pull-mapping computes the continuous source index for every target voxel index:

$$\mathbf{x}_{\text{src}} = A_{\text{src}}^{-1} \, T^{-1} \, A_{\text{tgt}} \, \mathbf{x}_{\text{tgt}}$$

where $A_{\text{src}}$ and $A_{\text{tgt}}$ are 4×4 `("slice", "row", "column")` voxel-to-world affines (mm) in the same coordinate system, and $T$ is an optional invertible `AffineTransform` mapping source world coordinates to target world coordinates.

- **Masks (`intensity_unit="mask"` or `dtype=bool`):** Strictly nearest-neighbor (`interpolation="nearest"`). Requesting `"linear"` raises `ContractViolationError`.
- **Continuous volumes (`"HU"`, `"Gy"`):** Trilinear interpolation (`interpolation="linear"`) with exact upper-boundary bracketing (`[0, s-1]`). Default out-of-FOV `fill_value` is `-1000.0` for `"HU"` and `0.0` for `"Gy"` / other units.
- **Lineage:** Appends `ProcessingStep("spatial.resample", ...)` recording `inverse_exact: false`.

## NIfTI-1 (`(i, j, k)` RAS) ↔ PyNumbra (`(k, j, i)` LPS) Mapping

- **Export (`save_nifti`):** Transpose voxel array `(2, 1, 0)`, reverse first three affine columns `A_lps[:, [2, 1, 0, 3]]`, and flip LPS → RAS via `diag(-1, -1, 1, 1)`. Both `sform` and `qform` are set with scanner code `1`. Boolean masks export as `uint8`; continuous volumes export as `float32`. Writes are atomic (`os.replace`).
- **Import (`load_nifti`):** Requires explicit `intensity_unit` (never guessed from filename), applies the exact inverse transform back to `("slice", "row", "column")` LPS (or requested `coordinate_system`).

## Validation Evidence

- Analytical transform & resampling tests: [`tests/scientific/test_transforms_and_resampling.py`](../../tests/scientific/test_transforms_and_resampling.py)
- NIfTI double-oblique round-trip & `align_rt_case` / `export_for_slicer`: [`tests/scientific/test_nifti_and_rt_pipeline.py`](../../tests/scientific/test_nifti_and_rt_pipeline.py)
- SimpleITK parity (`SimpleITK.Resample` + `SimpleITK.ReadImage` on exported double-oblique `.nii.gz`): [`tests/reference/test_simpleitk_parity.py`](../../tests/reference/test_simpleitk_parity.py)
