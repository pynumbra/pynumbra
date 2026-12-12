# Method: Validated DICOM CT Series Loading

- **Module:** `pynumbra.imaging.ct` (`load_ct_series`, `build_case_manifest`)
- **Geometry helpers:** `pynumbra.imaging.dicom_geometry`, `pynumbra.imaging.dicom_discovery`

## Supported Subset

- Conventional single-frame **CT Image Storage** (`SOPClassUID = 1.2.840.10008.5.1.4.1.1.2`), `Modality = "CT"`, Part-10 files.
- `SamplesPerPixel = 1`, `PhotometricInterpretation = "MONOCHROME2"`, `BitsAllocated = 16`, `PixelRepresentation in {0, 1}`.
- Uncompressed little-endian transfer syntaxes (`1.2.840.10008.1.2`, `1.2.840.10008.1.2.1`, `1.2.840.10008.1.2.1.99`) and `RLE Lossless` (`1.2.840.10008.1.2.5`).
- Linear modality rescale to Hounsfield Units (`RescaleType` absent or `"HU"`, nonzero `RescaleSlope`, finite `RescaleIntercept`, no `ModalityLUTSequence`).
- Uniformly spaced, collinear stacks of `>= 2` slices with consistent `Rows`, `Columns`, `PixelSpacing`, `ImageOrientationPatient`, and `FrameOfReferenceUID`.

## Algorithm & Equations

1. **Discovery & selection:** Scan headers (`stop_before_pixels=True`, `force=False`). Refuse loading if any unreadable file is present (to prevent silently dropping end slices). Auto-select if exactly one CT Image Storage series exists; otherwise require `--series` / `series`.
2. **Orientation & normal:** Extract `X = IOP[:3]` (row direction, increasing column `i`) and `Y = IOP[3:6]` (column direction, increasing row `j`). Verify `|norm(X)-1|`, `|norm(Y)-1|`, and `|X . Y| <= tolerance.orientation`. Compute slice normal `n = X x Y` without silently renormalizing `X` or `Y`.
3. **Physical ordering & spacing:** Sort slices stably by ascending projection `p_k = IPP_k . n`. Reject consecutive spacing `<= tolerance.position_mm` (duplicate/overlapping positions). Compute mean spacing `Delta = (p_{N-1} - p_0) / (N - 1)` and check all slices against `p_0 + k * Delta` (preventing cumulative drift) and perpendicular collinearity relative to `n_hat` within `tolerance.position_mm`.
4. **Affine construction (`("slice", "row", "column")`, LPS mm):** `A[:, :3] = [Delta * n, PixelSpacing[0] * Y, PixelSpacing[1] * X]`, `A[:3, 3] = IPP_sorted[0]`.
5. **Rescaling:** Per slice `k` in sorted order, decode raw 16-bit pixels and compute `HU = raw.astype(float64) * slope_k + intercept_k`, storing the result in a preallocated `float32` array (exact for 16-bit integer inputs scaled by standard slopes while halving RAM vs. `float64`: e.g., a 512x512x300 CT is ~300 MiB in `float32`).

## Tolerances & Rationale

- `GeometryTolerance(position_mm=0.01, orientation=1e-4)`: `0.01 mm` exceeds standard DICOM `DS` decimal string rounding while remaining well below clinical CT slice thickness (`~0.5–5.0 mm`); `1e-4` catches skewed/non-orthonormal cosines while tolerating 4–6 decimal `DS` serialization.

## Explicit Rejections vs. Informational Findings

- **Rejected (`GeometryError`, `MissingMetadataError`, `UnsupportedInputError`, `InputError`, `SeriesSelectionError`):** `<2` slices, duplicate positions (4D/multiphase), irregular spacing/missing interior slice, gantry-tilt shear, inconsistent `IOP`/`PixelSpacing`/`Rows`/`Columns`/`FrameOfReferenceUID`, Enhanced/multiframe CT, compressed JPEG/JPEG2000 syntaxes, non-HU `RescaleType` (per DICOM PS3.3 C.8.2.1, Type 1C required when units are not HU), duplicate `SOPInstanceUID`, unreadable files.
- **Non-fatal `Finding`s:** `slice_thickness_differs_from_spacing`, `inconsistent_slice_thickness`, `pixel_padding_present` (padding count recorded; HU values left unaltered), `instance_number_order_differs`, `instance_number_gaps` (advisory check since geometry alone cannot detect missing end slices), `orientation_not_exactly_orthonormal` (`> 1e-6` within tolerance). `PatientPosition` is recorded only; `IPP`/`IOP` already define patient-space orientation.

## Limitations

- Cannot detect missing *end* slices from geometry alone when `InstanceNumber` is absent or also truncated.
- Gantry-tilt scans, variable-slice-spacing CTs (e.g., mixed axial slabs), Enhanced CT, and compressed transfer syntaxes are not supported in `0.1.0.dev0`.

## Validation Evidence & References

- Analytical geometry & rescale tests: [`tests/scientific/test_ct_geometry_and_rescale.py`](../../tests/scientific/test_ct_geometry_and_rescale.py)
- Contract rejection tests: [`tests/contracts/test_ct_rejections.py`](../../tests/contracts/test_ct_rejections.py)
- Reference parity against `SimpleITK.ImageSeriesReader`: [`tests/reference/test_simpleitk_parity.py`](../../tests/reference/test_simpleitk_parity.py)
- DICOM PS3.3 Image Plane Module ([C.7.6.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html)) and CT Image Module ([C.8.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.2.html)).
