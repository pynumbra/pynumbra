# Method: DICOM-RT Loading (`RTDOSE`, `RTSTRUCT`, `RTPLAN`) and Analytical DVH

- **Core DVH module:** `pynumbra.core.dvh` (`compute_dvh`, `DVHResult`)
- **DICOM-RT module:** `pynumbra.imaging.rt` (`load_rtdose`, `load_rtstruct`, `load_rtplan`)

## Supported Subset

- **RTDOSE (`1.2.840.10008.5.1.4.1.1.481.2`):** Absolute Gray (`DoseUnits = "GY"`), positive `DoseGridScaling`, unsigned 16-bit or 32-bit multi-frame (`NumberOfFrames >= 2`), relative `GridFrameOffsetVector` starting at `0.0` with uniform slice spacing along `X x Y` (ascending or descending, reordered ascending).
- **RTSTRUCT (`1.2.840.10008.5.1.4.1.1.481.3`):** `CLOSED_PLANAR` contours rasterized onto a co-registered reference `SpatialGeometry` with matching `FrameOfReferenceUID` and co-planar slice alignment (`slice_tolerance = 0.1` slices). Multiple contours on the same slice are combined via XOR even-odd parity (DICOM PS3.3 C.8.8.6.1 hole semantics).
- **RTPLAN (`1.2.840.10008.5.1.4.1.1.481.5`):** Read-only metadata inspection (fractions, beams, metersets, prescription dose) with free-text labels excluded from sanitized summaries.

## Analytical DVH Equations

Given co-registered `dose` (`intensity_unit="Gy"`) and boolean `mask` (`intensity_unit="mask"`):

- **Voxel volume:** $V_{\text{vox}} = |\det(A_{3\times 3})| / 1000\ \text{cc}$ (`1 cc = 1000 mm^3`).
- **ROI volume:** $V_{\text{ROI}} = N_{\text{mask}} \cdot V_{\text{vox}}\ \text{cc}$.
- **$D_x$ (`dose_at_volume(x)`):** Exact linear quantile at $q = 1 - x / 100$ over the sorted active voxel doses (`D98`, `D95`, `D50`, `D2`).
- **$V_d$ (`volume_at_dose(d)`):** Fraction (or cc) of active voxels with dose $\ge d$ Gy.

## Explicit Rejections & Limitations

- Rejects `DoseUnits != "GY"` (e.g., `"RELATIVE"`), non-positive `DoseGridScaling`, non-zero initial `GridFrameOffsetVector` (legacy absolute Z mode), irregular frame offsets, mismatched `FrameOfReferenceUID` during rasterization, non-planar/oblique contours relative to the target grid, misaligned dose/mask grids in `compute_dvh`, and empty ROI masks.
- **No implicit resampling:** If RTDOSE and CT/mask grids differ in spacing or origin, explicit resampling (scheduled for Week 3) is required before computing DVHs.
- **No sub-voxel partial-volume interpolation:** Voxel-center even-odd rasterization is exact for grid-aligned structures; small structures on coarse dose grids may exhibit discretization sensitivity.
- **Research use only:** RTPLAN inspection and DVH metrics are not clinically validated for treatment planning QA or delivery.

## Validation Evidence

- Analytical DVH tests (uniform box, linear dose ramp, XOR ring hole, descending offsets): [`tests/scientific/test_rt_dvh.py`](../../tests/scientific/test_rt_dvh.py)
- Rejection contracts: [`tests/contracts/test_rt_rejections.py`](../../tests/contracts/test_rt_rejections.py)
- SimpleITK `RTDOSE` parity: [`tests/reference/test_simpleitk_parity.py`](../../tests/reference/test_simpleitk_parity.py)
