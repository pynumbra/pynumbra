# Load DICOM, RT, SEG, and NIfTI Volumes

Load validated CT, `RTSTRUCT`, `RTDOSE`, binary DICOM `SEG`, and NIfTI-1
volumes into PyNumbra's canonical `("slice", "row", "column")` voxel order and
LPS millimeter coordinates, verify `FrameOfReferenceUID` and affine alignment,
and export co-registered overlays for 3D Slicer.

```{note}
For coordinate systems, LPS/RAS affine flips, and DICOM-RT geometry
fundamentals, see
[Medical Image Geometry](../../concepts/01-medical-image-geometry.md) and
[RT Physics and Dosimetry](../../concepts/02-rt-physics-and-dosimetry.md).
NIfTI export/import requires the optional extra:
`uv sync --extra nifti` (or `pip install "pynumbra[nifti]"`).
```

## 1. Load a CT Series and Round-Trip NIfTI-1

The snippet below generates a deterministic synthetic CT phantom in a temporary
directory, validates it with `load_ct_series`, saves it to `.nii.gz`, and
reloads it with an explicit `intensity_unit`.

```python
import tempfile
from pathlib import Path

import numpy as np

from pynumbra.core import CaseRef, SpatialGeometry, SpatialImage
from pynumbra.imaging import (
    SyntheticCTSpec,
    align_rt_case,
    export_for_slicer,
    load_ct_series,
    load_nifti,
    save_nifti,
    write_synthetic_ct_series,
)

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    ct_dir = tmp_path / "ct"
    write_synthetic_ct_series(
        ct_dir,
        SyntheticCTSpec(
            shape=(8, 32, 32),
            pixel_spacing=(1.5, 1.5),
            slice_spacing=2.5,
        ),
    )

    ct = load_ct_series(ct_dir)
    print("CT shape:", ct.image.geometry.shape, "unit:", ct.image.intensity_unit)
    print("CT spacing mm:", ct.image.geometry.spacing)
    print("CT has FoR UID:", ct.image.geometry.frame_of_reference_uid is not None)

    nii_path = tmp_path / "ct.nii.gz"
    save_nifti(ct.image, nii_path, overwrite=True)
    reloaded = load_nifti(nii_path, intensity_unit="HU", coordinate_system="LPS")
    assert reloaded.geometry.shape == ct.image.geometry.shape
    assert np.allclose(reloaded.geometry.affine, ct.image.geometry.affine, atol=1e-4)
    assert np.allclose(reloaded.array, ct.image.array, atol=1e-4)
    print("NIfTI round-trip OK")
```

Output:

```text
CT shape: (8, 32, 32) unit: HU
CT spacing mm: (2.5, 1.5, 1.5)
CT has FoR UID: True
NIfTI round-trip OK
```

## 2. Load `RTSTRUCT`, `RTDOSE`, and Binary DICOM `SEG`

When working with DICOM-RT and `SEG` files on disk, load each object with its
dedicated validator and align them onto the planning CT grid via
`align_rt_case`. Both `RTSTRUCT.rasterize`, `load_dicom_seg(..., reference_geometry=...)`,
and `align_rt_case` enforce matching `FrameOfReferenceUID` values and raise
`GeometryError` on mismatches.

```python
from pynumbra.imaging import (
    align_rt_case,
    load_ct_series,
    load_dicom_seg,
    load_rtdose,
    load_rtstruct,
)

ct = load_ct_series("path/to/ct_dir")
rtstruct = load_rtstruct("path/to/rtstruct.dcm")
rtdose = load_rtdose("path/to/rtdose.dcm")
seg = load_dicom_seg("path/to/seg.dcm", reference_geometry=ct.image.geometry)

aligned = align_rt_case(
    ct,
    rtstruct=rtstruct,
    rtdose=rtdose,
    dicom_seg=seg,
    bin_width_gy=0.1,
)
```

For non-CT reference volumes (MR, PET, CBCT, or a generic `SpatialImage`), use
`align_rt_volume(reference, rtstruct=..., rtdose=..., dicom_seg=...)` instead.

## 3. Check `FrameOfReferenceUID` and Export Overlays for 3D Slicer

`export_for_slicer` writes NIfTI-1 files with matching RAS `sform`/`qform`
(code 1) plus a sanitized `case.manifest.json`. Optional `extra_maps` must
match the reference image's shape, coordinate system, and affine within
`1e-4` mm.

```python
with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    ct_dir = tmp_path / "ct"
    write_synthetic_ct_series(
        ct_dir,
        SyntheticCTSpec(shape=(8, 32, 32), pixel_spacing=(1.5, 1.5), slice_spacing=2.5),
    )
    ct = load_ct_series(ct_dir)
    aligned = align_rt_case(ct)

    overlay = SpatialImage(
        array=np.zeros(ct.image.geometry.shape, dtype=np.bool_),
        geometry=ct.image.geometry,
        intensity_unit="mask",
    )
    written = export_for_slicer(
        aligned,
        tmp_path / "slicer_bundle",
        case=CaseRef(case_id="SYNTH_001"),
        extra_maps={"demo_roi": overlay},
        overwrite=True,
    )
    print("exported keys:", sorted(written.keys()))

    # Verify FrameOfReferenceUID mismatch check explicitly
    other_geom = SpatialGeometry(
        shape=ct.image.geometry.shape,
        affine=ct.image.geometry.affine,
        axes=("slice", "row", "column"),
        coordinate_system="LPS",
        frame_of_reference_uid="1.2.3.4.5.99999",
    )
    print(
        "FoR match?",
        other_geom.frame_of_reference_uid == ct.image.geometry.frame_of_reference_uid,
    )
```

Output:

```text
exported keys: ['ct', 'extra:demo_roi', 'manifest']
FoR match? False
```

## 4. Export Directly from the CLI

Use `pynumbra ct phantom` to create a synthetic DICOM series and
`pynumbra rt export-slicer` to export a NIfTI-1 bundle and manifest:

```sh
uv run --no-sync pynumbra ct phantom /tmp/pynumbra_guides_6a_check/cli_ct
uv run --no-sync pynumbra rt export-slicer \
  /tmp/pynumbra_guides_6a_check/cli_ct \
  --out /tmp/pynumbra_guides_6a_check/cli_slicer \
  --case-id SYNTH_001 \
  --overwrite \
  --json
```

Verified JSON output:

```json
{
  "case_id": "SYNTH_001",
  "dose_was_resampled": false,
  "files": {
    "ct": "ct.nii.gz",
    "manifest": "case.manifest.json"
  },
  "finding_codes": [],
  "has_dose": false,
  "has_seg": false,
  "modality": "CT",
  "n_dvhs": 0,
  "n_masks": 0,
  "shape": [24, 48, 40],
  "source_files_sha256": "35d2c6496a40aec7928e85c1b1a2e414d2fdc5f03b0fe3e4993f140e5a4db650"
}
```

Pass `--rtstruct-series`, `--rtdose-series`, or `--seg-series` (or `'none'` to
skip auto-loading) when a directory holds multiple RT/SEG series.

## Common Pitfalls

- **Omitting `intensity_unit` in `load_nifti`.** PyNumbra never guesses units
  from filenames; pass `"HU"`, `"Gy"`, or `"mask"` explicitly.
- **Loading non-binary DICOM `SEG`.** `load_dicom_seg` supports
  `SegmentationType == "BINARY"` only and raises `UnsupportedInputError` for
  fractional/probabilistic `SEG` files.
- **Relative vs. absolute `GridFrameOffsetVector` in `RTDOSE`.**
  `load_rtdose` requires `DoseUnits == "GY"` and a zero-based
  `GridFrameOffsetVector`.
- **Mixing LPS and RAS without flipping.** `save_nifti` / `load_nifti` handle
  both axis transposition `(2, 1, 0)` and `diag(-1, -1, 1, 1)` automatically.

## Related Documentation

- [DICOM CT Series Loading](../../methods/dicom-ct-series-loading.md)
- [DICOM-RT Loading & Analytical DVH](../../methods/dicom-rt-and-dvh.md)
- [Spatial Resampling & NIfTI Interchange](../../methods/spatial-resampling-and-nifti.md)
- [Extract Instances and Stress-Test Contours](segmentation-instances-and-contour-qa.md)
