# PyNumbra Examples & Interactive Vignettes

Self-contained examples and Jupyter notebooks using deterministic synthetic DICOM CT / RT data only (no patient data).

## Interactive Curriculum Notebooks (Phase 1)

Open in VS Code, JupyterLab, or Colab (`matplotlib` and `SimpleITK` are optional; notebooks fall back cleanly to ASCII/text tables if unavailable):

- [`notebooks/01_dicom_ct_geometry.ipynb`](notebooks/01_dicom_ct_geometry.ipynb) — **Week 1:** RT clinical workflow, CT/MRI/PET physics & HU calibration, raw `pydicom` tags, shuffled CT loading, `("slice", "row", "column")` LPS affines, LPS ↔ RAS conversion, SimpleITK parity, failure experiments, CT windowing, and `CaseManifest` export (with textbook & ESTRO/AAPM reading roadmap).
- [`notebooks/02_dicom_rt_and_dvh.ipynb`](notebooks/02_dicom_rt_and_dvh.ipynb) — **Week 2:** ICRU 50/62/83 volumes, AAPM TG-263 nomenclature checker, `RTDOSE` / `RTSTRUCT` / `RTPLAN` loading, XOR hole rasterization, analytical DVH metrics (`D98`, `D95`, `D50`, `D2`, HI, `V30Gy`), BED/EQD2 radiobiology bridge, and safety rejections.
- [`notebooks/03_registration_resampling_and_overlays.ipynb`](notebooks/03_registration_resampling_and_overlays.ipynb) — **Week 3:** Rigid/affine/deformable registration (AAPM TG-132), `AffineTransform`, `resample_image` pull-mapping & interpolation guardrails, Jacobian folding checks, and SimpleITK resampling parity.
- [`notebooks/04_slicer_interchange_and_rt_pipeline.ipynb`](notebooks/04_slicer_interchange_and_rt_pipeline.ipynb) — **Week 4:** End-to-end `align_rt_case` (coarser `RTDOSE` resampled to CT grid + rasterized `RTSTRUCT` + DVHs), `export_for_slicer` NIfTI-1 bundle + SimpleITK RAS→LPS verification, and Phase 2 dataset-selection checklist.

## Standalone Python Script

- [`inspect_synthetic_ct.py`](inspect_synthetic_ct.py): writes a shuffled synthetic CT series, loads and validates its 3D Hounsfield Unit volume and LPS geometry, cross-checks a voxel coordinate by hand, converts LPS to RAS, and exports a reproducible case manifest.

Run with:

```sh
uv run python examples/inspect_synthetic_ct.py
```
