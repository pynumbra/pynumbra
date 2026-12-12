# PyNumbra Examples & Interactive Vignettes

Self-contained examples and Jupyter notebooks using deterministic synthetic DICOM CT / RT data only (no patient data).

## Interactive Jupyter Vignettes

Open in VS Code, JupyterLab, or Colab (`matplotlib` is optional; notebooks fall back to ASCII/text tables if not installed):

- [`notebooks/01_dicom_ct_geometry.ipynb`](notebooks/01_dicom_ct_geometry.ipynb) — Shuffled synthetic CT loading, `("slice", "row", "column")` LPS affines, LPS ↔ RAS conversion, double-oblique coordinates, slice preview, and `CaseManifest` export.
- [`notebooks/02_dicom_rt_and_dvh.ipynb`](notebooks/02_dicom_rt_and_dvh.ipynb) — Co-registered `RTDOSE` + `RTSTRUCT` loading, XOR hole rasterization, analytical DVH verification (`D95`, `D50`, `D2`, `V30Gy`, `V50Gy`), and cumulative DVH curve.

## Standalone Python Script

- [`inspect_synthetic_ct.py`](inspect_synthetic_ct.py): writes a shuffled synthetic CT series, loads and validates its 3D Hounsfield Unit volume and LPS geometry, cross-checks a voxel coordinate by hand, converts LPS to RAS, and exports a reproducible case manifest.

Run with:

```sh
uv run python examples/inspect_synthetic_ct.py
```
