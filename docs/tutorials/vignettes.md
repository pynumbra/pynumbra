# Interactive Vignettes (Jupyter Notebooks)

PyNumbra includes self-contained, synthetic-data Jupyter notebooks covering Phase 1 (Medical Imaging & Radiation Oncology Informatics) and Phase 2 (Deep Learning, Model Contracts & Introspection). Every notebook runs offline on CPU and requires no clinical or patient data.

## Available Vignettes

| Week | Notebook | What It Shows |
| --- | --- | --- |
| **1** | [`01_dicom_ct_geometry.ipynb`](../../examples/notebooks/01_dicom_ct_geometry.ipynb) | RT clinical workflow (`Simulation -> Contouring -> Planning -> QA -> Delivery`), CT/MRI/PET physics & HU calibration, raw `pydicom` inspection, shuffled-slice physical sorting, anisotropic & double-oblique LPS affines, LPS ↔ RAS conversion, SimpleITK parity, intentional failure labs, CT windowing, and `CaseManifest` export. |
| **2** | [`02_dicom_rt_and_dvh.ipynb`](../../examples/notebooks/02_dicom_rt_and_dvh.ipynb) | ICRU 50/62/83 volume concepts, interactive AAPM TG-263 naming checker, `RTDOSE` / `RTSTRUCT` / `RTPLAN` loading, XOR hole rasterization, analytical DVH metrics (`D98`, `D95`, `D50`, `D2`, HI, `V30Gy`, `V50Gy`), BED/EQD2 radiobiology bridge, and cumulative DVH curves. |
| **3** | [`03_registration_resampling_and_overlays.ipynb`](../../examples/notebooks/03_registration_resampling_and_overlays.ipynb) | Rigid/affine/deformable registration (AAPM TG-132), pull-mapping resampling with `AffineTransform` and `resample_image`, nearest-neighbor vs. trilinear interpolation guardrails on masks vs. dose, Jacobian folding checks, and `SimpleITK.Resample` parity. |
| **4** | [`04_slicer_interchange_and_rt_pipeline.ipynb`](../../examples/notebooks/04_slicer_interchange_and_rt_pipeline.ipynb) | End-to-end `align_rt_case` (coarser `RTDOSE` resampled onto the planning CT grid + rasterized `RTSTRUCT` + DVHs), `export_for_slicer` NIfTI-1 bundle + SimpleITK RAS→LPS verification, and a Phase 2 dataset-selection checklist. |
| **5** | [`05_model_contracts_splits_and_pytorch.ipynb`](../../examples/notebooks/05_model_contracts_splits_and_pytorch.ipynb) | Patient-grouped stratified splits (`group_split_cases` vs. scan-level leakage), preprocessing lineage, explicit capability negotiation (`CallableModelAdapter` vs. `PyTorchModelAdapter`, `CapabilityError`), logit/probability guardrails, and native PyTorch forward parity. |
| **6** | [`06_unet3d_activation_capture.ipynb`](../../examples/notebooks/06_unet3d_activation_capture.ipynb) | Compact `TinyUNet3D` architecture & memory math, Soft Dice + Cross-Entropy loss on a synthetic 3D OAR phantom, selective forward-hook `inspect()` with memory budgeting & hook cleanup guarantees, and target-specific ROI `input_gradient()` via `TargetSpec`. |

## How to View and Run

### 1. Prepare Optional Extras (Recommended)

From the repository root, ensure the `reference` group (for SimpleITK parity cells), `nifti` extra (for Week 4 Slicer export), and `torch` extra (for Weeks 5–6 deep learning labs) are synced:

```sh
uv sync --group reference --extra nifti --extra torch
```

*(Note: `matplotlib`, `SimpleITK`, and `torch` are optional—every notebook falls back cleanly when optional packages are not installed.)*

### 2. Launch JupyterLab Ephemerally (Without Modifying `pyproject.toml`)

`jupyterlab` and `matplotlib` are intentionally excluded from project dependencies. Launch them ephemerally with `uv run --with`:

```sh
uv run --with jupyterlab --with matplotlib jupyter lab examples/notebooks
```

### 3. Keep the Repository Clean While Experimenting

All notebooks write temporary DICOM/NIfTI files into `tempfile.TemporaryDirectory()`, so no `.dcm` or `.nii.gz` files are left behind. However, executing cells in Jupyter saves output metadata inside `.ipynb` files.

- **Option A — Run in a scratch copy:**
  ```sh
  cp -r ~/Projects/pynumbra/examples/notebooks /tmp/pynumbra_study
  cd /tmp/pynumbra_study
  uv --project ~/Projects/pynumbra run --with jupyterlab --with matplotlib jupyter lab
  ```
- **Option B — Run in place and reset outputs afterwards:**
  ```sh
  git checkout -- examples/notebooks/
  ```
- **Option C — VS Code:** Open any `.ipynb` file directly in VS Code and select `.venv/bin/python` as the kernel.

## Automated Verification

Every code cell in all six notebooks is executed automatically during CI and local test runs via [`tests/integration/test_notebooks.py`](../../tests/integration/test_notebooks.py).
