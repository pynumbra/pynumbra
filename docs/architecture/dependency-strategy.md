# Dependency and Open-Source Reuse Strategy

PyNumbra follows a **reuse-first, minimal-core** strategy: rely on established, permissively licensed scientific packages via optional extras rather than reinventing imaging or ML primitives, while keeping core contracts free of heavy dependencies.

## Policy Rules

- Required runtime dependencies must be Apache-2.0-compatible (MIT, BSD, Apache-2.0) and justified by an ADR.
- Copyleft packages (GPL, AGPL) must **never** be added as required dependencies; optional extras with copyleft constraints (e.g., `scikit-survival`, `pylibjpeg-libjpeg`) require explicit user opt-in and notice.
- No third-party source code may be copied into PyNumbra without verified provenance, license compatibility, and attribution.

## Current Runtime & Dev License Inventory (Verified 2026-12-11)

- **Runtime (`dependencies`):** `numpy>=2.0` (`2.4.6` on Python 3.11 / `2.5.5` on 3.12+: `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0`), `pydicom>=3.0` (`3.0.2`: MIT per installed `LICENSE`).
- **Optional extras (`[project.optional-dependencies]`):**
  - `deid`: `cryptography>=49.0` (`51.0.1`: `Apache-2.0 OR BSD-3-Clause`, lazy import in `artifacts/deid.py` for AES-256-GCM + scrypt linkage vaults, ADR-0031).
  - `monai`: `monai>=1.4` (`1.6.2`: `Apache-2.0`, requires `torch>=2.4`, lazy import in `models/monai.py`, ADR-0017).
  - `nifti`: `nibabel>=5.0` (`5.5.0`: `MIT`, pure Python, lazy import in `imaging/nifti.py`, ADR-0013).
  - `publish`: `matplotlib>=3.8` (see `viz`) and `python-docx>=1.1` (`1.2.0`: `MIT`, pulls `lxml` `6.2.1`: `BSD-3-Clause`; lazy import in `artifacts/tables.py` for metadata-stripped `.docx` tables, ADR-0030).
  - `sklearn`: `scikit-learn>=1.5` (`1.9.1` on py3.11 / `1.10.0` on py>=3.12: `BSD-3-Clause`, lazy import in `models/sklearn.py`, ADR-0017).
  - `tcia`: `tcia-data-retriever>=0.1` (`0.1.0`: `Apache-2.0`, zero Python dependencies, ~91 MB platform wheels, lazy import in `imaging/tcia.py`, ADR-0012).
  - `torch`: `torch>=2.4` (`2.15.0`: `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib`, lazy import in `models/pytorch.py`, ADR-0014).
  - `viz`: `matplotlib>=3.8` (`PSF-2.0` / Matplotlib License, lazy import in `viz/plotting.py`, ADR-0021).
- **Reference test group (`reference`):** `dcurves>=1.1.7; python_version < '3.14'` (`1.1.7`: `Apache-2.0`, binary/survival DCA parity on Python `<3.14`), `simpleitk>=2.5` (`2.5.8`: `Apache-2.0`), `nibabel>=5.0` (`5.5.0`: `MIT`), `scikit-learn>=1.5` (`1.9.1` on py3.11 / `1.10.0` on py>=3.12: `BSD-3-Clause`), `lifelines>=0.30` (`0.30.3`: `MIT`). These are test-only and never required runtime dependencies (`nibabel` and `scikit-learn` remain opt-in optional extras); GPL `scikit-survival` is not included.
- **Bundled Studio frontend assets (`THIRD_PARTY_NOTICES.md`):** The prebuilt offline UI in `src/pynumbra/studio/_static/assets/` compiles `react` (`19.3.1`, MIT), `react-dom` (`19.3.1`, MIT), `scheduler` (`0.28.0`, MIT), `lucide-react` (`0.511.0`, ISC), `clsx` (`2.1.1`, MIT), `tailwind-merge` (`3.7.3`, MIT), `class-variance-authority` (`0.7.1`, Apache-2.0), and `tailwindcss` (`4.3.5`, MIT) from `studio-ui/package.json`. Full copyright and license notices are distributed in `THIRD_PARTY_NOTICES.md` via `pyproject.toml` `license-files`.
- **Dev transitive note:** `twine` -> `keyring` -> `importlib-metadata 10.2.0` pulls `lazy-importer 0.1.0` (`Apache-2.0`, verified from PyPI and installed metadata). It is dev-only and not part of runtime distributions.

## Open-Source Candidate Assessment (2026-12-11)

| Component | Purpose | License (Verified 2026-12-11) | Latest / Status | Weight | Decision | Rationale |
| --- | --- | --- | --- | --- | --- | --- |
| **NumPy** | N-D arrays & linear algebra | `BSD-3-Clause` + permissive (PyPI) | 2.4.6 (py3.11) / 2.5.5 (py>=3.12) | Core | **Depend** | Universal scientific array substrate; note 2.5+ dropped py3.11 |
| **pydicom** | DICOM Part-10 parsing & pixels | MIT (installed `LICENSE`) | 3.0.2 | Light | **Depend** | Pure-Python standard DICOM parser with `apply_modality_lut` |
| **tcia-data-retriever** | TCIA `.tcia` manifest downloads | `Apache-2.0` (PyPI) | 0.1.0 | Heavy (~91 MB bin) | **Optional extra (`tcia`)** | Official headless Go TDR core; lazy import keeps core lightweight (ADR-0012) |
| **SimpleITK** | Reference DICOM IO & resampling | `Apache-2.0` (PyPI) | 2.5.8 | Medium-heavy | **Reference test** | Ideal independent oracle for DICOM geometry & resampling; optional later |
| **SciPy** | Spatial metrics, stats, signal | BSD (PyPI) | 1.18.1 (`>=3.12`) | Medium | **Optional accelerator (not a declared dependency)** | Lazy `scipy.ndimage` labeling/EDT in `core/instances.py` and `analysis/interventions.py` with exact pure-NumPy fallbacks; never required |
| **nibabel** | NIfTI / neuroimaging I/O | `MIT` (PyPI) | 5.5.0 | Light | **Optional extra (`nifti`)** | Clean NIfTI-1 / 3D Slicer interchange via lazy import (ADR-0013) |
| **highdicom** | DICOM SEG / SR / RT encoding | `MIT` (PyPI) | 0.29.1 | Light-med | **Optional later** | Strong candidate for DICOM SEG interoperability |
| **PyMedPhys** | RT Dose, DVH, gamma | `Apache-2.0` (PyPI) | 0.41.0 (`<3.13`) | Heavy | **Optional / Cross-check** | Useful DVH oracle; `<3.13` constraint blocks core adoption |
| **PyRadiomics** | IBSI radiomic features | `3-Clause BSD` (PyPI) | 3.1.0 | Medium-heavy | **Optional later** | Wrap in radiomics milestone; legacy build constraints |
| **PyTorch** | Tensor DL & autograd | `Apache-2.0` + BSD/MIT/BSL-1.0/ISC/Zlib (verified metadata) | 2.15.0 | Very heavy (~132 MB wheel) | **Optional extra (`torch`)** | Target of `PyTorchModelAdapter` via lazy import (`importlib`), never required in core (ADR-0014) |
| **MONAI** | Medical 3D transforms & nets | `Apache-2.0` (PyPI) | 1.6.2 | Heavy | **Optional extra (`monai`)** | Lazy sliding-window segmentation adapter (`MonaiSlidingWindowAdapter`, ADR-0017) |
| **nnU-Net v2** | Self-configuring 3D seg | `Apache-2.0` (PyPI) | 2.8.1 | Heavy | **Thin adapter implemented (ADR-0025)** | `NNUNetV2Adapter` accepts an injected predictor or opt-in `from_model_folder(allow_unsafe_pickle=True)`; native preprocessing parity benchmarks remain planned |
| **TorchIO** | 3D medical augmentations | `Apache-2.0` (PyPI) | 1.2.1 | Heavy | **Defer** | Evaluate alongside MONAI transforms later |
| **Captum** | PyTorch attribution methods | `BSD-3-Clause` (PyPI) | 0.9.0 | Heavy | **Optional later** | Wrap IG/Grad-CAM with capability checks |
| **SHAP** | Tabular/model attribution | `MIT` (PyPI) | 0.54.1 (`>=3.12`) | Medium | **Optional later** | Wrap for tabular/radiomics models |
| **Quantus** | Attribution evaluation | Unverified (`NOASSERTION` GitHub) | Active (PyPI check failed) | Medium | **Defer** | Verify license and 3D volumetric support before use |
| **scikit-learn** | Classical ML & metrics | `BSD-3-Clause` (PyPI) | 1.9.1 (py3.11) / 1.10.0 (`>=3.12`) | Medium | **Optional extra (`sklearn`)** | Lazy fitted-estimator adapter (`ScikitLearnModelAdapter`, ADR-0017) |
| **scikit-survival** | Survival models & C-index | `GPL-3.0-or-later` (PyPI) | 0.28.0 (`>=3.11`) | Medium | **Optional / Isolate** | **GPL-3.0**; never require in Apache-2.0 core |
| **Metrics Reloaded** | Reference segmentation metrics | `Apache-2.0` (GitHub) | Active (2026-07) | Light | **Evaluate** | Strong reference for segmentation/classification metrics |
| **3D Slicer / SlicerRT** | Desktop 3D/RT viewer | Slicer BSD-like (`NOASSERTION`); SlicerRT `MIT` (GitHub) | Active | External app | **Integrate (files)** | Primary desktop viewer via NIfTI/DICOM interchange |
| **OHIF / Cornerstone3D** | Web DICOM viewer | `MIT` (GitHub) | Active | External JS | **Defer** | Re-evaluate only after Python core & contracts stabilize |
| **Netron** | Static model graph viewer | `MIT` (GitHub) | Active | External app | **Reference** | Design inspiration only; do not embed |
| **FiftyOne** | Dataset/failure curation | `Apache-2.0` (PyPI) | 1.22.1 | Heavy | **Defer** | Compare against simple Parquet/manifest stores later |
| **MLflow** | Experiment tracking | Apache-2.0 (PyPI classifier) | 3.18.1 | Heavy | **Optional later** | Optional sink; core uses plain JSON manifests |
| **Zarr** | Chunked N-D storage | `MIT` (PyPI) | 3.4.2 (`>=3.12`) | Light-med | **Optional later** | Candidate for large activation/volume caches |
| **Pydantic** | Schema validation | `MIT` (PyPI) | 2.14.4 | Light | **Defer (ADR-0011)** | Stdlib frozen dataclasses suffice for v0.1 |
| **pylibjpeg / openjpeg / gdcm** | Compressed DICOM pixels | `pylibjpeg` MIT; `openjpeg` MIT; `python-gdcm` Apache-2.0; **`pylibjpeg-libjpeg` GPLv3** | Active | Light | **Optional later** | Exclude GPL `pylibjpeg-libjpeg` from default extras |
| **dcm2niix / Plastimatch** | CLI DICOM/RT converters | `dcm2niix` BSD (`NOASSERTION`); `plastimatch` BSD-like (`null`, 2021) | External CLI | External bin | **Defer** | Reference comparison only; Plastimatch less active |
