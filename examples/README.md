# PyNumbra Examples & Interactive Curriculum Notebooks

Self-contained examples and Jupyter notebooks using deterministic synthetic DICOM CT / RT data only (no patient data). Every notebook runs offline on CPU.

## Interactive Curriculum Notebooks

| Notebook | File | What It Shows |
| --- | --- | --- |
| **01** | [`notebooks/01_dicom_ct_geometry.ipynb`](notebooks/01_dicom_ct_geometry.ipynb) | RT clinical workflow (`Simulation -> Contouring -> Planning -> QA -> Delivery`), CT/MRI/PET physics & HU calibration, raw `pydicom` inspection, shuffled-slice physical sorting, anisotropic & double-oblique LPS affines, LPS ↔ RAS conversion, SimpleITK parity, intentional failure labs, CT windowing, and `CaseManifest` export. |
| **02** | [`notebooks/02_dicom_rt_and_dvh.ipynb`](notebooks/02_dicom_rt_and_dvh.ipynb) | ICRU 50/62/83 volume concepts, interactive AAPM TG-263 naming checker, `RTDOSE` / `RTSTRUCT` / `RTPLAN` loading, XOR hole rasterization, analytical DVH metrics (`D98`, `D95`, `D50`, `D2`, HI, `V30Gy`, `V50Gy`), BED/EQD2 radiobiology bridge, and cumulative DVH curves. |
| **03** | [`notebooks/03_registration_resampling_and_overlays.ipynb`](notebooks/03_registration_resampling_and_overlays.ipynb) | Rigid/affine/deformable registration (AAPM TG-132), pull-mapping resampling with `AffineTransform` and `resample_image`, nearest-neighbor vs. trilinear interpolation guardrails on masks vs. dose, Jacobian folding checks, and `SimpleITK.Resample` parity. |
| **04** | [`notebooks/04_slicer_interchange_and_rt_pipeline.ipynb`](notebooks/04_slicer_interchange_and_rt_pipeline.ipynb) | End-to-end `align_rt_case` (coarser `RTDOSE` resampled onto the planning CT grid + rasterized `RTSTRUCT` + DVHs), `export_for_slicer` NIfTI-1 bundle + SimpleITK RAS→LPS verification, and a dataset-selection checklist. |
| **05** | [`notebooks/05_model_contracts_splits_and_pytorch.ipynb`](notebooks/05_model_contracts_splits_and_pytorch.ipynb) | Patient-grouped stratified splits (`group_split_cases` vs. scan-level leakage), preprocessing lineage, explicit capability negotiation (`CallableModelAdapter` vs. `PyTorchModelAdapter`, `CapabilityError`), logit/probability guardrails, and native PyTorch forward parity. |
| **06** | [`notebooks/06_unet3d_activation_capture.ipynb`](notebooks/06_unet3d_activation_capture.ipynb) | Compact `TinyUNet3D` architecture & memory math, Soft Dice + Cross-Entropy loss on a synthetic 3D OAR phantom, selective forward-hook `inspect()` with memory budgeting & hook cleanup guarantees, and target-specific ROI `input_gradient()` via `TargetSpec`. |
| **07** | [`notebooks/07_segmentation_metrics_and_cohort_evaluation.ipynb`](notebooks/07_segmentation_metrics_and_cohort_evaluation.ipynb) | 3D Volumetric Dice vs. physical-area-weighted Surface Dice (mm) vs. HD95, empty-mask handling, spatial TP/FP/FN error maps (`build_error_map`), SimpleITK Hausdorff cross-validation, patient-clustered bootstrap CIs (`aggregate_cohort_metrics`), and worst-case ranking. |
| **08** | [`notebooks/08_attribution_interventions_and_uncertainty.ipynb`](notebooks/08_attribution_interventions_and_uncertainty.ipynb) | Capability-negotiated `integrated_gradients` with completeness checks, Adebayo parameter-randomization sanity check, `run_occlusion_intervention` with matched random controls, BALD ensemble uncertainty & calibration/risk-coverage curves, and `RunManifest` provenance. |
| **09** | [`notebooks/09_multiomics_classification_and_survival.ipynb`](notebooks/09_multiomics_classification_and_survival.ipynb) | Leakage-free `FeatureTable` standardization with explicit `NaN` missingness, `MultimodalCase` construction, right-censored Harrell's C-index & Graf IPCW Brier evaluation (`evaluate_survival`), binary classification (`evaluate_classification`), and controlled `run_modality_ablation`. |
| **10** | [`notebooks/10_optional_sklearn_and_monai_adapters.ipynb`](notebooks/10_optional_sklearn_and_monai_adapters.ipynb) | Optional lazy adapters (`[sklearn]` `ScikitLearnModelAdapter` with strict feature ordering & `MultimodalCase` integration; `[monai]` `MonaiSlidingWindowAdapter` with Gaussian tiled 3D inference and sliding-window capability honesty). |
| **11** | [`notebooks/11_dose_evaluation_and_longitudinal_qc.ipynb`](notebooks/11_dose_evaluation_and_longitudinal_qc.ipynb) | Grid-locked 3D dose difference maps & DVH endpoint errors (`evaluate_dose_prediction`), deformation Jacobian determinants (`compute_displacement_jacobian`), landmark/ROI registration QC (`evaluate_registration_qc`), and QC-gated `evaluate_longitudinal_change`. |
| **12** | [`notebooks/12_clinical_nlp_representation_and_failure_discovery.ipynb`](notebooks/12_clinical_nlp_representation_and_failure_discovery.ipynb) | Evidence-span grounded clinical NLP provenance (`ClinicalDocument`, `EvidenceSpan`, `evaluate_structured_extraction`), reference-fit PCA (`fit_reference_pca`), debiased `linear_cka` / `rbf_cka`, bootstrap-ARI `discover_failure_modes`, and `evaluate_external_validation`. |
| **13** | [`notebooks/13_executed_graph_channel_ablation_and_studio.ipynb`](notebooks/13_executed_graph_channel_ablation_and_studio.ipynb) | Executed computation graph tracing (`trace_executed_graph` vs. static definition, unexecuted branches & reused modules), `diagnose_layer_channels` (dead & saturated units), `run_channel_ablation` with matched random controls, `compare_model_adapters`, and offline **PyNumbra Studio** (`StudioSession`, `pynumbra studio --demo`). |
| **14** | [`notebooks/14_multi_instance_cohort_and_survival_audit.ipynb`](notebooks/14_multi_instance_cohort_and_survival_audit.ipynb) | Multi-instance 3D morphometry & size-stratified instance evaluation (`analyze_mask_instances`, `perturb_mask_mm`, `evaluate_instance_segmentation`, ADR-0025), declarative decision-flip & uncertainty abstention audit (`audit_decision_flips`), pre-modeling cohort/metadata/label integrity audit (`audit_cohort_integrity`, ADR-0026), and external survival recalibration, patient-clustered multi-site survival evaluation & Vickers survival DCA (`fit_survival_recalibrator`, `evaluate_site_survival`, `survival_decision_curve_analysis`, ADR-0027). |

## Standalone Python Script

- [`inspect_synthetic_ct.py`](inspect_synthetic_ct.py): writes a shuffled synthetic CT series, loads and validates its 3D Hounsfield Unit volume and LPS geometry, cross-checks a voxel coordinate by hand, converts LPS to RAS, and exports a reproducible case manifest.

```sh
uv run python examples/inspect_synthetic_ct.py
```

## How to View and Run Notebooks

### 1. Prepare Optional Extras & Real Public Data (Recommended)

From the repository root, ensure the `reference` group (for SimpleITK parity cells), `nifti` extra (for Notebook 04 Slicer export), and optional ML/plotting/retrieval extras (`torch`, `sklearn`, `monai`, `tcia`, `viz`) are synced:

```sh
uv sync --group reference --extra nifti --extra torch --extra sklearn --extra monai --extra tcia --extra viz
```

To unlock real public TCIA CT / RTSTRUCT / RTDOSE volumes and cBioPortal TCGA HNSC multi-omics inside the notebooks, you can optionally populate the gitignored local cache:

```sh
uv run python scripts/fetch_and_validate_public_corpus.py
```

*(Note: `matplotlib`, `SimpleITK`, `torch`, `scikit-learn`, `monai`, and `data/public_validation/` are all optional—every notebook includes conceptual diagrams, interactive 3D slice scrollers when `matplotlib` is present, and automatic realistic synthetic fallbacks when offline.)*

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

Every code cell in all fourteen notebooks is executed automatically during CI and local test runs via [`tests/integration/test_notebooks.py`](../tests/integration/test_notebooks.py).
