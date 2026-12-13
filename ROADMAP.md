# PyNumbra Roadmap

PyNumbra is developed incrementally as an open-source, Python-first, model-agnostic biomedical AI research framework. While radiation oncology is the initial vertical, core contracts are intentionally modality- and disease-agnostic across imaging, radiomics, clinical tabular data, genomics/multi-omics, clinical text, and planned interactive model exploration.

> **Note:** Version labels below represent architectural milestones, not fixed calendar promises. Scientific correctness, independent verification, and test coverage take priority over schedule targets.

## Versioning Policy

PyNumbra follows **PEP 440** for development/pre-release labels (`0.1.0.dev0`) and **pre-1.0 Semantic Versioning** for public releases:

- **`0.1.x`** — Initial core spatial contracts, DICOM CT/RT ingestion, resampling, Slicer/NIfTI interchange, TCIA/IDC downloads, CLI, and `CaseManifest`.
- **`0.2.x` – `0.6.x`** — Minor releases introducing new scientific subsystems (segmentation/introspection/attribution, multi-omic/tabular fusion, dose & longitudinal analytics, clinical NLP evidence auditing, and deep model exploration / optional PyNumbra Studio).
- **`0.x.y`** — Patch releases for bug fixes and documentation updates without breaking public APIs inside a minor milestone.
- **`1.0.0`** — Frozen public v1 contracts backed by multi-modality/multi-omic benchmarks and a community plugin conformance suite.

See [Release Process](docs/project/release-process.md) for pre-release gates and Trusted Publishing procedures.

## Ecosystem Coverage: Implemented vs. Planned

### Data Modalities

| Modality / Source | Status (`0.1.0.dev0`) | Scope & Design Semantics |
| --- | --- | --- |
| **Volumetric CT & DICOM-RT** (`CT`, `RTSTRUCT`, `RTDOSE`, `RTPLAN`) | **Implemented** | Physical LPS/RAS geometry (mm), HU rescaling, XOR even-odd contour rasterization, analytical DVHs |
| **Interchange & Manifests** (`NIfTI-1`, `3D Slicer`, `.tcia`/IDC manifests) | **Implemented** | Lazy `nifti` & `tcia` extras, aligned export bundles, identifier-free `CaseManifest` |
| **Multi-parametric MRI, PET, CBCT & DICOM SEG/REG** | **Planned** | Modality-specific units (SUV, T1c, T2/FLAIR, ADC, DSC/rCBV), registration QC, DICOM SEG interop |
| **Longitudinal / 4D Imaging** | **Planned** | Explicitly ordered multi-timepoint `CaseRef` graphs, registration QA before voxel deltas |
| **Clinical Tabular & Radiomics (IBSI)** | **Planned (`v0.3`)** | Typed `FeatureTable` with training-only fit lineage and preprocessing leakage checks |
| **Genomics & Multi-Omics** | **Planned (`v0.3`)** | Transcriptomics, somatic mutations, copy-number alterations, methylation, radiogenomics, multi-axis fusion |
| **Clinical Text & Structured EHR** | **Implemented (`v0.5` Core)** | Evidence-span grounded extraction (`ClinicalDocument`, `EvidenceSpan`, `evaluate_structured_extraction`) without assuming unverified rationales prove reasoning |
| **Digital Pathology (WSI) & Physiological Time Series (EEG/ECG)** | **Future Extension** | Coordinate/time-axis adapters plugged into `core/` contracts without assuming 3D volumes |

### Model Families & Tasks

- **Implemented (`0.1.0.dev0`):** `CallableModelAdapter` (pure-Python prediction-only), optional lazy `PyTorchModelAdapter` (`[torch]`) with selective forward hooks and target gradients, optional lazy `ScikitLearnModelAdapter` (`[sklearn]`) for tabular/`FeatureTable` estimators, and optional lazy `MonaiSlidingWindowAdapter` (`[monai]`) for tiled 3D segmentation.
- **Planned:** `nnU-Net v2` adapters (native preprocessing parity), `XGBoost`, survival adapters (`PyCox`, optional isolated `scikit-survival`), `Transformers`/LLMs, `ONNX`/remote callables, and **multi-head / multi-modal / multi-omic fusion models** supporting first-class missing modalities (no silent zero imputation).

## Detailed Milestones

### Completed & Release-Candidate Foundations (Implemented on `main`)

- **`v0.1` — Medical Imaging & RT Geometry Foundations (`0.1.0` PyPI Candidate):**
  - Core spatial contracts (`SpatialGeometry`, `GeometryTolerance`, `SpatialImage`, `AffineTransform`, `resample_image`, `DVHResult`, `CaseRef`, `Finding`, `ProcessingStep`), error hierarchy, and deterministic `CaseManifest`.
  - DICOM CT discovery, physical geometry validation, HU rescaling, `RTDOSE`/`RTSTRUCT`/`RTPLAN` loaders, NIfTI/3D Slicer interchange (`[nifti]`), TCIA/IDC manifest download (`[tcia]`), synthetic CT phantoms, SimpleITK reference parity tests, CLI (`discover`, `ct`, `rt`, `tcia`), and self-paced interactive **Notebooks 01–04**.
- **`v0.2` — Model Contracts, Introspection, Segmentation Evaluation & Attribution (Core Implemented on `main`):**
  - Leakage-free patient-grouped splits (`pynumbra.core.splits`), `ModelSpec`, capability negotiation (`CapabilityError`), `CallableModelAdapter`, and `PyTorchModelAdapter` (`[torch]`).
  - Volumetric segmentation metrics (Dice, face-area-weighted Surface Dice, HD95, ASD, volume error, empty-mask handling, spatial error maps) and patient-clustered bootstrap `CohortResult` (`pynumbra.evaluation`).
  - Integrated Gradients with completeness convergence delta, controlled spatial occlusion with matched random controls, BALD ensemble uncertainty, ECE/Brier calibration, and AURC risk-coverage (`pynumbra.analysis`).
  - Reproducible `RunManifest` with SHA-256 `cache_key()` and `completed`/`failed`/`empty` status semantics, plus interactive **Notebooks 05–08**.
  - **Remaining for `0.2.0`:** Hardening against eclectic real-world public DICOM collections (e.g., compressed transfer syntaxes and messy RT edge cases) and `nnU-Net v2` inference parity spikes (`MonaiSlidingWindowAdapter` `[monai]` extra now implemented).

### Upcoming Planned Milestones

- **`v0.3` — Tabular, Radiomics, Genomics / Multi-Omics & Multi-Axis Fusion (Core Implemented on `main`; Optional Adapters Next):**
  - **Implemented:** Framework-independent `FeatureTable` and `MultimodalCase` contracts representing clinical covariates, radiomic features, and genomic/transcriptomic matrices alongside spatial imaging — with **first-class missing modalities** (`NaN`/absent rather than silent zeros) and training-index-only leakage-free standardization; analytical binary classification (`evaluate_classification`: tie-aware AUROC, AUPRC, confusion/operating-point metrics), right-censored survival evaluation (`evaluate_survival`: Harrell's C-index & Graf IPCW Brier score), controlled `run_modality_ablation`, ADR-0016, and **Notebook 09**.
  - **Remaining:** Optional `XGBoost`, `PyRadiomics`, and `SHAP` adapters (`ScikitLearnModelAdapter` `[sklearn]` extra now implemented), multi-head joint segmentation + classification task wrappers, and IBSI feature-stability benchmarks.
- **`v0.4` — Radiotherapy Dose Prediction & Longitudinal / Adaptive Analytics (Core Implemented on `main`; Public Benchmarks Next):**
  - **Implemented:** Spatial dose difference maps (`build_dose_difference_map`), ROI DVH & voxelwise error contracts (`evaluate_dose_prediction`, explicit `deliverability_not_inferred` caveat), pseudonymous `TimepointRecord` & `LongitudinalSeries`, deformable Jacobian folding & landmark TRE QC (`compute_displacement_jacobian`, `evaluate_registration_qc`), QC-gated `evaluate_longitudinal_change`, ADR-0018, and **Notebook 11**.
  - **Remaining:** OpenKBP / public multi-timepoint adaptive RT dataset recipes and deformable wrapper spikes.
- **`v0.5` — Clinical NLP, Representation Geometry, Failure Discovery & External Validation (Core Implemented on `main`; Optional NLP Adapters Next):**
  - **Implemented:** Privacy-preserving clinical text & citation provenance (`ClinicalDocument`, `EvidenceSpan`, `ExtractedClaim`, `ExtractionRecord`, `evaluate_structured_extraction`), reference-fit PCA (`fit_reference_pca`), debiased linear/RBF CKA (`linear_cka`, `rbf_cka`), patient-clustered bootstrap ARI stability-checked failure discovery (`discover_failure_modes`, `adjusted_rand_index`), cross-site `evaluate_external_validation`, ADR-0019, method card, and **Notebook 12**.
  - **Remaining:** Optional Hugging Face `Transformers` / retrieval adapters and UMAP / external benchmark extensions.
- **`v0.6` — Deep Model Exploration & Optional Interactive Workbench ("PyNumbra Studio"):**
  - **Executed computation graph inspection:** `torch.fx` and forward-hook trace builders that distinguish static model definition from actual executed control flow, handle reused modules, and render expandable hierarchical blocks.
  - **Deep representation & channel diagnostics:** Interactive layer/channel activation distributions, dead/saturated unit detection, and controlled channel ablations under explicit memory budgets.
  - **PyNumbra Studio (optional local research UI):** Thin backend API (`FastAPI` or equivalent) plus modular web interface strictly consuming Python engine outputs and immutable `RunManifest` artifacts — never duplicating scientific math in browser code. Planned coordinated panels:
    - Cohort browser & subgroup/error filters;
    - Synchronized axial/coronal/sagittal viewer with reference, prediction, error, uncertainty, and attribution overlays (keeping 3D Slicer interchange for specialized desktop workflows);
    - Expandable executed model graph & capability browser;
    - Named target selector + baseline vs. controlled intervention comparison;
    - Checkpoint-vs-checkpoint and multi-modality ablation comparison.
- **`v1.0` — Stable Biomedical AI Research Framework:**
  - Stable public contracts across spatial imaging, tabular/multi-omic data, models, evaluation, and interventions; community plugin conformance suite; and end-to-end public multi-modal benchmarks.

## Scope Fallback Principle

If engineering capacity narrows, PyNumbra will prioritize a reliable, thoroughly tested Python core, NIfTI/3D Slicer viewer interchange, and validated multi-modal evaluation + perturbation controls — deferring the optional PyNumbra Studio frontend, LLM tracing, and automated failure clustering rather than compromising scientific correctness or test independence.
