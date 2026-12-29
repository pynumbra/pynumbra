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
| **Multi-parametric MRI, PET, CBCT & DICOM SEG** | **Implemented (`ADR-0021`)** | `load_mr_series`, `load_pet_series`, `load_cbct_series`, `load_dicom_seg`, and modality-agnostic `align_rt_volume` without fabricating HU for MR or SUV for PET (`DICOM REG` remains planned) |
| **Longitudinal / 4D Imaging** | **Core Implemented (`v0.4`)** | Explicitly ordered multi-timepoint `CaseRef` graphs (`TimepointRecord`, `LongitudinalSeries`), `warp_image_dvf`, Jacobian/TRE registration QA, and QC-gated voxel deltas; full 4D DICOM ingestion/benchmarks planned |
| **Clinical Tabular & Radiomics (IBSI)** | **Implemented (`v0.3` & `ADR-0021` Core)** | Typed `FeatureTable` with training-only fit lineage, Empirical Bayes `combat_harmonize`, and pure-NumPy IBSI-aligned `extract_radiomics_features`; optional `PyRadiomics`/`XGBoost`/`SHAP` adapters and IBSI stability benchmarks remain planned |
| **Genomics & Multi-Omics** | **Implemented (`v0.3` Core)** | `MultimodalCase`, `FeatureTable`, `load_cbioportal_study_json`, `evaluate_survival`/`evaluate_competing_risks`, leak-free external survival recalibration, multi-site survival evaluation, and Vickers survival DCA (`ADR-0027`), plus `run_modality_ablation` with first-class missing modalities; multi-omic fusion architectures & benchmarks remain planned |
| **Clinical Text & Structured EHR** | **Implemented (`v0.5` Core)** | Evidence-span grounded extraction (`ClinicalDocument`, `EvidenceSpan`, `evaluate_structured_extraction`) without assuming unverified rationales prove reasoning |
| **Digital Pathology (WSI) & Physiological Time Series (EEG/ECG)** | **Future Extension** | Coordinate/time-axis adapters plugged into `core/` contracts without assuming 3D volumes |

### Model Families & Tasks

- **Implemented (`0.1.0.dev0`):** `CallableModelAdapter` (pure-Python prediction-only), optional lazy `PyTorchModelAdapter` (`[torch]`) with selective forward hooks and target gradients, optional lazy `ScikitLearnModelAdapter` (`[sklearn]`) for tabular/`FeatureTable` estimators, optional lazy `MonaiSlidingWindowAdapter` (`[monai]`) for tiled 3D segmentation, and safe thin optional `NNUNetV2Adapter` / `MonaiBundleAdapter` (`load_monai_bundle_adapter`) adapters with pre-parse config scanning, explicit `trust_bundle_code`/`allow_unsafe_pickle` opt-ins, and SHA-256 provenance (`ADR-0025`).
- **Planned:** `nnU-Net v2` native preprocessing parity benchmarks, `XGBoost`, survival adapters (`PyCox`, optional isolated `scikit-survival`), `Transformers`/LLMs, `ONNX`/remote callables, and **multi-head / multi-modal / multi-omic fusion models** supporting first-class missing modalities (no silent zero imputation).

## Detailed Milestones

### Completed & Release-Candidate Foundations (Implemented on `main`)

- **`v0.1` — Medical Imaging & RT Geometry Foundations (`0.1.0` PyPI Candidate):**
  - Core spatial contracts (`SpatialGeometry`, `GeometryTolerance`, `SpatialImage`, `AffineTransform`, `resample_image`, `DVHResult`, `CaseRef`, `Finding`, `ProcessingStep`), error hierarchy, and deterministic `CaseManifest`.
  - DICOM CT discovery, physical geometry validation, HU rescaling, `RTDOSE`/`RTSTRUCT`/`RTPLAN` loaders, NIfTI/3D Slicer interchange (`[nifti]`), TCIA/IDC manifest download (`[tcia]`), synthetic CT phantoms, SimpleITK reference parity tests, CLI (`discover`, `ct`, `rt`, `tcia`), and self-paced interactive **Notebooks 01–04**.
- **`v0.2` — Model Contracts, Introspection, Segmentation Evaluation & Attribution (Core Implemented on `main`):**
  - Leakage-free patient-grouped splits (`pynumbra.core.splits`), `ModelSpec`, capability negotiation (`CapabilityError`), `CallableModelAdapter`, and `PyTorchModelAdapter` (`[torch]`).
  - Volumetric segmentation metrics (Dice, face-area-weighted Surface Dice, HD95, ASD, volume error, empty-mask handling, spatial error maps) and patient-clustered bootstrap `CohortResult` (`pynumbra.evaluation`).
  - Domain-agnostic multi-instance 3D morphometry (`analyze_mask_instances`), size-stratified instance segmentation evaluation (`evaluate_instance_segmentation`), declarative decision-flip auditing (`audit_decision_flips`), and safe thin `nnU-Net v2`/MONAI Bundle adapters (`NNUNetV2Adapter`, `MonaiBundleAdapter`, `ADR-0025`), plus interactive **Notebook 14**.
  - Integrated Gradients with completeness convergence delta, controlled spatial occlusion with matched random controls, BALD ensemble uncertainty, ECE/Brier calibration, and AURC risk-coverage (`pynumbra.analysis`).
  - Reproducible `RunManifest` with SHA-256 `cache_key()` and `completed`/`failed`/`empty` status semantics, deterministic publication-grade `AuditReport` with honest four-state reporting-checklist provenance across TRIPOD+AI (BMJ 2024), CLAIM 2024, FUTURE-AI (BMJ 2025), and PROBAST+AI (BMJ 2025) (`pynumbra.artifacts.report`, `pynumbra report` CLI, `ADR-0028`), plus interactive **Notebooks 05–08**.
  - **Remaining for `0.2.0`:** Hardening against eclectic real-world public DICOM collections (e.g., compressed transfer syntaxes and messy RT edge cases) and `nnU-Net v2` inference parity spikes (`MonaiSlidingWindowAdapter` `[monai]` extra now implemented).

### Upcoming Planned Milestones

- **`v0.3` — Tabular, Radiomics, Genomics / Multi-Omics & Multi-Axis Fusion (Core Implemented on `main`; Optional Adapters Next):**
  - **Implemented:** Framework-independent `FeatureTable` (incl. leakage-free Empirical Bayes `combat_harmonize`) and `MultimodalCase` contracts representing clinical covariates, pure-NumPy IBSI-aligned 3D radiomics (`extract_radiomics_features`), and genomic/transcriptomic matrices (`load_cbioportal_study_json`) alongside spatial imaging — with **first-class missing modalities** (`NaN`/absent rather than silent zeros) and training-index-only leakage-free standardization; hierarchical multi-lesion patient splits (`CaseRecord.lesion_id`, `patient_stratify_labels`) and deterministic leakage-free nested CV splits (`nested_splits`, `NestedSplitPlan`, `NestedSplitFold`, `ADR-0029`); pure-NumPy statistical inference primitives (`benjamini_hochberg_fdr`, `mann_whitney_u_two_sided_pvalue`, `stratified_mann_whitney_pvalue`, `kruskal_wallis_eta_squared`, `label_stratified_site_rank_eta_squared`, `step_auprc`, `brier_score`, `paired_bootstrap_auroc_diff`, `paired_bootstrap_brier_diff`); additive statistical inference in `audit_feature_signals` and the leak-free stacked late-fusion comparator (`evaluate_stacked_late_fusion`, `StackedFusionResult`, `ADR-0029`); analytical binary classification (`evaluate_classification`: tie-aware AUROC, AUPRC, confusion/operating-point metrics), `decision_curve_analysis`, right-censored survival & competing-risks evaluation (`evaluate_survival`, `evaluate_competing_risks`), controlled `run_modality_ablation`, domain-agnostic pre-modeling cohort integrity auditing (`audit_cohort_integrity`, `ADR-0026`), ADR-0016, ADR-0021, and **Notebooks 09 & 14**.
  - **Remaining:** Optional `XGBoost`, `PyRadiomics`, and `SHAP` adapters (`ScikitLearnModelAdapter` `[sklearn]` extra now implemented), multi-head joint segmentation + classification task wrappers, and IBSI feature-stability benchmarks.
- **`v0.4` — Radiotherapy Dose Prediction & Longitudinal / Adaptive Analytics (Core Implemented on `main`; Public Benchmarks Next):**
  - **Implemented:** Spatial dose difference maps (`build_dose_difference_map`), vectorized 3D Gamma QA (`compute_gamma_index`), pure-NumPy radiobiology (`compute_bed`, `compute_eqd2`, `accumulate_eqd2_doses`, `evaluate_dose_constraints`), AAPM TG-263 ROI auditing (`audit_tg263_names`, `map_roi_names`), ROI DVH & voxelwise error contracts (`evaluate_dose_prediction`, explicit `deliverability_not_inferred` caveat), `load_openkbp_case_csv`, pseudonymous `TimepointRecord` & `LongitudinalSeries`, pull-mapping `warp_image_dvf`, deformable Jacobian folding & landmark TRE QC (`compute_displacement_jacobian`, `evaluate_registration_qc`), QC-gated `evaluate_longitudinal_change`, optional lazy `[viz]` plotting helpers, ADR-0018, ADR-0021, and **Notebook 11**.
  - **Remaining:** `OpenKBP` training recipes / public multi-timepoint adaptive RT benchmarks, `DICOM REG` loaders, and deformable wrapper spikes.
- **`v0.5` — Clinical NLP, Representation Geometry, Failure Discovery & External Validation (Core Implemented on `main`; Optional NLP Adapters Next):**
  - **Implemented:** Privacy-preserving clinical text & citation provenance (`ClinicalDocument`, `EvidenceSpan`, `ExtractedClaim`, `ExtractionRecord`, `evaluate_structured_extraction` with privacy-safe SHA-256 summaries and `reasoning_not_verified`), patient-clustered Cohen's kappa (`compute_inter_rater_agreement`), reference-fit PCA (`fit_reference_pca`), debiased linear/RBF CKA (`linear_cka`, `rbf_cka`), patient-clustered bootstrap ARI stability-checked failure discovery (`discover_failure_modes`, `adjusted_rand_index`), cross-site `evaluate_external_validation`, leak-free external survival recalibration and horizon calibration (`fit_survival_recalibrator`, `apply_survival_recalibrator`, `evaluate_horizon_survival_calibration`), multi-site survival evaluation (`evaluate_site_survival`), Vickers survival DCA (`survival_decision_curve_analysis`, `ADR-0027`), ADR-0019, ADR-0021, method card, and **Notebooks 12 & 14**.
  - **Remaining:** Optional Hugging Face `Transformers` / retrieval adapters and UMAP / external benchmark extensions.
- **`v0.6` — Deep Model Exploration & Optional Interactive Workbench ("PyNumbra Studio") (Core + `m01`–`m04` Implemented):**
  - **Implemented:** Executed computation graph tracing (`trace_executed_graph` combining live PyTorch forward hooks with non-fatal `torch.fx` check, detecting dynamic unexecuted branches, reused module `call_index`, and exporting Mermaid/JSON graphs); bounded-memory channel diagnostics & controlled channel ablation (`diagnose_layer_channels`, `run_channel_ablation` with zero/mean interventions and matched random controls); cross-checkpoint prediction/CKA comparison (`compare_model_adapters` with bounded spatial CKA subsampling); safe `weights_only=True` PyTorch checkpoint loading (`load_torch_state_dict`, `PyTorchModelAdapter.from_state_dict` with SHA-256 provenance); zero-dependency localhost **PyNumbra Studio** (`pynumbra.studio`, `StudioWorkspace`, `StudioSession`, `create_studio_server`, `pynumbra studio` CLI) with external adapter registration (`register_adapter`), live cohort evaluation (`evaluate_active_model` with `full_volume`/`cropped_patch`/`prediction_only`, unevaluated code `255`, `RunManifest` provenance, and `patient_id` clustering), DICOM `SEG` selection & multi-mask MPR switching (`reference_masks`/`mask_key`), multi-case DICOM cohort append (`append`, `patient_id`, `<case_id>:<roi>` DVH disambiguation), 3D Slicer bundle export (`export_for_slicer(..., extra_maps=...)`, `pynumbra rt export-slicer`, `SlicerExportFn`), read-only Track A/B cohort integrity audit, multi-site survival, Vickers survival DCA, and leave-site-out survival recalibration views under additive `schema_version: "2.0"` payloads (CLI `--site-col`, `--survival-horizon`), localhost-only `save-session`/`export-slicer` write endpoints with path-traversal guards & `allow_pickle=False`, ADR-0020 (+ Amendments), method card, and **Notebook 13**.
  - **Future polish:** Multi-case cohort diff views and optional 3D Slicer live link plugins while keeping `core/` free of UI dependencies (none of the above imply clinical validation).
- **`v1.0` — Stable Biomedical AI Research Framework:**
  - Stable public contracts across spatial imaging, tabular/multi-omic data, models, evaluation, and interventions; community plugin conformance suite; and end-to-end public multi-modal benchmarks.

## Scope Fallback Principle

If engineering capacity narrows, PyNumbra will prioritize a reliable, thoroughly tested Python core, NIfTI/3D Slicer viewer interchange, and validated multi-modal evaluation + perturbation controls — deferring the optional PyNumbra Studio frontend, LLM tracing, and automated failure clustering rather than compromising scientific correctness or test independence.
