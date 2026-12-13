# Changelog

All notable changes to PyNumbra will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Established repository foundation, Apache-2.0 licensing metadata, `uv` packaging (`0.1.0.dev0`), strict Pyright/Ruff configuration, and canonical `AGENTS.md` instructions.
- Implemented framework-independent core contracts: `SpatialGeometry`, `GeometryTolerance`, `SpatialImage`, `ProcessingStep`, `CaseRef`, `Finding`, `lps_to_ras_points`, and `pynumbra.errors`.
- Implemented reproducible artifact utilities: `sha256_file`, `sha256_array`, `aggregate_sha256`, `software_environment`, `CaseManifest`, and atomic `write_manifest`.
- Implemented the first vertical slice for conventional DICOM CT Image Storage: `discover_dicom_series`, physical slice ordering and affine geometry (`dicom_geometry`), `load_ct_series`, `CTSeries`, `build_case_manifest`, and deterministic `SyntheticCTSpec` phantom generation.
- Added `pynumbra` CLI (`--version`, `discover`, `ct inspect`, `ct phantom`, `tcia download`) with documented exit codes.
- Added optional `tcia` extra (`tcia-data-retriever>=0.1`, ADR-0012) and `download_tcia_manifest` so `pynumbra tcia download`, `pynumbra discover`, and `pynumbra ct inspect` can retrieve `.tcia` manifests directly (defaulting to `<manifest>_dicom` and `--accept-data-policy`).
- Added Week 2 DICOM-RT and analytical DVH support: `pynumbra.core.dvh` (`compute_dvh`, `DVHResult`), `pynumbra.imaging.rt` (`load_rtdose`, `load_rtstruct` with XOR even-odd rasterization, `load_rtplan`), `pynumbra rt` CLI subcommands (`inspect-dose`, `inspect-struct`, `inspect-plan`, `dvh`), method card (`docs/methods/dicom-rt-and-dvh.md`), and analytical + SimpleITK reference tests.
- Added Weeks 3–4 spatial resampling, transform lineage, NIfTI/3D Slicer interchange, and RT alignment pipeline (ADR-0013): `AffineTransform`, `resample_image` (enforcing nearest-neighbor for masks), optional `nifti` extra (`nibabel>=5.0`, `save_nifti`, `load_nifti`), `align_rt_case`, `export_for_slicer`, `pynumbra ct export-nifti`, SimpleITK resampling/NIfTI parity tests, and interactive Phase 1 curriculum notebooks (Weeks 1–4).
- Added Phase 2 Weeks 5–6 model contracts, patient-level splits, and introspection (ADR-0007 Accepted, ADR-0014): `pynumbra.core.splits` (`CaseRecord`, `SplitAssignment`, `group_split_cases`), `pynumbra.models` (`ModelSpec`, `ModelCapability`, `PredictionBundle`, `TargetSpec`, `ActivationSummary`, `InspectionResult`, `GradientResult`, `CallableModelAdapter`, lazy optional `torch` extra `PyTorchModelAdapter`), `CapabilityError`, method card (`docs/methods/model-contracts-and-introspection.md`), and interactive curriculum notebooks (Weeks 5–6).
- Added reproducible `RunManifest` (`pynumbra.artifacts.run_manifest`), volumetric segmentation & patient-clustered cohort evaluation (`pynumbra.evaluation`: `evaluate_segmentation`, `build_error_map`, `aggregate_cohort_metrics`, `CohortResult`), and capability-negotiated scientific analysis (`pynumbra.analysis`: `integrated_gradients`, `run_occlusion_intervention`, `predictive_entropy`, `ensemble_uncertainty`, `calibration_metrics`, `risk_coverage_curve`) with ADR-0015, method cards, SimpleITK Hausdorff parity tests, and interactive Notebooks 07–08.
- Added unit, scientific known-answer, rejection contract, integration/privacy, and SimpleITK reference-parity test suites, plus wheel verification scripts and GitHub Actions CI/release workflows.
- Added optional `sklearn` (`scikit-learn>=1.5`) and `monai` (`monai>=1.4`, `torch>=2.4`) extras with lazy-loaded adapters `ScikitLearnModelAdapter` and `MonaiSlidingWindowAdapter` (ADR-0017), contract and parity tests, CI coverage integration, and interactive **Notebook 10**.
- Added core `v0.3` multi-omic/tabular contracts, classification/survival evaluation, and modality ablation (ADR-0016): `FeatureTable` (leakage-free fit standardization with `NaN` missingness preserved), `MultimodalCase` (first-class missing modalities), `evaluate_classification` (tie-aware AUROC, AUPRC, operating-point metrics), `evaluate_survival` (Harrell's C-index, Graf IPCW Brier score), `run_modality_ablation`, method card (`docs/methods/multiomics-classification-and-survival.md`), and interactive **Notebook 09**.
- Added Architecture Decision Records (`docs/adr/`), requirements and dependency-strategy documentation (`docs/architecture/`), method documentation (`docs/methods/`), and self-paced interactive notebooks (`01`–`08`).
- Expanded documentation (`ROADMAP.md`, `docs/architecture/requirements.md`, `docs/architecture/overview.md`, `README.md`) to reflect the complete multi-modal, genomics/multi-omics, multi-axis fusion, and planned PyNumbra Studio interactive model-exploration roadmap; recorded owner IP/license clearance and HTTPS docs enforcement (`docs/project/ip-and-boundaries.md`, `docs/project/release-process.md`).
- Added reproducible local public-data validation harness (`scripts/fetch_and_validate_public_corpus.py`, `docs/architecture/public-validation-corpus.md`) covering public TCIA CT/RT/MR/SEG collections and cBioPortal TCGA clinical/genomic tables.
