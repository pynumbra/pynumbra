# Durable Requirements Specification

Distilled from the project architecture specification (`432f043ac88d81758d1df7d515ce947e`, v0.3) and integrated curriculum (`416f043ac88d80318f41ca1fe91fa23f`). This repository is the authoritative source for implementation contracts, tests, and ADRs; strategy and curriculum scheduling remain in external notes.

> **Repository mapping note:** Early design sketches used `medical-ai-workbench/src/workbench/contracts/`. This is superseded by `pynumbra/src/pynumbra/core/`. Private clinical datasets, institutional infrastructure, and personal records are excluded from public repository documentation (`docs/project/ip-and-boundaries.md`).

## Nine Research Pillars

1. **Ingest & align:** Trustworthy modality-aware data contracts with explicit spatial/temporal coordinate semantics and missing-modality tracking.
2. **Execute:** Interchangeable model adapters across frameworks with native prediction parity and explicit preprocessing lineage.
3. **Inspect:** Actual executed computation graphs, selected layer/channel activations, dead/saturated unit diagnostics, and gradients where supported.
4. **Explain:** Target-specific attribution with documented baselines, resolution/scale warnings, convergence checks, and sanity gates.
5. **Intervene:** Controlled input, modality, omic-axis, or channel perturbations compared against matched random controls.
6. **Quantify:** Task-aware metrics, patient-clustered bootstrap confidence intervals, uncertainty, calibration, and subgroup error profiles.
7. **Discover:** Combine error vectors, clinical/molecular metadata, and representation geometry (PCA/UMAP/CKA) to form testable hypotheses without overclaiming causality.
8. **Improve:** Compare candidate data, preprocessing, or checkpoint interventions on locked held-out cohorts and report null/negative results alongside gains.
9. **Reproduce:** Persist deterministic, identifier-free `CaseManifest` and `RunManifest` artifacts, SHA-256 cache keys, software environments, and limitations.

## Core Architectural Requirements

1. **Python-first, local-first, offline-capable library** fully usable via Python API and CLI without any GUI or web server.
2. **Modular dependency direction:** Dependencies point strictly inward toward `core/` (`core` ← `artifacts` ← `imaging`/`models`/`evaluation`/`analysis` ← `cli`/optional viewers/Studio), never from `core/` toward frameworks, viewers, or UI libraries.
3. **Explicit capability negotiation:** Model adapters declare supported capabilities (`ModelCapability`); operations whose assumptions or capabilities are unmet fail loudly via `CapabilityError` rather than fabricating internals or zero-substituting missing inputs.
4. **Geometry & temporal safety:** Canonical physical coordinates in mm (`("slice", "row", "column")`, DICOM LPS with explicit LPS↔RAS conversions); never infer axis semantics or orientation from array shape; validate longitudinal registration quality and chronological ordering before computing changes.
5. **Statistical & logit integrity:** Separate raw logits from calibrated probabilities; separate `predict()` vs. differentiable pre-postprocessing targets; account for sliding-window patch semantics rather than presenting stitched patch activations as global whole-volume representations; enforce patient-level and time-aware splits before fitting preprocessing transforms.
6. **Privacy by default:** Public or synthetic data only in the repository; no raw patient identifiers, dates, UIDs, or local paths in exported manifests or summaries.
7. **Lightweight core:** Minimal required runtime dependencies (`numpy`, `pydicom`); heavyweight ML, omics, radiotherapy, NLP, and visualization dependencies belong strictly in optional extras.

## Target Modality, Omics, and Model Ecosystem Scope

PyNumbra does **not** assume all biomedical data are 3D radiological images or that all models are convolutional neural networks:

### Supported & Planned Modalities

- **Implemented:** Conventional CT (`CT Image Storage`), MRI (`MR Image Storage`), PET (`PT Image Storage`), CBCT, DICOM-RT (`RTSTRUCT`, `RTDOSE`, `RTPLAN`), binary DICOM `SEG`, NIfTI-1 (`[nifti]`), public TCIA/IDC manifest downloads (`[tcia]`), cBioPortal/CSV/OpenKBP cohort parsers, clinical/tabular EHR tables (`FeatureTable`, `MultimodalCase`), IBSI-aligned 3D and multimodal radiomics (`extract_radiomics_features`, `extract_multimodal_radiomics`), multi-omic matrices via `load_cbioportal_study_json`/`load_cohort_csv`, and evidence-grounded clinical text contracts (`ClinicalDocument`, `EvidenceSpan`).
- **Planned Multimodal Expansion:**
  - DICOM `REG` registration objects, full 4D/longitudinal DICOM ingestion pipelines, and public multi-timepoint adaptive RT benchmarks.
  - Expanded radiomics/multi-omics benchmark suites (`PyRadiomics` optional adapter, IBSI stability benchmarks).
  - Future domain extensions: digital pathology whole-slide images (WSI) and physiological time series (EEG/ECG).
- **Missingness rule:** Missing sequences, assays, or modalities are explicitly marked absent or `NaN` (first-class missingness), never silently zero-filled.

### Supported & Planned Model Families

- **Implemented:** Pure-Python callables (`CallableModelAdapter`), PyTorch models (`PyTorchModelAdapter`, `[torch]`), classical tabular/omics estimators (`ScikitLearnModelAdapter`, `[sklearn]`), tiled 3D sliding-window inference (`MonaiSlidingWindowAdapter`, `[monai]`), and thin prediction-only external adapters (`NNUNetV2Adapter`, `MonaiBundleAdapter` / `load_monai_bundle_adapter`) with explicit `trust_bundle_code` / `allow_unsafe_pickle` opt-ins and SHA-256 provenance.
- **Planned:** Native `nnU-Net v2` preprocessing parity benchmarks, `XGBoost`, survival models (`PyCox`, optional GPL-isolated `scikit-survival`), Hugging Face `Transformers`/LLMs, `ONNX`/remote black-box APIs, and **multi-task / multi-head / multi-omic fusion models** with per-head named `TargetSpec` selectors.

## Deep Model Exploration & PyNumbra Studio Boundaries

To support interactive exploration of deep and multi-modal models without coupling the core library to browser code:

- **Executed vs. Static Graph:** Graph introspection must separate static architecture definitions from actual executed forward traces (`torch.fx` with runtime forward-hook fallback), track reused modules/multiple invocations cleanly, and handle control flow without inventing edges.
- **Selective Activation Capture:** Large volumetric tensors (for example, `32 × 128³ float32` ≈ `256 MiB`) must support layer/channel selection, spatial aggregation, downsampling, dead/saturated unit summaries, and channel ablation under explicit memory budgets.
- **Viewer Strategy:** File-based interchange with `3D Slicer` (`NIfTI` + `DICOM`) comes first. The local browser workspace (**PyNumbra Studio**, implemented across `v0.6` and `m01`–`m04`) uses a thin Python backend over the exact same engine and immutable `RunManifest` artifacts, with **zero scientific reimplementation in frontend JavaScript/TypeScript**.
- **Implemented Studio Panels:** Seven coordinated tabs covering workspace/loading (DICOM, sessions, presets, tabular/cBioPortal/CSV cohorts, model switching), synchronized 3-view MPR overlays with multi-mask switching and 3D Slicer export, live neural explorer (executed graph, feature maps, channel ablation, occlusion, multimodal branch probing), cohort & triage with read-only cohort integrity audit, analytics & dose/DVH (including ROC/PR, calibration, risk–coverage, Kaplan–Meier, competing risks, decision curves, multi-site survival, survival DCA, leave-site-out survival recalibration), discovery & clinical NLP, and checkpoints & provenance with live model comparison.
- **Safety Boundary:** Studio binds to `127.0.0.1` by default, supports only localhost-only `save-session`/`export-slicer` write endpoints, and never accepts HTTP or browser-triggered `torch.load`/pickle uploads.

## Product Boundaries vs. Existing Ecosystem

- **Training frameworks (`PyTorch`, `MONAI`, `nnU-Net`):** Execute and inspect trained/callable models via adapters without replacing training ecosystems.
- **Explainability libraries (`Captum`, `SHAP`):** Wrap or complement methods with explicit `TargetSpec`, baseline assumptions, matched controls, and sanity checks.
- **Medical image viewers (`3D Slicer`, `OHIF`):** Exchange aligned NIfTI/DICOM artifacts rather than reimplementing clinical viewers or viewer-side metric computation.
- **Experiment trackers (`MLflow`):** Optional external sink; core retains portable JSON/Parquet/artifact manifests.
- **Clinical AI products:** Research infrastructure only; never a medical device, diagnostic tool, or treatment planning system.

## Product-Level Acceptance Matrix (Target Evidence)

| User Journey | Alpha Target Evidence | Mature Target Evidence |
| --- | --- | --- |
| **Import & inspect a case** | Known geometry fixture, public CT/RT demo, identifier-free `CaseManifest` | Multiple modalities (MRI/PET/RT/omics), longitudinal identity, robust interchange |
| **Register & execute a model** | Native prediction parity (`Callable` / `PyTorch`) and explicit `CapabilityError` | Multiple frameworks (`nnU-Net`, `scikit-learn`, fusion) + community adapters |
| **Investigate behavior** | Selected activations, differentiable targets, IG & controlled occlusion | Executed hierarchical graph, channel ablations, checkpoint comparisons |
| **Quantify failures** | Patient-grouped splits, 3D segmentation metrics, clustered CIs, calibration | Cross-task classification/survival/dose metrics, stable subgroup discovery |
| **Reproduce a study** | Clean wheel install + deterministic `RunManifest` / `cache_key()` regeneration | External scientists reproduce cohorts without developer intervention |
| **Extend the library** | Adding a second task/modality without rewriting `core/` | Published plugin conformance suite and community adapters |
| **Interactive workflow** | Notebooks, CLI, and 3D Slicer file interchange | Optional PyNumbra Studio with identical Python engine results |

## Data Contracts Status (`0.1.0.dev0`)

| Contract | Status (`0.1.0.dev0`) | Location / Notes |
| --- | --- | --- |
| `CaseRef` / `CaseRecord` / `SplitAssignment` | **Implemented** | `pynumbra.core.identity`, `pynumbra.core.splits` (pseudonymous IDs & leakage-free splits) |
| `SpatialGeometry` / `SpatialImage` | **Implemented** | `pynumbra.core.geometry`, `pynumbra.core.image` (3D array + affine + lineage) |
| `Finding` / `GeometryTolerance` | **Implemented** | `pynumbra.core.findings`, `pynumbra.core.geometry` |
| `AffineTransform` / `resample_image` / `DVHResult` | **Implemented** | `pynumbra.core.transforms`, `pynumbra.core.resampling`, `pynumbra.core.dvh` |
| `CaseManifest` / `RunManifest` | **Implemented** | `pynumbra.artifacts.manifest`, `pynumbra.artifacts.run_manifest` (deterministic JSON + cache keys + status) |
| `ModelSpec` / `PredictionBundle` / `TargetSpec` | **Implemented** | `pynumbra.models` (`Callable`, `[torch]` PyTorch, `[sklearn]` scikit-learn, `[monai]` MONAI sliding-window) |
| `SegmentationMetrics` / `CohortResult` | **Implemented** | `pynumbra.evaluation.segmentation`, `pynumbra.evaluation.cohort` (clustered bootstrap & denominators) |
| `AnalysisRequest` / `AnalysisResult` / `AnalysisPlugin` | **Implemented** | `pynumbra.analysis` (Integrated Gradients, controlled occlusion, modality ablation, uncertainty & calibration) |
| `FeatureTable` / `MultimodalCase` | **Implemented** | `pynumbra.core.tabular` (clinical, radiomic & multi-omic tables, leakage-free standardization, first-class missingness) |
| `ClassificationMetrics` / `SurvivalMetrics` | **Implemented** | `pynumbra.evaluation.classification`, `pynumbra.evaluation.survival` (AUROC/AUPRC, Harrell C, Graf IPCW Brier) |
| `DoseEvaluationResult` / `LongitudinalSeries` | **Implemented** | `pynumbra.evaluation.dose`, `pynumbra.core.longitudinal`, `pynumbra.evaluation.longitudinal` |
| `ClinicalDocument` / `EvidenceSpan` / `ExtractionAuditResult` | **Implemented** | `pynumbra.core.text`, `pynumbra.evaluation.extraction` (provenance & severity-weighted audit) |
| `ReferencePCA` / `linear_cka` / `discover_failure_modes` / `evaluate_external_validation` | **Implemented** | `pynumbra.analysis.representation`, `pynumbra.analysis.discovery`, `pynumbra.evaluation.external` |
| `ExecutedGraph` / Channel Ablation / `CheckpointComparisonResult` / `StudioSession` | **Implemented** | `pynumbra.models.graph`, `pynumbra.analysis.channels`, `pynumbra.analysis.comparison`, `pynumbra.studio` |
| `InstanceMorphometryResult` / `InstanceSegmentationResult` / `CohortInstanceSegmentationResult` | **Implemented** | `pynumbra.core.instances`, `pynumbra.evaluation.instance_segmentation` (ADR-0025) |
| `DecisionPolicy` / `DecisionFlipAuditResult` / `CohortAuditResult` / `SignalAuditResult` | **Implemented** | `pynumbra.analysis.decision_stability`, `pynumbra.core.cohort_audit`, `pynumbra.analysis.signal_audit` (ADR-0022, ADR-0025, ADR-0026) |
| `SurvivalRecalibrator` / `SiteGeneralizationReport` / `SiteSurvivalResult` / `SurvivalDecisionCurveResult` | **Implemented** | `pynumbra.evaluation.survival`, `pynumbra.evaluation.external`, `pynumbra.evaluation.decision` (ADR-0023, ADR-0027) |
| `TabularCohort` / `load_cohort_csv` / Track A–B Studio views (`schema_version: "2.0"`) | **Implemented** | `pynumbra.imaging.datasets`, `pynumbra.studio` (ADR-0026, ADR-0027) |

## Decision Status Summary

- **Accepted / Cleared:** Python-first modular architecture; `core/` decoupled from `pydicom`/ML/UI; `("slice", "row", "column")` LPS geometry with explicit tolerances; deterministic SHA-256 `CaseManifest` and `RunManifest`; pydicom parsing + SimpleITK reference cross-validation; analytical + sanity-check scientific testing; stdlib frozen dataclasses; research-use-only scope; capability-negotiated `ModelAdapter`/`AnalysisPlugin`; optional `[tcia]`, `[nifti]`, `[torch]`, `[sklearn]`, `[monai]`, and `[viz]` extras (ADR-0012–0014, 0017, 0021); pure-NumPy multi-omic `FeatureTable`/`MultimodalCase` + classification/survival/ablation contracts (ADR-0016); multi-modality DICOM/SEG, radiobiology, radiomics, and clinical QA (ADR-0021); signal auditing, attribution sanity gates, and out-of-sample ComBat (ADR-0022); multi-site splits, TRIPOD+AI calibration/recalibration, selective abstention, and site evaluation (ADR-0023); contour perturbation QA, affine preprocessing, multimodal radiomics, and ROI attribution (ADR-0024); multi-instance morphometry, decision-flip auditing, and external segmentation adapters (ADR-0025); cohort integrity auditing (ADR-0026); external survival recalibration, multi-site survival evaluation, and survival DCA (ADR-0027); owner IP/boundaries and Apache-2.0 clearance (`docs/project/ip-and-boundaries.md`); live HTTPS docs at `https://docs.pynumbra.org/`.
- **Proposed / Future:** `TaskAdapter` multi-head registry, native `nnU-Net v2` preprocessing parity benchmarks, `XGBoost` / `PyRadiomics` / `SHAP` adapters, `DICOM REG` loaders and full 4D/longitudinal DICOM pipelines, survival framework adapters, `Transformers`/LLMs, `ONNX`/remote callables, UMAP, multi-head fusion training recipes, and WSI/EEG/ECG extensions.
- **Unresolved / Open:** Compressed DICOM pixel decoder extras policy; DCO `Signed-off-by` contribution policy (`CONTRIBUTING.md`); Python 3.11 vs. SPEC 0 support window; optional Parquet/Zarr tensor cache format.
