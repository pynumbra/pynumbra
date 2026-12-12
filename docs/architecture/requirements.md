# Durable Requirements Specification

Distilled from the project architecture specification (`432f043ac88d81758d1df7d515ce947e`, updated v0.3 on 2026-12-12) and integrated curriculum (`416f043ac88d80318f41ca1fe91fa23f`). This repository is the authoritative source for implementation contracts, tests, and ADRs; strategy and curriculum scheduling remain in external notes.

> **Repository mapping note:** Early design sketches used `medical-ai-workbench/src/workbench/contracts/`. This is superseded by `pynumbra/src/pynumbra/core/`. Disease-specific clinical research concepts, personal career details, and publication plans are intentionally excluded from public repository documentation.

## Core Architectural Requirements

1. **Python-first, local-first, offline-capable library** usable without any GUI or web server.
2. **Research Pillars:** Connect data ingestion & alignment → framework-agnostic model execution → selective internal inspection → target-specific attribution → controlled interventions with random/matched controls → task-aware cohort quantification → failure discovery & hypothesis-driven improvement → deterministic manifests.
3. **Modular separation** between core contracts (`core`), modality adapters (`imaging`), model adapters (`models`), evaluation & cohort metrics (`evaluation`), capability-negotiated analysis plugins (`analysis`), provenance artifacts (`artifacts`), and thin CLI/viewer presentation layers (`cli`). Dependencies point strictly inward toward `core`.
4. **Explicit capability negotiation:** Model adapters declare actual supported capabilities; operations whose assumptions or capabilities are unmet fail loudly via `CapabilityError` rather than fabricating internals.
5. **Geometry safety:** Canonical physical coordinates in mm (DICOM LPS with explicit RAS conversions), never inferring orientation from array shape, and failing loudly on mixed/unsupported geometry.
6. **Privacy by default:** Public/synthetic data only in the repository; no raw patient identifiers, dates, UIDs, or local paths in exported manifests or summaries.
7. **Lightweight core:** Minimal required dependencies (`numpy`, `pydicom`); heavyweight ML, radiotherapy, and visualization tools remain optional extras.

## Product Boundaries vs. Existing Ecosystem

- **Training frameworks (`PyTorch`, `MONAI`, `nnU-Net`):** Execute and inspect trained/callable models via adapters without replacing training ecosystems.
- **Explainability libraries (`Captum`, `SHAP`):** Wrap or complement methods with explicit `TargetSpec`, baseline assumptions, and sanity checks.
- **Medical image viewers (`3D Slicer`, `OHIF`):** Exchange aligned NIfTI/DICOM artifacts rather than reimplementing clinical viewers or viewer-side metric computation.
- **Clinical AI products:** Research infrastructure only; never a medical device, diagnostic tool, or treatment planning system.

## Data Contracts Status

| Contract | Status (`0.1.0.dev0`) | Location / Notes |
| --- | --- | --- |
| `CaseRef` / `CaseRecord` / `SplitAssignment` | **Implemented** | `pynumbra.core.identity`, `pynumbra.core.splits` (pseudonymous IDs & leakage-free splits) |
| `SpatialGeometry` / `SpatialImage` | **Implemented** | `pynumbra.core.geometry`, `pynumbra.core.image` (3D array + affine + lineage) |
| `Finding` / `GeometryTolerance` | **Implemented** | `pynumbra.core.findings`, `pynumbra.core.geometry` |
| `AffineTransform` / `resample_image` / `DVHResult` | **Implemented** | `pynumbra.core.transforms`, `pynumbra.core.resampling`, `pynumbra.core.dvh` |
| `CaseManifest` / `RunManifest` | **Implemented** | `pynumbra.artifacts.manifest`, `pynumbra.artifacts.run_manifest` (deterministic JSON + cache keys + run status) |
| `ModelSpec` / `PredictionBundle` / `TargetSpec` | **Implemented** | `pynumbra.models.contracts` (`CallableModelAdapter` & lazy `PyTorchModelAdapter`) |
| `SegmentationMetrics` / `CohortResult` | **Implemented** | `pynumbra.evaluation.segmentation`, `pynumbra.evaluation.cohort` (clustered bootstrap & denominators) |
| `AnalysisRequest` / `AnalysisResult` / `AnalysisPlugin` | **Implemented** | `pynumbra.analysis` (Integrated Gradients, controlled occlusion, uncertainty & calibration) |

## Decision Status Summary

- **Accepted:** Python-first modular architecture; `core/` decoupled from `pydicom`/ML/UI; `("slice", "row", "column")` LPS geometry with explicit tolerances; deterministic SHA-256 `CaseManifest` and `RunManifest`; pydicom parsing + SimpleITK reference cross-validation; analytical + sanity-check scientific testing; stdlib frozen dataclasses for contracts; research-use-only scope; capability-negotiated `ModelAdapter` / `AnalysisPlugin` contracts; optional `[tcia]`, `[nifti]`, and `[torch]` extras.
- **Proposed / Future:** Explicit `TaskAdapter` multi-head registry, nnU-Net v2 / scikit-learn adapters, radiomics feature-table contracts, survival & dose-prediction extensions, optional content-addressed Zarr/Parquet caches, and optional future dashboard UI.
- **Unresolved / Open:** Formal IP/ownership and institutional boundary clearance (`docs/project/ip-and-boundaries.md`); DCO policy (`CONTRIBUTING.md`); Python 3.11 vs SPEC 0 support window; compressed DICOM decoder extras.
