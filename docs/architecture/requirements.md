# Durable Requirements Specification

Distilled from the project architecture specification (`432f043ac88d81758d1df7d515ce947e`) and integrated curriculum (`416f043ac88d80318f41ca1fe91fa23f`) fetched on 2026-12-11. This repository is the authoritative source for implementation contracts, tests, and ADRs; strategy and curriculum scheduling remain in external notes.

> **Repository mapping note:** Early design sketches used `medical-ai-workbench/src/workbench/contracts/`. This is superseded by `pynumbra/src/pynumbra/core/`. Disease-specific clinical research concepts, personal career details, and publication plans are intentionally excluded from public repository documentation.

## Core Architectural Requirements

1. **Python-first, local-first, offline-capable library** usable without any GUI or web server.
2. **Modular separation** between core contracts, modality adapters, model adapters, task semantics, scientific analysis plugins, evaluation, artifact provenance, and thin CLI/viewer presentation layers.
3. **Explicit capability negotiation** when model/task adapters are introduced: scientific operations fail loudly when required assumptions or capabilities are unmet.
4. **Geometry safety:** Canonical physical coordinates in mm (DICOM LPS with explicit RAS conversions), never inferring orientation from array shape, and failing loudly on mixed/unsupported inputs.
5. **Privacy by default:** Public/synthetic data only in the repository; no raw patient identifiers, dates, UIDs, or local paths in exported manifests or summaries.
6. **Lightweight core:** Minimal required dependencies (`numpy`, `pydicom`); heavyweight ML, radiotherapy, and visualization tools remain optional extras.

## Data Contracts Status

| Contract | Status (`0.1.0.dev0`) | Location / Notes |
| --- | --- | --- |
| `CaseRef` | **Implemented** | `pynumbra.core.identity` (pseudonymous case, timepoint, lesion IDs) |
| `SpatialGeometry` / `SpatialImage` | **Implemented** | `pynumbra.core.geometry`, `pynumbra.core.image` (3D array + affine + lineage) |
| `Finding` / `GeometryTolerance` | **Implemented** | `pynumbra.core.findings`, `pynumbra.core.geometry` |
| `CaseManifest` | **Implemented** | `pynumbra.artifacts.manifest` (deterministic, schema-versioned JSON) |
| `Label` / `Target` | Deferred | Planned for RT/segmentation milestones |
| `ModelSpec` / `PredictionBundle` | Deferred | Planned for model-adapter milestone |
| `AnalysisRequest` / `AnalysisResult` | Deferred | Planned for introspection/attribution milestone |
| `RunManifest` / `CohortResult` | Deferred | Planned for evaluation milestone |

## Decision Status Summary

- **Accepted:** Python-first modular architecture; `core/` decoupled from `pydicom`/ML/UI; `("slice", "row", "column")` LPS geometry with explicit tolerances; deterministic SHA-256 manifests; pydicom parsing + custom geometry cross-validated against SimpleITK; analytical + reference scientific testing; stdlib frozen dataclasses for contracts; research-use-only scope.
- **Proposed:** Capability-negotiated `ModelAdapter` / `TaskAdapter` / `AnalysisPlugin` interfaces; content-addressed derived artifact store; 3D Slicer file-based interchange first.
- **Unresolved / Open:** Formal IP/ownership and institutional boundary clearance (`docs/project/ip-and-boundaries.md`); DCO policy (`CONTRIBUTING.md`); Python 3.11 vs SPEC 0 support window; NIfTI export conventions; compressed DICOM decoder extras.
