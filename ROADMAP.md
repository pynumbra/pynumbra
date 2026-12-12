# PyNumbra Roadmap

PyNumbra is developed incrementally alongside a structured biomedical AI research roadmap. Version labels below are planning milestones, not release promises; scientific correctness and test coverage take priority over schedule targets.

## Completed (Foundation Pass — `0.1.0.dev0`)

- Repository architecture, packaging (`uv_build`), Ruff/Pyright/pytest infrastructure, and CI/release workflow templates.
- Framework-independent core contracts (`SpatialGeometry`, `SpatialImage`, `CaseRef`, `Finding`, `ProcessingStep`), error hierarchy, and reproducible `CaseManifest`.
- First functional vertical slice: DICOM CT discovery, physical geometry validation, HU rescaling, synthetic CT phantom generator, SimpleITK reference parity tests, and CLI (`discover`, `ct inspect`, `ct phantom`).

## Planned Software Milestones

- **v0.1 — Medical Imaging & RT Geometry Foundations**
  - Radiotherapy DICOM support (`RTSTRUCT`, `RTDOSE`, `RTPLAN`) with known-DVH analytical verification.
  - Transform lineage, mask/contour rasterization with reference-grid matching, and NIfTI / 3D Slicer interchange.
  - Pre-release ownership/license clearance and initial PyPI `0.1.0` candidate.
- **v0.2 — Segmentation & Model Introspection**
  - `ModelSpec`, capability-negotiation contracts, and first framework adapters (PyTorch/MONAI, nnU-Net parity spike).
  - Selective activation capture, segmentation evaluation metrics (Dice, surface Dice, HD95), uncertainty maps, and initial attribution/occlusion controls with sanity checks.
- **v0.3 — Radiomics & Multimodal Outcomes**
  - Feature-table contracts, optional PyRadiomics integration, leakage checks, and survival/classification task adapters.
- **v0.4 — Dose & Longitudinal Analytics**
  - Dose prediction output contracts, DVH analytics, and longitudinal registration QC.
- **v0.5 — Clinical NLP Evidence Tracing & Cross-Task Validation**
  - Structured extraction schemas, evidence-grounding evaluation, calibration, and subgroup/external validation reports.
- **Research Alpha Target**
  - Coherent end-to-end Python core + viewer interchange + tested evaluation, attribution, and perturbation workflows.

## Scope Fallback Principle

If engineering capacity narrows, PyNumbra will prioritize a reliable, well-tested Python core, viewer file interchange, and validated segmentation/classification evaluation + perturbation controls—deferring optional web dashboards, automated failure clustering, and secondary modality adapters rather than compromising scientific validity.
