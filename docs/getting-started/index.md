# Getting Started (Tutorials)

Step-by-step, offline-runnable walkthroughs built on deterministic synthetic data. Tutorials require no prior familiarity with PyNumbra internals and cover **both** imaging-optional multiaxial research and optional medical imaging / radiotherapy workflows.

> **Research Use Only (`0.1.0.dev0`):** PyNumbra is research software, not a clinical device or treatment planning system.

## Planned Tutorials

| Tutorial | Focus | Status |
| --- | --- | --- |
| `install-and-quickstart.md` | Install core PyNumbra vs. optional extras (`[torch]`, `[monai]`, `[sklearn]`, `[nifti]`, `[tcia]`, `[viz]`) and run a first health check. | *Planned* |
| `clinician-tour-studio.md` | No-code tour of **PyNumbra Studio** (`pynumbra studio --demo`) using synthetic presets—no imaging files required. | *Planned* |
| `first-multiaxial-survival-audit.md` | Imaging-optional workflow: load a clinical/multi-omic tabular cohort (`load_cohort_csv`), run leave-site-out survival validation, recalibrate, and inspect Vickers survival decision curves. | *Planned* |
| `first-imaging-audit.md` | Optional imaging/RT workflow: load a synthetic CT and DICOM-RT structure set, validate physical geometry, evaluate segmentation metrics, and run physical-mm contour perturbation QA. | *Planned* |

## Available Today

Until the standalone tutorials above are published, you can start immediately with:

- [Development & Local Setup](../development.md) — clone, sync optional extras with `uv`, and verify your local environment.
- [Concept Chapter 1: Medical Image Geometry](../concepts/01-medical-image-geometry.md) — 4-layer primer on voxels vs. millimeters, LPS/RAS affines, and spacing-aware masks.
- **Interactive Curriculum Notebooks** (all run offline on CPU with deterministic synthetic data):
  - {doc}`/_generated/notebooks/01_dicom_ct_geometry` — validated DICOM CT geometry, HU calibration, and `CaseManifest` export.
  - {doc}`/_generated/notebooks/09_multiomics_classification_and_survival` — imaging-optional `FeatureTable`, `MultimodalCase`, classification, right-censored survival, and modality ablation.
  - {doc}`/_generated/notebooks/13_executed_graph_channel_ablation_and_studio` — runtime graph tracing, channel ablation, and PyNumbra Studio (`pynumbra studio --demo`).
  - {doc}`/_generated/notebooks/14_multi_instance_cohort_and_survival_audit` — multi-instance morphometry, contour perturbation, cohort integrity auditing, and multi-site survival recalibration & DCA.
