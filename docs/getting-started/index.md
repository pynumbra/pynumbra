# Getting Started (Tutorials)

Step-by-step, offline-runnable walkthroughs built on deterministic synthetic data. Tutorials require no prior familiarity with PyNumbra internals and cover **both** imaging-optional multiaxial research and optional medical imaging / radiotherapy workflows.

> **Research Use Only (`0.1.0.dev0`):** PyNumbra is research software, not a clinical device or treatment planning system.

## Tutorials

| Tutorial | Focus | Status |
| --- | --- | --- |
| [Install and Quickstart](install-and-quickstart.md) | Install core PyNumbra vs. optional extras (`[torch]`, `[monai]`, `[sklearn]`, `[nifti]`, `[tcia]`, `[viz]`) and run a 2-minute verification check. | **Live** |
| [Clinician Tour: PyNumbra Studio](clinician-tour-studio.md) | No-code, offline-first tour of **PyNumbra Studio** (`pynumbra studio --demo`) using built-in synthetic presets and optional tabular mode. | **Live** |
| [First Multiaxial Survival Audit](first-multiaxial-survival-audit.md) | Imaging-optional workflow: build a clinical/genomics/proteomics table (`FeatureTable`), audit cohort integrity, run leave-site-out survival recalibration, and inspect Vickers survival decision curves. | **Live** |
| [First Imaging & Segmentation Audit](first-imaging-audit.md) | Optional imaging/RT workflow: generate a synthetic anisotropic CT phantom, inspect `SpatialGeometry`, evaluate size-stratified mask instances, and test `±2.0 mm` contour sensitivity. | **Live** |

```{toctree}
:maxdepth: 1
:caption: Tutorials

install-and-quickstart
clinician-tour-studio
first-multiaxial-survival-audit
first-imaging-audit
```

## Companion Resources

- [Development & Local Setup](../development.md) — clone, sync test/reference groups with `uv`, and run local checks.
- [Concepts (Educational Hub)](../concepts/index.md) — 4-layer primers covering geometry, RT physics, segmentation metrics, multiaxial omics, calibration, survival analysis, interpretability, and clinical NLP.
- **Interactive Curriculum Notebooks** (all run offline on CPU with deterministic synthetic data):
  - {doc}`/_generated/notebooks/01_dicom_ct_geometry` — validated DICOM CT geometry, HU calibration, and `CaseManifest` export.
  - {doc}`/_generated/notebooks/09_multiomics_classification_and_survival` — imaging-optional `FeatureTable`, `MultimodalCase`, classification, right-censored survival, and modality ablation.
  - {doc}`/_generated/notebooks/13_executed_graph_channel_ablation_and_studio` — runtime graph tracing, channel ablation, and PyNumbra Studio (`pynumbra studio --demo`).
  - {doc}`/_generated/notebooks/14_multi_instance_cohort_and_survival_audit` — multi-instance morphometry, contour perturbation, cohort integrity auditing, and multi-site survival recalibration & DCA.
