# PyNumbra Documentation

[![CI](https://github.com/pynumbra/pynumbra/actions/workflows/ci.yml/badge.svg)](https://github.com/pynumbra/pynumbra/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-docs.pynumbra.org-0A7EA4?logo=readthedocs&logoColor=white)](https://docs.pynumbra.org/)
[![Version](https://img.shields.io/badge/version-0.1.0-blue)](https://github.com/pynumbra/pynumbra/blob/v0.1.0/CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue)](https://github.com/pynumbra/pynumbra/blob/v0.1.0/pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](https://github.com/pynumbra/pynumbra/blob/v0.1.0/LICENSE)
[Licenses and notices](architecture/dependency-strategy.md)

**Python-first, model-agnostic, imaging-optional biomedical AI research and auditing framework.**

> **Research Use Only — Alpha (`0.1.0`):** PyNumbra is **not** a medical device, clinical diagnostic tool, or treatment planning system, and is **not** validated for clinical use.

## Overview

PyNumbra is built for **multiaxial and multimodal oncology research—with or without imaging data**. Radiation oncology and medical imaging are primary application areas, not limits of the library:

- **Clinical & Longitudinal Data:** performance status, comorbidities, prior treatments, staging, demographics, multi-site cohorts, right-censored survival, competing risks, decision curve analysis (DCA), and evidence-grounded clinical notes/NLP.
- **Genomics & Multi-Omics:** tabular and matrix contracts (`FeatureTable`, `MultimodalCase`) for whole-exome sequencing (WES) summaries, mutation profiles, transcriptomics/cBioPortal cohorts (`load_cbioportal_study_json`), and molecular subtypes—with explicit `np.nan` and missing-modality handling (no raw FASTQ/BAM variant-calling pipelines are claimed).
- **Proteomics & Assay Data:** circulating biomarkers, microarray/panel expression tables (`load_cohort_csv`), batch-affected multi-center assays harmonized strictly out of sample (`FeatureTable.combat_harmonize`, `CombatParameters.transform`), and cross-source assay-cutoff shifts audited via `audit_cohort_integrity` and `audit_feature_signals`.
- **Medical Imaging & Radiotherapy (Optional Axis):** validated multi-modality DICOM ingestion (`CT`/`MR`/`PET`/`CBCT`/`SEG`/DICOM-RT), explicit LPS/RAS spatial geometry, NIfTI/3D Slicer interchange, IBSI-aligned 3D and multimodal radiomics, multi-instance segmentation morphometry, contour perturbation QA (`perturb_mask_mm`), and dose/Gamma QA.

Every axis shares leakage-free patient-grouped, K-fold, leave-site-out, and nested dataset splitting, capability-negotiated model adapters (`CallableModelAdapter`, `PyTorchModelAdapter`, `ScikitLearnModelAdapter`, `MonaiSlidingWindowAdapter`, thin `nnU-Net v2` and MONAI Bundle adapters), reproducible SHA-256 provenance manifests, and the zero-dependency localhost **PyNumbra Studio** research workbench.

## Start Here by Role

| Role | Recommended Entry Path |
| --- | --- |
| **Clinicians & Translational Researchers** *(imaging-optional)* | Begin with [Getting Started](getting-started/index.md), run `pynumbra studio --demo` for a no-code tour, read Layers 1–2 of [Concepts](concepts/index.md), and explore {doc}`/_generated/notebooks/09_multiomics_classification_and_survival` and {doc}`/_generated/notebooks/14_multi_instance_cohort_and_survival_audit`. |
| **Imaging & Radiation Oncology Researchers** | Read [Concept Chapter 1: Medical Image Geometry](concepts/01-medical-image-geometry.md), review [Imaging & RT Guides](guides/index.md), check [Coordinate Conventions](architecture/coordinate-conventions.md), and step through Notebooks 01–04 and 11. |
| **ML & Evaluation Scientists** | Explore [How-To Guides](guides/index.md) for patient-grouped / leave-site-out splits, out-of-sample ComBat, `audit_feature_signals`, `run_modality_ablation`, calibration/abstention, attribution sanity gates, and executed-graph tracing (Notebooks 05–10, 12–13). |
| **Contributors & Maintainers** | Review [Architecture Overview](architecture/overview.md), [ADRs 0001–0031](adr/README.md), and [Development Guide](development.md) for layering rules and reference-parity verification gates. |

## Documentation Map (Diátaxis)

- [Getting Started (Tutorials)](getting-started/index.md) — zero-jargon offline walkthroughs on deterministic synthetic data.
- [How-To Guides](guides/index.md) — task-oriented recipes across multiaxial/omics data, imaging/RT, model adapters, evaluation/QA, and Studio/provenance.
- [Concepts (Educational Hub)](concepts/index.md) — progressive 4-layer chapters bridging clinical intuition, synthetic examples, math/physics, and verified PyNumbra enforcement.
- [Technical Reference](reference/index.md) — API contracts, CLI, findings catalog, and Studio schema alongside [Scientific Methods](methods/README.md) and [ADRs](adr/README.md).

```{toctree}
:maxdepth: 2
:caption: Documentation (Diátaxis)

getting-started/index
guides/index
concepts/index
reference/index
```

```{toctree}
:maxdepth: 2
:caption: Development & API

development
api
```

```{toctree}
:maxdepth: 1
:caption: Interactive Curriculum Notebooks

_generated/notebooks/01_dicom_ct_geometry
_generated/notebooks/02_dicom_rt_and_dvh
_generated/notebooks/03_registration_resampling_and_overlays
_generated/notebooks/04_slicer_interchange_and_rt_pipeline
_generated/notebooks/05_model_contracts_splits_and_pytorch
_generated/notebooks/06_unet3d_activation_capture
_generated/notebooks/07_segmentation_metrics_and_cohort_evaluation
_generated/notebooks/08_attribution_interventions_and_uncertainty
_generated/notebooks/09_multiomics_classification_and_survival
_generated/notebooks/10_optional_sklearn_and_monai_adapters
_generated/notebooks/11_dose_evaluation_and_longitudinal_qc
_generated/notebooks/12_clinical_nlp_representation_and_failure_discovery
_generated/notebooks/13_executed_graph_channel_ablation_and_studio
_generated/notebooks/14_multi_instance_cohort_and_survival_audit
```

```{toctree}
:maxdepth: 1
:caption: Scientific Methods

methods/README
methods/dicom-ct-series-loading
methods/dicom-rt-and-dvh
methods/spatial-resampling-and-nifti
methods/model-contracts-and-introspection
methods/segmentation-metrics-and-cohort-evaluation
methods/attribution-interventions-and-uncertainty
methods/multiomics-classification-and-survival
methods/signal-audit-cohort-integrity-and-decision-stability
methods/dose-prediction-and-longitudinal-qc
methods/clinical-nlp-representation-and-failure-discovery
methods/executed-graph-channel-ablation-and-studio
methods/radiobiology-multimodality-and-clinical-qa
methods/outbound-privacy-and-publication-bundles
methods/broker-ready-deidentification-and-linkage-vault
```

```{toctree}
:maxdepth: 1
:caption: Architecture & Decisions

architecture/overview
architecture/requirements
architecture/coordinate-conventions
architecture/case-manifest
architecture/dependency-strategy
architecture/provenance-conventions
architecture/public-validation-corpus
adr/README
```

```{toctree}
:maxdepth: 1
:caption: Governance, Licensing & Reports

project/ip-and-boundaries
project/private-records-checklist
project/release-process
reports/2026-12-11-foundation-pass
```
