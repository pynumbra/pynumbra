# PyNumbra Documentation

[![CI](https://github.com/pynumbra/pynumbra/actions/workflows/ci.yml/badge.svg)](https://github.com/pynumbra/pynumbra/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-docs.pynumbra.org-0A7EA4?logo=readthedocs&logoColor=white)](https://docs.pynumbra.org/)
[![Version](https://img.shields.io/badge/version-0.1.0.dev0%20(pre--release)-orange)](https://github.com/pynumbra/pynumbra/blob/main/CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue)](https://github.com/pynumbra/pynumbra/blob/main/pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](https://github.com/pynumbra/pynumbra/blob/main/LICENSE)
[Licences and notices](architecture/dependency-strategy.md)

**Model-agnostic scientific software infrastructure for biomedical AI research.**

> **Research Use Only — Pre-Alpha (`0.1.0.dev0`):** PyNumbra is **not** a medical device, clinical diagnostic tool, or treatment planning system, is **not** validated for clinical use, and has **not** been published to PyPI.

## Overview

PyNumbra provides framework-independent spatial data contracts, validated multi-modality DICOM ingestion (`CT`/`MR`/`PET`/`CBCT`/`SEG`/DICOM-RT), spatial resampling, NIfTI/3D Slicer interchange, leakage-free patient-grouped, K-fold, and leave-site-out dataset splitting, capability-negotiated model adapters (`PyTorch`, `MONAI`, `scikit-learn`, thin `nnU-Net v2` and MONAI Bundle adapters), 3D segmentation and multi-instance morphometry, dose/Gamma QA, radiobiology (BED/EQD2, TG-263, IBSI-aligned 3D and multimodal radiomics), affine-preserving preprocessing, multi-omic tabular/cBioPortal/CSV contracts, classification/survival/competing-risks/DCA and external-recalibration analytics, pre-modeling cohort integrity auditing, label-conditioned signal auditing, decision-flip auditing, clinical NLP provenance auditing, attribution sanity gates, perturbation QA, uncertainty/calibration diagnostics, reproducible provenance manifests, and the zero-dependency localhost **PyNumbra Studio** research workbench.

```{toctree}
:maxdepth: 2
:caption: Getting Started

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
