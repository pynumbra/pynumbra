# Concepts (Educational Hub)

Progressive-disclosure chapters designed to build shared intuition across clinicians, medical physicists, translational multi-omics researchers, and biomedical ML scientists.

## How Every Chapter Is Structured

Every chapter in this hub follows a consistent **4-Layer Concept Template**:

1. **Clinical Intuition** — plain language, zero equations: what problem this solves and what breaks silently if it is ignored.
2. **Concrete Synthetic Example** — a compact worked table or domain-agnostic failure case comparing naive vs. geometry- or statistics-aware handling.
3. **Mathematical & Physical Formulation** — exact LaTeX equations, units, coordinate conventions, edge cases, and verified primary citations.
4. **How PyNumbra Enforces This** — verified API calls, structured `Finding` codes and exceptions, Studio boundary notes, and links to Method Cards and Notebooks.

## Reading Paths by Background

- **Clinicians & Oncology Investigators (imaging-optional start):** Read Layers 1–2 of Chapters **04**, **05**, **06**, and **08** first; add Chapters **01–03** when your study includes CT/MRI/RT imaging.
- **Medical Physicists & Imaging Scientists:** Read Chapters **01 → 02 → 03 → 05 → 07**, using Layer 3 as a formal reference.
- **Translational & Multi-Omics Researchers (imaging-optional core):** Read Chapters **04 → 05 → 06 → 08 → 07** covering clinical covariates, WES/mutation profiles, proteomics/circulating biomarkers, ComBat harmonization, and shortcut auditing.
- **ML & Evaluation Scientists:** Read Chapters **04 → 05 → 06 → 07**, then **01** and **03** for volumetric imaging pipelines.

## Chapter Catalog

| # | Chapter | Status | Available Companion Docs |
| --- | --- | --- | --- |
| **01** | [Medical Image Geometry](01-medical-image-geometry.md) — voxels vs. mm, LPS/RAS affines, oblique/anisotropic EDT | **Live** | [DICOM CT Loading](../methods/dicom-ct-series-loading.md), [Resampling & NIfTI](../methods/spatial-resampling-and-nifti.md) |
| **02** | [RT Physics and Dosimetry](02-rt-physics-and-dosimetry.md) — `RTSTRUCT` rasterization, `RTDOSE` grids, DVH, BED/EQD2, TG-263 | **Live** | [DICOM-RT & DVH](../methods/dicom-rt-and-dvh.md), [Radiobiology & Clinical QA](../methods/radiobiology-multimodality-and-clinical-qa.md) |
| **03** | [Segmentation Metrics](03-segmentation-metrics.md) — Dice volume bias, Surface Dice, HD95, 1-to-1 instance matching | **Live** | [Segmentation Metrics](../methods/segmentation-metrics-and-cohort-evaluation.md), [Signal Audit & Decision Stability](../methods/signal-audit-cohort-integrity-and-decision-stability.md) |
| **04** | [Multiaxial Omics, Radiomics, and Shortcuts](04-multiaxial-omics-radiomics-and-shortcuts.md) — clinical covariates, WES/mutations, proteomics/circulating biomarkers/microarrays, radiomics, missing modalities, out-of-sample ComBat, shortcut & Simpson-shift auditing | **Live** | [Multi-Omic Contracts](../methods/multiomics-classification-and-survival.md), [Signal Audit & Cohort Integrity](../methods/signal-audit-cohort-integrity-and-decision-stability.md) |
| **05** | [Calibration and Clinical Utility](05-calibration-and-utility.md) — discrimination vs. calibration, O/E/CITL/slope, selective abstention, DCA | **Live** | [Attribution & Uncertainty](../methods/attribution-interventions-and-uncertainty.md), [Multi-Omic Contracts & Survival](../methods/multiomics-classification-and-survival.md) |
| **06** | [Survival Analysis for AI](06-survival-analysis-for-ai.md) — right-censoring, competing risks, Harrell's C, IPCW Brier, cloglog recalibration | **Live** | [Multi-Omic Contracts & Survival](../methods/multiomics-classification-and-survival.md) |
| **07** | [Interpretability Faithfulness](07-interpretability-faithfulness.md) — gradients, IG baselines, signed vs. `|IG|` Adebayo checks, CKA | **Live** | [Attribution & Uncertainty](../methods/attribution-interventions-and-uncertainty.md), [Executed Graph & Channel Ablation](../methods/executed-graph-channel-ablation-and-studio.md) |
| **08** | [Clinical NLP and Evidence Grounding](08-clinical-nlp-and-evidence.md) — span-grounded extraction, omission severity, mixed labels | **Live** | [Clinical NLP & Failure Discovery](../methods/clinical-nlp-representation-and-failure-discovery.md) |

```{toctree}
:maxdepth: 1
:caption: Live Chapters

01-medical-image-geometry
02-rt-physics-and-dosimetry
03-segmentation-metrics
04-multiaxial-omics-radiomics-and-shortcuts
05-calibration-and-utility
06-survival-analysis-for-ai
07-interpretability-faithfulness
08-clinical-nlp-and-evidence
```
