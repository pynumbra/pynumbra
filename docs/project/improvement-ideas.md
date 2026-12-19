# PyNumbra Improvement Ideas & Feature Backlog

This document captures concrete, **general-purpose** (Tier 1 core / Tier 2 public extension) engineering and scientific improvement ideas for PyNumbra surfaced while building hands-on radiation oncology and multimodal biomedical AI workflows against real public datasets (TCIA `Pancreatic-CT-CBCT-SEG`, `NSCLC-Radiomics`, `Vestibular-Schwannoma-SEG`, and cBioPortal `hnsc_tcga`).

> **Scope & Boundary Guardrail (`docs/project/ip-and-boundaries.md`):** Every proposal below is strictly modality- and institution-agnostic. Disease-specific pipelines, private clinical integrations, and institutional cohorts remain outside PyNumbra core.
>
> **Implementation Status (2026-12-14):** All 12 core/Tier-2 items below have been implemented under ADR-0021 (`docs/adr/0021-multimodality-radiobiology-clinical-qa-and-viz.md`) with backward-compatible contracts, tests, and strict layering.

---

## High-Priority Core & Imaging Extensions

### 1. Multi-Modality DICOM Volume Loaders (`MR`, `PET`, `CBCT`) & Modality-Agnostic `align_rt_case` — **Implemented** (`imaging/dicom_series.py`, `imaging/pipeline.py`)
- **Observed Gap:** In real public validation (`tcia_vestibular_mr_rt`), `load_ct_series` properly fails loudly on `MR` series (`UnsupportedInputError`), because CT Hounsfield Unit rescaling does not apply to MR. However, PyNumbra currently lacks `load_mr_series` / `load_pet_series` / `load_cbct_series`, forcing users to drop down to `SimpleITK.ImageSeriesReader` and manually reconstruct PyNumbra's `("slice", "row", "column")` LPS `SpatialGeometry` affine. Additionally, `align_rt_case` currently requires `CTSeries`, preventing direct alignment of MR-guided SRS or MR-linac `RTSTRUCT` + `RTDOSE` cases.
- **Implemented API:** `load_mr_series`, `load_pet_series`, `load_cbct_series`, `DicomVolumeSeries`, `align_rt_volume`, `AlignedRTVolume`, and updated `export_for_slicer`.

### 2. DICOM Segmentation (`SEG`) Loader (`load_dicom_seg`) — **Implemented** (`imaging/seg.py`, `imaging/pipeline.py`)
- **Observed Gap:** Public collections such as `tcia_nsclc_ct_seg` ship both `RTSTRUCT` polygons and `SEG` bitmasks (`Modality == "SEG"`, multi-frame binary/fractional pixel arrays with `SegmentSequence` labels and `PerFrameFunctionalGroupsSequence` spatial references). PyNumbra currently loads `RTSTRUCT` only.
- **Implemented API:** `load_dicom_seg`, `DicomSegment`, `DicomSegmentation`, and optional `dicom_seg=` integration in `align_rt_case` / `align_rt_volume`.

### 3. Pure-NumPy Radiobiology & OAR Constraint Engine (`pynumbra.core.radiobiology`) — **Implemented** (`core/radiobiology.py`)
- **Observed Gap:** `compute_dvh` outputs physical Gy (`mean_gy`, `d95_gy`, `d2_gy`), yet comparative radiation oncology research (comparing conventional `2 Gy/fx` vs. SBRT `50 Gy/5 fx` vs. SRS `18 Gy/1 fx`, or accumulating multi-course doses) requires Linear-Quadratic conversion to **BED** and **EQD2** plus declarative **OAR constraint checks** (e.g., `D0.5cc`, `V20Gy`, `Dmean`).
- **Implemented API:** `compute_bed`, `compute_eqd2`, `accumulate_eqd2_doses`, `DoseConstraint`, `ConstraintEvaluation`, `evaluate_dose_constraints`.

### 4. AAPM TG-263 ROI Nomenclature Auditor & Explicit Mapping Contract — **Implemented** (`core/nomenclature.py`)
- **Observed Gap:** Real TCIA datasets exhibit heterogeneous structure names (`Bowel_sm_CBCT`, `LUNG_L`, `Spinal-Cord`, `gtv-3`, `TV`, `*Skull`). Automated multi-center pipelines need reproducible standardization without silent mis-mapping.
- **Implemented API:** `audit_tg263_names`, `TG263AuditEntry`, `TG263AuditResult`, `map_roi_names`.

---

## Evaluation, QA & Statistical Rigor Extensions

### 5. Clinical RT QA Metrics: 3D Gamma Index (`compute_gamma_index`) & Added Path Length (APL) — **Implemented** (`evaluation/dose.py`, `evaluation/segmentation.py`)
- **Observed Gap:** `evaluate_dose_prediction` computes global MAE and DVH endpoint errors, while medical physicists routinely evaluate 3D dose agreement via **3D Gamma Index** (e.g., `3%/3mm`, `2%/2mm` above a 10% dose threshold). Similarly, `evaluate_segmentation` measures Dice, Surface Dice, and HD95, whereas clinical contour editing time correlates strongly with **Added Path Length (APL)** in mm.
- **Implemented API:** `compute_gamma_index`, `GammaResult`, and `SegmentationMetrics.added_path_length_mm`.

### 6. Decision Curve Analysis (`decision_curve_analysis`) & Competing-Risks Survival — **Implemented** (`evaluation/decision.py`, `evaluation/survival.py`)
- **Observed Gap:** `evaluate_classification` and `calibration_metrics` establish discrimination and calibration, but clinical translation requires **Vickers & Elkin Decision Curve Analysis (Net Benefit)** across decision thresholds $p_t$. Likewise, `evaluate_survival` handles single-cause right-censored survival (C-index, Graf IPCW Brier), whereas oncology endpoints (e.g., local recurrence in the presence of non-cancer death) require **Competing-Risks Cumulative Incidence Functions (Aalen–Johansen CIF)** to avoid upward bias from naive `1 - KM`.
- **Implemented API:** `decision_curve_analysis`, `DecisionCurveResult`, `evaluate_competing_risks`, `CompetingRisksResult`.

### 7. Clinical NLP Inter-Rater Reliability (Cohen's $\kappa$) & Severity Taxonomy Helpers — **Implemented** (`evaluation/extraction.py`)
- **Observed Gap:** `evaluate_structured_extraction` already computes `severity_weighted_accuracy`, `evidence_grounding_rate`, and `hallucinated_citation_rate`. Auditing automated LLM chart review against dual human abstractors also benefits from **Cohen's $\kappa$** (unweighted for nominal fields like `intent`/`recurrence`, linear/quadratic-weighted for ordinal CTCAE toxicity grades) with patient-clustered bootstrap confidence intervals.
- **Implemented API:** `compute_inter_rater_agreement`, `InterRaterResult`.

---

## Radiomics, Harmonization & Longitudinal Extensions

### 8. Leakage-Safe `ComBat` Harmonization & IBSI Radiomics Bridge — **Implemented** (`core/tabular.py`, `core/radiomics.py`)
- **Implemented API:** `FeatureTable.combat_harmonize`, `CombatParameters`, `extract_radiomics_features`, `RadiomicsResult`.

### 9. Deformable Vector Field Warping (`warp_image_dvf`) — **Implemented** (`core/resampling.py`)
- **Implemented API:** `warp_image_dvf` with `require_non_folding=True` Jacobian folding guardrail and nearest-neighbor enforcement for masks.

### 10. Hierarchical Multi-Lesion Grouping (`lesion_id`) — **Implemented** (`core/splits.py`)
- **Implemented API:** `CaseRecord.lesion_id` and `group_split_cases(..., patient_stratify_labels=...)`.

---

## Optional Dataset Recipes & Visualization (`[viz]`)

### 11. Reusable Public Benchmark Loaders (`[tcia]` / Public Corpus Recipes) — **Implemented** (`imaging/datasets.py`)
- **Implemented API:** `load_cbioportal_study_json`, `CBioportalCohort`, `load_openkbp_case_csv`, `OpenKBPCase`.

### 12. Optional Lightweight Visualization Extra (`[viz]`) — **Implemented** (`viz/plotting.py`, `[viz]` extra)
- **Implemented API:** `plot_orthogonal_slices`, `plot_dvh_curves`, `plot_decision_curve` with lazy `matplotlib.pyplot` import.
