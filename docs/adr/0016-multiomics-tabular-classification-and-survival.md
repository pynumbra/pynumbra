# ADR-0016: Multi-Omic Tabular Contracts, Classification/Survival Metrics, and Modality Ablation

- **Status:** Accepted
- **Date:** 2026-12-12
- **Related:** ADR-0001, ADR-0002, ADR-0007, ADR-0011, ADR-0015

## Context

PyNumbra's `0.1` and `0.2` foundations centered on volumetric 3D imaging (`SpatialImage`), RT geometry, model introspection, and segmentation evaluation. Expanding PyNumbra to clinical covariates, IBSI radiomics, genomics/transcriptomics, and multi-axis fusion (`v0.3`) requires core data structures and task metrics that do not assume all biomedical inputs are 3D images and do not add heavyweight ML dependencies (`pandas`, `scikit-learn`, `scikit-survival`) to the core install.

## Decision

1. **Framework-independent `FeatureTable` & `MultimodalCase` in `pynumbra.core.tabular`:**
   - Represent clinical, radiomic, and multi-omic tables using `np.float64` arrays with frozen read-only views, explicit sample/patient alignment, `ProcessingStep` lineage, and explicit `np.nan` for missing measurements.
   - Standardize features via `FeatureTable.standardize(fit_indices=...)` or pre-fitted `(mean, std)` so normalization parameters are fit strictly on training samples without test-set leakage, preserving `NaN` rather than silently imputing zeros.
   - Pair imaging and single-sample tabular/omic axes in `MultimodalCase`, making `missing_modalities` a first-class property.
2. **Pure-NumPy analytical classification & censored survival metrics in `pynumbra.evaluation`:**
   - Implement exact tie-aware `evaluate_classification` (AUROC, step-function AUPRC, confusion counts, operating-point metrics, and explicit uncalibrated-score warnings) and `evaluate_survival` (Harrell's C-index and Graf et al. 1999 Kaplan-Meier IPCW Brier score) in pure NumPy.
   - Keep GPL-3.0 survival packages (e.g., `scikit-survival`) excluded from core dependencies (per ADR-0002).
3. **Controlled modality ablation in `pynumbra.analysis.ablation`:**
   - Implement `run_modality_ablation` over `MultimodalCase` objects, recording `"already_missing"` modalities cleanly with `None` deltas rather than fabricating missingness sensitivity, and emitting explicit OOD missingness caveats.

## Consequences

- Multi-omic, clinical, radiomic, classification, and right-censored survival studies share the exact same lightweight Apache-2.0 core install (`numpy` + `pydicom`).
- Future optional adapters (`PyRadiomics`, `scikit-learn`, `XGBoost`, `PyCox`, `SHAP`) can adapt directly to `FeatureTable` and `MultimodalCase` without altering `core/`.
