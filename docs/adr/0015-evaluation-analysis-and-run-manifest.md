# ADR-0015: Segmentation Evaluation, Capability-Negotiated Analysis Plugins, and RunManifest

- **Status:** Accepted
- **Date:** 2026-12-12

## Context

The v0.3 PyNumbra architecture specification defines eight core scientific pillars spanning case ingestion, model execution, inspection, attribution, controlled interventions, uncertainty, cohort quantification, and reproducible experiment manifests (`RunManifest`). These layers must work uniformly across heterogeneous model adapters without pulling heavyweight dependencies (`scipy`, `scikit-learn`, `captum`, `torch`) into core runtime requirements.

## Decision

1. **Add `pynumbra.evaluation` (pure NumPy + `core`):**
   - Implement exact 3D volumetric Dice, 6-connected physical face-area-weighted Surface Dice (at mm tolerance), 95th-percentile Hausdorff (`hd95_mm`), max Hausdorff, mean surface distance, volume error (mL), explicit empty-mask semantics (`both_empty`, `pred_empty`, `ref_empty`), and categorical TP/FP/FN/TN spatial error maps (`build_error_map`) using chunked `float64` distance computations without requiring SciPy.
   - Implement patient-clustered cohort aggregation (`aggregate_cohort_metrics`) tracking explicit exclusions, missing/non-finite counts, subgroup summaries, worst-case failure ranking (`worst_cases`), and patient-clustered bootstrap confidence intervals.
2. **Add `pynumbra.analysis` (pure NumPy + `models.contracts`):**
   - Define `AnalysisRequest`, `AnalysisResult`, and `AnalysisPlugin` enforcing capability negotiation prior to execution.
   - Implement `integrated_gradients` (requiring `ModelCapability.GRADIENTS`, checking completeness convergence delta, and failing with `CapabilityError` on prediction-only models) and `run_occlusion_intervention` (requiring only `ModelCapability.PREDICT` + target representation capability, paired with deterministic equal-cardinality random spatial controls).
   - Implement `predictive_entropy`, `ensemble_uncertainty` (BALD mutual information decomposition), `calibration_metrics` (Brier, ECE, MCE), and `risk_coverage_curve` (AURC).
3. **Add `pynumbra.artifacts.run_manifest` (`RunManifest`):**
   - Record pseudonymous `run_id`, `workflow`, explicit `status` (`"completed"`, `"failed"`, `"empty"`), deterministic `cache_key()` over inputs/split/model/parameters/seed, `software_environment()`, and strict JSON serialization (`allow_nan=False`).
4. **Enforce subpackage isolation:** `evaluation/` and `analysis/` may depend on `core/`, `artifacts/`, `models/`, `errors`, and `numpy` — never `pydicom`, `imaging/`, `cli/`, or static ML imports (verified in `tests/unit/test_architecture.py`).

## Consequences

- Core package dependencies remain strictly `numpy>=2.0` and `pydicom>=3.0`.
- Surface distances match SimpleITK Hausdorff filters on physical grids without approximation, and cohort reports fail cleanly instead of hiding missing or infinite cases inside JSON `NaN`/`Inf`.
- Attribution methods cannot silently fall back to finite differences on prediction-only models; black-box models participate natively in forward-only occlusion interventions and cohort evaluation.

## Alternatives Considered

- **Adding `scipy` as a required runtime dependency for distance transforms:** Deferred to avoid increasing core wheel size while chunked exact surface-voxel distance computation handles typical 3D medical surfaces directly and aligns with `SpatialGeometry.index_to_world` oblique/anisotropic transforms cleanly.
