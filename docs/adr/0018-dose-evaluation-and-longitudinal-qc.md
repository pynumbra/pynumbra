# ADR-0018: Dose Prediction Evaluation and Longitudinal Registration QC Gates

- **Status:** Accepted
- **Date:** 2026-12-12
- **Related:** ADR-0003, ADR-0009, ADR-0013, ADR-0015

## Context

Quantifying predicted radiotherapy dose distributions (`v0.4`) and comparing longitudinal anatomy/dose across follow-up or adaptive scans carry two critical failure modes:
1. Voxelwise dose agreement or DVH closeness does not verify physical treatment-plan deliverability (machine limits, MLC leaf sequences, monitor units) or clinical safety.
2. Computing longitudinal volume shifts, centroid displacements, Dice overlap, or DVH changes across imperfectly registered follow-up scans silently fabricates biological change from registration error or non-physical deformation folding.

## Decision

1. **Grid-locked dose evaluation with explicit deliverability caveats (`pynumbra.evaluation.dose`):**
   - `build_dose_difference_map` and `evaluate_dose_prediction` require `"Gy"` intensity units and matching 3D `SpatialGeometry` (shape, coordinate system, affine within `1e-4 mm`; rejecting mismatches via `GeometryError`).
   - Report global/body MAE, RMSE, bias, ROI DVH endpoint errors (`Dmean`, `D98`, `D95`, `D50`, `D2`, `Dmax`), and composite `dvh_score_gy`, while unconditionally attaching `Finding(code="deliverability_not_inferred")`.
2. **Pseudonymous longitudinal series & mandatory registration QC gates (`pynumbra.core.longitudinal`, `pynumbra.evaluation.longitudinal`):**
   - `TimepointRecord` and `LongitudinalSeries` store relative days (`>= 0.0`) rather than calendar dates, enforcing unique timepoint labels and strictly chronological ordering.
   - `compute_displacement_jacobian` evaluates physical 3D Jacobian determinant $\det(I + \nabla U)$ in mm spacing, and `evaluate_registration_qc` validates landmark TRE (mm), ROI Dice, and folding fraction ($\det \le 0$).
   - `evaluate_longitudinal_change(..., require_registration_qc=True)` raises `GeometryError` unless follow-up `registration_qc_passed is True` (or emits `Finding(code="registration_qc_unverified")` when explicitly overridden), resampling follow-up masks with nearest-neighbor and dose with linear interpolation.

## Consequences

- Downstream adaptive RT and longitudinal radiomics pipelines share explicit registration QA gates and signed/magnitude dose error reporting in pure NumPy.
