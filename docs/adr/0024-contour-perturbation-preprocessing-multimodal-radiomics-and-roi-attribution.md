# ADR-0024: Spacing-Aware Contour Perturbation QA, Affine-Preserving Preprocessing, Deduplicated Multimodal Radiomics, and ROI Attribution Localization

- **Status:** Accepted
- **Date:** 2026-12-22

## Context

End-to-end multi-modality biomedical imaging research pipelines require four tightly coupled, geometry-safe building blocks:

1. **Physical-mm contour perturbation & stability QA:** Voxel-count morphological operations distort margins severely on anisotropic clinical grids (e.g., `3 x 1 x 1 mm`). Prediction and feature robustness must be quantified using rank correlation (Spearman), absolute agreement (ICC(A,1)), delta quantiles, and threshold reclassification.
2. **Affine-preserving volumetric preprocessing:** Masked percentile clipping, intensity normalization, and ROI-padded cropping must preserve exact physical voxel-to-world coordinates (`SpatialGeometry.affine`) across oblique and anisotropic acquisitions while appending provenance lineage.
3. **Deduplicated multi-modal, multi-ROI radiomics:** Extracting radiomics independently per modality repeats mask-only `shape_*` columns verbatim across modalities, inflating feature tables and distorting linear models and rankings.
4. **Attribution ROI localization & identifier ergonomics:** Spatial attributions on 3D or 4D `(channel, slice, row, column)` inputs need quantitative mass fraction, volume enrichment, and per-channel shares, alongside collision-checked identifier sanitization and RFC-8259 JSON-safe `InspectionResult` serialization.

## Decision

1. **Consolidate statistical agreement primitives in `pynumbra.core._metrics`:** Add `spearman_rank_correlation` and two-way random-effects single-measure `icc_absolute_agreement` (ICC(A,1)) shared across `analysis/attribution.py` and `analysis/interventions.py`.
2. **Add spacing-aware `perturb_mask_mm` and stability auditing in `pynumbra.analysis.interventions` without adding `scipy` as a required dependency:** Lazily delegate to `scipy.ndimage` when installed and fall back to an exact pure-NumPy 3D separable anisotropic Euclidean distance transform (Felzenszwalb–Huttenlocher) and pull-mapped trilinear shift when `scipy` is absent. Erosion pads all six faces with 1 voxel of `False` (`border_value=0`). Add `MaskPerturbationResult`, `PerturbationStabilityResult`, `evaluate_perturbation_stability`, and `summarize_feature_perturbation_stability` (directly feeding `audit_feature_signals(..., perturbation_stability=...)`).
3. **Add affine-preserving preprocessing in `pynumbra.core.image`:** Add `BoundingBox3D`, `normalize_intensity` (`"zscore"`, `"minmax"`, `"window_clip"`), `compute_mask_bounding_box_mm`, `crop_spatial_image` (shifting `affine[:3, 3]` via `affine @ [slice_start, row_start, col_start, 1]^T`), and `crop_to_mask_mm`.
4. **Add deduplicated multimodal radiomics in `pynumbra.core.radiomics`:** Add `MultimodalRadiomicsResult`, `extract_multimodal_radiomics` (emitting `{roi}__shape_*` once per ROI when `deduplicate_shape=True`, optional cross-modality mean deltas, `roi_below_min_voxels` warnings, and structured `feature_groups`), and `build_radiomics_feature_table` (filling skipped ROIs with `np.nan`).
5. **Add ROI attribution localization, identifier sanitization, and `InspectionResult` JSON safety:** Add `ROIAttributionSummary`, `AttributionLocalizationResult`, and `summarize_attribution_by_roi` in `analysis/attribution.py`; add collision-checked `sanitize_identifiers` in `core/identity.py`; make `ActivationSummary.to_dict()` / `InspectionResult.to_dict()` RFC-8259 JSON-safe with a `to_summary_dict()` alias in `models/contracts.py`.
6. **Domain-agnostic & zero new runtime dependencies:** Keep core/analysis free of required `scipy` or optional ML/imaging extras, and validate strictly on synthetic known-answer fixtures plus SimpleITK crop parity under `tests/reference/`.

## Consequences

- `pyproject.toml` runtime dependencies remain strictly `numpy` and `pydicom`.
- Physical-mm contour perturbations work identically with or without `scipy` installed.
- Cropped volumes preserve voxel-to-world coordinates to machine precision (`< 1e-12` mm) across oblique and anisotropic geometries.
- Multimodal radiomics feature tables plug directly into `summarize_feature_perturbation_stability` and `audit_feature_signals`.

## Alternatives Considered

- **Adding `scipy` as a mandatory core dependency:** Rejected per ADR-0002 to preserve PyNumbra's lightweight dependency footprint; lazy `importlib` acceleration with an exact pure-NumPy fallback gives both C-speed when available and zero-dependency portability.
- **Voxel-space morphological dilation/erosion:** Rejected because isotropic voxel radii introduce anisotropic physical distortion across clinical slice thicknesses.
