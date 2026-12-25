# ADR-0025: Domain-Agnostic Multi-Instance 3D Morphometry, Size-Stratified Instance Evaluation, Decision-Flip Auditing, and Safe External Segmentation Adapters

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

PyNumbra evaluates volumetric masks and model outputs, but aggregate whole-mask metrics hide component-level behavior: a merged prediction that covers two reference components can still score well on volume Dice, and small versus large components have very different detection sensitivity. In addition, discrete rule-based outputs (triage or eligibility tiers) need stability auditing under contour or input perturbations, and external 3D segmentation pipelines need thin, capability-truthful adapters without bundling weights or adding required dependencies.

Four gaps motivated this change:

1. **Physical-space multi-instance morphometry:** Component extraction needs anisotropic and oblique-aware volume, Feret diameter, equivalent spherical diameter, nearest-neighbor distance, container overlap, and distance to reference structures.
2. **Component-matched instance evaluation:** Whole-mask overlap must be complemented by deterministic 1-to-1 matching, merged/split diagnostics, penalized instance Dice, per-pair physical HD95 and Surface Dice, and size-bin stratified sensitivity and precision.
3. **Decision-flip auditing:** Declarative first-match policies over scalar metrics must report tier flips, escalation/de-escalation direction, condition-level flip attribution, missing-metric safe failure, and uncertainty-based flip detection diagnostics.
4. **External segmentation adapters:** Optional nnU-Net v2 and MONAI Bundle pipelines must load safely, declare only truthful capabilities, hash checkpoints and configs, and reject untrusted code-execution constructs and path traversal by default.

## Decision

1. **Add pure-NumPy-first instance morphometry in `pynumbra.core.instances`:**
   - Add `label_connected_components_3d` using lazy `scipy.ndimage.label` when available and a deterministic pure-NumPy union-find fallback that matches `scipy` component partitions for 6-, 18-, and 26-connectivity. Labels are re-indexed deterministically by descending voxel count with ascending `(z, y, x)` centroid tie-breaks.
   - Add `analyze_mask_instances` with strict geometry alignment (`affine_atol=1e-4`), exact physical distances through `geometry.index_to_world` and `geometry.spacing`, 6-connected surface-voxel extraction, lazy `scipy.spatial.ConvexHull` / `cKDTree` acceleration with chunked pure-NumPy fallbacks (`block_size=512`), and structured findings (`empty_instance_mask`, `instances_filtered_below_min_voxels`, `empty_container_mask`, `instances_outside_container_mask`).
   - Add shared pure helpers `point_set_nearest_distances` and `min_point_set_distance` in `pynumbra.core._metrics`, and reuse existing report-only `Finding` contracts.

2. **Add size-stratified instance evaluation in `pynumbra.evaluation.instance_segmentation`:**
   - Add `evaluate_instance_segmentation` and `aggregate_cohort_instance_segmentation` with deterministic greedy 1-to-1 matching over `any_overlap`, `iou`, `dice`, and `centroid_distance_mm` criteria.
   - Record raw overlap incidence before matching for `merged_prediction_count` / `split_reference_count` diagnostics (`merged_predicted_instances`, `split_reference_instances` findings).
   - Reuse `pynumbra.evaluation.segmentation.extract_surface_voxels` (promoted to a public helper) on tight per-pair crops for physical HD95 and Surface Dice; penalized instance Dice divides the sum of matched Dice by `TP + FP + FN`.
   - Define explicit empty-mask regimes (`both_masks_empty`, `reference_mask_empty`, `prediction_mask_empty`), size-bin assignment by `max_diameter_mm` or `equivalent_spherical_diameter_mm`, and read-only JSON-safe `.to_dict()` models.

3. **Add declarative decision-policy auditing in `pynumbra.analysis.decision_stability`:**
   - Add `ThresholdCondition`, `DecisionTierRule`, `DecisionPolicy`, `DecisionEvaluation`, `CaseFlipRecord`, `DecisionFlipAuditResult`, `evaluate_decision_policy`, and `audit_decision_flips`.
   - Missing, `None`, or non-finite metrics evaluate to `False` (never silently pass) and appear in sorted `missing_metrics`; repeated metric names across rules are disambiguated as `<tier_name>.<metric>`.
   - Report flip rate, ordered-tier escalation/de-escalation rates, tier confusion, condition flip counts, and optional uncertainty `flip_detection_auroc` plus `flip_risk_coverage` via existing `risk_coverage_curve` and `tie_aware_auroc`, with `high_decision_flip_rate`, `missing_policy_metrics`, and `weak_uncertainty_flip_detection` findings.

4. **Add thin optional external segmentation adapters:**
   - Add `pynumbra.models.nnunet.NNUNetV2Adapter` accepting either an injected duck-typed predictor or `from_model_folder` with a mandatory explicit `allow_unsafe_pickle=True` gate before any optional import, lazy `torch` / `nnunetv2` import, SHA-256 checkpoint hashing, and full sliding-window provenance. `from_model_folder` requires `checkpoint_name` to be a plain filename (no path separators, drive prefix, or traversal components) and verifies that every discovered checkpoint resolves strictly inside the resolved `model_folder` (rejecting symlink escapes) before hashing or predictor initialization.
   - Extend `pynumbra.models.monai` with `MonaiBundleAdapter` (aliased as `MonaiModelAdapter` for the `MonaiModelAdapter.from_bundle` entry point), `MonaiModelAdapter.from_bundle`, and `load_monai_bundle_adapter` without changing `MonaiSlidingWindowAdapter`. The default loader constructs `monai.bundle.ConfigParser` signature-adaptively across `config_files=` and `ConfigParser()` + `read_config(config_files)` APIs. Configs are inspected structurally before parsing and refused unless `trust_bundle_code=True`: JSON uses strict `json.loads`, YAML uses lazy `yaml.safe_load` when PyYAML is available, and decoded structures are walked for `_target_` keys plus `$` (ConfigExpression) and `%` (external macro) syntax. Malformed JSON/YAML, unavailable PyYAML, cyclic aliases, excessive nesting, or unknown config extensions fail closed unless `trust_bundle_code=True`; config and checkpoint paths are resolved strictly inside `bundle_dir`; checkpoints load with `weights_only=True` unless `allow_unsafe_pickle=True` explicitly permits fallback; configs and checkpoints are SHA-256 hashed; `parser_factory` enables offline dependency injection.
   - Both adapters declare prediction-only capabilities (no activations or gradients), reject `inspect` / `input_gradient` with structured `CapabilityError`, and never import `torch`, `monai`, or `nnunetv2` at module import time.

5. **Exports, serialization, and layering:** Re-export all new public symbols from package `__init__` modules. All new models are frozen `slots=True` dataclasses with read-only mappings and strict JSON-safe `.to_dict()` output; `label_map` serializes metadata and SHA-256 only. `evaluation/` and `analysis/` do not cross-import, and `core/` imports inward only.

6. **Domain-agnostic validation and zero new required dependencies:** Keep `pyproject.toml` dependencies unchanged, validate on synthetic known-answer, anisotropic/oblique, and offline adapter fixtures, and verify optional extras remain absent at import time.

## Consequences

- `pyproject.toml` runtime dependencies remain unchanged; `scipy`, `torch`, `monai`, and `nnunetv2` stay optional and lazily imported.
- Multi-instance morphology and instance evaluation run identically with or without `scipy`, and external adapters construct offline with duck-typed or injected dependencies.
- Malicious or accidental code-execution vectors in external bundles/checkpoints are blocked by default with actionable `ContractViolationError` messages.
- `core/instances.py`, `evaluation/instance_segmentation.py`, and `analysis/decision_stability.py` each exceed 92% branch/line coverage, raising overall repository coverage above 90.5%.

## Alternatives Considered

- **Requiring `scipy` for connected components, convex hulls, and nearest-neighbor distances:** Rejected per ADR-0002; lazy `importlib` acceleration with exact pure-NumPy fallbacks keeps installation light and preserves full functionality without extras.
- **Voxel-space instance diameters and distances:** Rejected because anisotropic and oblique grids distort physical sizes and separations; all geometry uses `SpatialGeometry.affine` and physical spacing in millimeters.
- **Whole-mask Dice only or Hungarian matching:** Rejected because merged or split components are masked by aggregate overlap and greedy deterministic matching over sorted overlap preserves existing dependency-free behavior while remaining reproducible.
- **Auto-trusting MONAI Bundle `_target_` / `$` configs or nnU-Net pickles:** Rejected because both can execute arbitrary code; explicit trust/pickle opt-ins and path containment checks are mandatory.
- **Loading all model weights during bundle construction even with an injected parser:** Rejected so tests and custom parsers can validate parsing, security gates, and hash provenance offline without `torch` or `monai`; `weights_loaded` and `weights_only` metadata report exactly what happened.
