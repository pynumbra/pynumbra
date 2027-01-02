# ADR-0032: Fastai-Inspired Three-Tier Layered Workflow API

- **Status:** Accepted (PR 1 implemented; PR 2–3 planned)
- **Date:** 2027-01-02

## Context

PyNumbra provides a dependency-light foundation of frozen dataclass contracts (`core/`, `models/contracts.py`, `artifacts/`) and pure, analytically validated scientific functions (`imaging/`, `evaluation/`, `analysis/`, `viz/`), alongside a zero-dependency Studio workspace (`studio/workspace.py`) and CLI (`cli/main.py`). However, the top-level package exports over 330 flat symbols with no composable Python orchestration layer between individual mid-level functions and full CLI/Studio applications.

Without a thin workflow layer, multi-site research scripts repeatedly re-wire the same primitives and risk four concrete scientific hazards:

1. **Patient and site boundary drops:** Parallel array slicing detaches `patient_id` and `site_id` from `FeatureTable`, risking omitted patient clustering in bootstrap CIs or unchecked cross-site patient overlap.
2. **Leakage-prone preprocessing and recalibration:** Global ComBat harmonization or in-sample recalibration is easier to write manually than strictly fold-scoped fit/transform loops.
3. **Unrecorded defaults:** Ad-hoc horizon selection, implicit identifier rewriting, and ad-hoc script wrappers obscure provenance in exported manifests.
4. **Bypassed publication and privacy gates:** Manual CSV/JSON exports sidestep `AuditReport`, small-cell suppression, reporting checklists, and `audit_export_privacy`.

At the same time, remote dataset acquisition, raw clinical text ETL, custom 3D deep-learning GPU training loops, checkpoint surgery, and AutoML hyperparameter sweeps remain intentionally external responsibilities that must not pull heavyweight dependencies or trainer abstractions into PyNumbra core.

## Decision

Adopt a **fastai-inspired three-tier layered Python API** that adds a thin, provenance-strict **Tier-3 workflow facade (`src/pynumbra/workflow/`)** with **four core classes** across three PR milestones and **three surgical Tier-1/Tier-2 micro-connectors**, while maintaining 100% backward compatibility with all existing APIs.

### 1. Three-Tier Architectural Model

| Tier | Responsibility | Representative Symbols | Mutability & Coupling |
| --- | --- | --- | --- |
| **Tier 1 (Low-Level Contracts & Primitives)** | Framework-independent frozen data contracts, geometry math, hashing, findings, manifests. | `SpatialGeometry`, `SpatialImage`, `FeatureTable`, `CaseRecord`, `SplitAssignment`, `CrossValidationPlan`, `NestedSplitPlan`, `ModelSpec`, `PredictionBundle`, `TargetSpec`, `Finding`, `RunManifest`, `AuditReport` | Immutable dataclasses; stdlib + `numpy` only (`pynumbra.core`, `pynumbra.models.contracts`, `pynumbra.artifacts`). |
| **Tier 2 (Mid-Level Scientific Functions & Adapters)** | Stateless single-purpose scientific algorithms, modality loaders, framework adapters, tables, and plotters. | `resample_image`, `normalize_intensity`, `crop_to_mask_mm`, `extract_multimodal_radiomics`, `perturb_mask_mm`, `audit_cohort_integrity`, `audit_feature_signals`, `evaluate_site_classification`, `evaluate_site_survival`, `fit_probability_recalibrator`, `fit_survival_recalibrator`, `evaluate_stacked_late_fusion`, `integrated_gradients`, `compare_attribution_randomization`, `PyTorchModelAdapter`, `MonaiSlidingWindowAdapter`, `NNUNetV2Adapter`, `build_audit_report`, `publish_audit_bundle` | Pure functions and lazy-import adapters; explicit inputs/outputs, zero hidden state. |
| **Tier 3 (High-Level Composable Workflow Facade)** | Thin, stateful, provenance-tracked orchestration across Tier 1 & Tier 2 with zero duplicated math and first-class escape hatches. | `CohortDataset`, `AuditWorkflow`, `AuditBundle` (PR 1); `VolumetricCohort` (PR 2) | New `src/pynumbra/workflow/` subpackage; immutable snapshots returned from each fluent step. |

### 2. Locked Design Decisions

1. **Import surface (`Q1`):** Canonical subpackage is `pynumbra.workflow`. Core Tier-3 classes (`CohortDataset`, `AuditWorkflow`, `AuditBundle` in PR 1; `VolumetricCohort` in PR 2) are also re-exported from top-level `pynumbra.__init__`.
2. **Survival `horizon_time` policy (`Q2`):** When `predicted_survival` or `recalibrate != "none"` is supplied to `AuditWorkflow.evaluate_survival`, an explicit numeric `horizon_time: float` is required by default (`ContractViolationError` if omitted). Callers may explicitly opt in via `horizon_time="median_event_time"`, which records `horizon_source="median_event_time"` in `RunManifest` and emits `Finding(code="survival_horizon_inferred_median_event_time", severity="info")`.
3. **Survival fitting boundary (`Q3`):** Survival model fitting stays external in v1; `AuditWorkflow.evaluate_survival` accepts precomputed out-of-fold `risk_scores` and optional `predicted_survival`.
4. **Post-loader imaging boundary (`Q4`):** `pynumbra.workflow` stays strictly post-loader (no `pydicom`, no DICOM directory scanning, no `studio/` or `cli/` imports). DICOM ingestion stays in `pynumbra.imaging`.
5. **Identifier validation default (`Q5`):** `CohortDataset.from_dataframe` fails closed via `validate_identifier` by default (`sanitize_ids=False`). Opt-in `sanitize_ids=True` delegates to `sanitize_identifiers` and emits `Finding(code="cohort_identifiers_sanitized", severity="info")`.

### 3. Surgical Tier-1 / Tier-2 Micro-Connectors

- **PR 1 — `SpatialGeometry.with_spacing(...)`** (`src/pynumbra/core/geometry.py`): Uses live `SpatialGeometry` fields (`.shape`, `.spacing`, `.origin`, `.direction`, `.affine`, `.axes`, `.coordinate_system`, `.frame_of_reference_uid`) to construct a resampled target grid preserving physical world origin, axis direction cosines, axes, and coordinate system (`"LPS"` or `"RAS"`) with `"mm"` units. Supports `shape_rounding: Literal["round", "ceil"] = "round"`.
- **PR 1 — `FeatureTable.from_column_mapping(...)` and `FeatureTable.to_column_dict()`** (`src/pynumbra/core/tabular.py`): Zero-dependency columnar bridge accepting any `Mapping[str, Sequence | ndarray]` without importing `pandas` or `pyarrow`. Rejects booleans and non-numeric strings; preserves `NaN` missingness.
- **PR 3 (planned) — `PyTorchModelAdapter.randomized_copy(...)`** (`src/pynumbra/models/pytorch.py`): Deep-copies the wrapped `torch.nn.Module` in `eval()` mode and deterministically resets parameters, keeping lazy `torch` imports strictly inside `models/pytorch.py`.

### 4. ComBat & Recalibration Leakage Guarantees

- **Split-scoped ComBat (`CohortDataset.harmonize_combat`):** Accepts **only** `SplitAssignment` (explicitly rejecting `CrossValidationPlan` and `NestedSplitPlan`). Fits Empirical Bayes ComBat parameters strictly on `split.train` and transforms all rows without peeking at held-out rows. Records `combat_fit_scope="split_train_only"` in provenance.
- **Fold-scoped ComBat (`AuditWorkflow.evaluate_classification(..., combat_harmonize=True)`):** Inside every fold of a `CrossValidationPlan` or `NestedSplitPlan` (including inner folds under nested CV), fits ComBat strictly on that fold's training indices and applies `CombatParameters.transform` to the held-out fold rows before invoking `fit_predict_fn`. Leaves `cohort.table` untouched so `.audit_signals(...)` always inspects raw unharmonized features for site shortcuts. Records `combat_fit_scope="oof_train_folds"` in `RunManifest`.
- **Zero in-sample recalibration bias (`AuditWorkflow.evaluate_classification`):**
  - With precomputed OOF `scores` and `recalibrate="oof_*"`, requires a `CrossValidationPlan` or `NestedSplitPlan`; fits the recalibrator on `scores[train_idx]` and applies it to `scores[test_idx]`.
  - With `fit_predict_fn` and `recalibrate != "none"`, **requires a `NestedSplitPlan`** so recalibrators are fitted strictly on inner-CV out-of-fold predictions within each outer training fold (never on in-sample training predictions). Raises `ContractViolationError` for a flat `CrossValidationPlan`, `SplitAssignment`, or `None`.
  - `score_scale: Literal["auto", "probabilities", "logits"] = "auto"` ensures a single consistent probability link across inner-OOF fitting and outer-test transformation (inferring strictly from `inner_oof` under `"auto"` and rejecting conflicting link modes across outer folds) and honors `PredictionBundle.probabilities` versus `PredictionBundle.logits` so raw logits falling inside `[0, 1]` are never silently treated as calibrated probabilities.

### 5. PR 1 Subpackage Layout (`src/pynumbra/workflow/`)

```text
src/pynumbra/workflow/
├── __init__.py   # CohortDataset, AuditWorkflow, AuditBundle, render_audit_report_figures, run_oof_survival_recalibration
├── cohort.py     # CohortDataset (from_dataframe, from_csv, from_cbioportal, from_feature_table, split/cv_plan/nested_plan, harmonize_combat)
├── runner.py     # AuditWorkflow + shared run_oof_survival_recalibration helper
└── bundle.py     # AuditBundle (typed Tier-2 fields, table1/table2/publish) + shared render_audit_report_figures helper
```

`src/pynumbra/cli/main.py` delegates `_render_report_figures` and leave-site-out survival recalibration orchestration to `render_audit_report_figures` and `run_oof_survival_recalibration`, removing duplicate orchestration while preserving all existing CLI JSON schemas and behavior.

### 6. Architecture Layering & Dependency Hygiene

- In `tests/unit/test_architecture.py`:
  - Add `"workflow"` to `_LAYER_ALLOWED_INTERNAL` allowing only `("pynumbra.core", "pynumbra.artifacts", "pynumbra.imaging", "pynumbra.models", "pynumbra.evaluation", "pynumbra.analysis", "pynumbra.viz", "pynumbra.workflow", "pynumbra.errors")` — never `pynumbra.studio` or `pynumbra.cli`.
  - Add `"workflow"` to `_NO_PYDICOM_LAYERS`.
  - Add **zero** entries to `_ALLOWED_LAZY_DYNAMIC_IMPORTS` for `src/pynumbra/workflow/`.
- Add **zero** new runtime dependencies to `pyproject.toml` (`numpy>=2.0`, `pydicom>=3.0` only).

### 7. Planned PR 2 & PR 3 Extensions

- **PR 2 — `VolumetricCohort` (`src/pynumbra/workflow/volumetric.py`):** Immutable 3D multimodal container supporting **both** eager `from_multimodal_cases(cases, ...)` and streaming **`from_case_loader(case_ids, loader_fn, ...)`** so 3D isotropic resampling (`SpatialGeometry.with_spacing` -> `resample_image`), normalization, ROI cropping, physical `±mm` mask perturbations, and deduplicated multimodal radiomics extraction process one case at a time with memory bounded for 8 GB RAM environments.
- **PR 3 — Attribution & Internals Audit:** Add `PyTorchModelAdapter.randomized_copy(...)`, `AuditWorkflow.for_model(adapter)`, `.audit_attribution(...)`, and `.audit_internals(...)` delegating to `integrated_gradients`, `compare_attribution_randomization`, `evaluate_deletion_faithfulness`, `summarize_attribution_by_roi`, `trace_executed_graph`, `diagnose_layer_channels`, and `run_modality_ablation`.

### 8. Provenance & Loud-Default Rules

| Decision / Default | Behavior | `RunManifest` / Provenance Key | `Finding` Code |
| --- | --- | --- | --- |
| `patient_id_col=None` | Falls back to `case_id` as independent patient cluster | `patient_id_source="case_id_fallback"` | `patient_id_defaulted_to_case_id` (`warning`) |
| `sanitize_ids=True` | Calls `sanitize_identifiers` (default `False` fails closed) | `identifier_policy="sanitized"` | `cohort_identifiers_sanitized` (`info`) |
| `horizon_time="median_event_time"` | Median over observed event times (fails if zero events) | `horizon_source="median_event_time"` | `survival_horizon_inferred_median_event_time` (`info`) |
| `combat_harmonize=True` | Fold-scoped train-only ComBat fit; raw `cohort.table` kept intact | `combat_fit_scope="oof_train_folds"` | Propagated Tier-2 findings |
| `harmonize_combat(split)` | Split-scoped train-only ComBat fit; refuses CV plans | `combat_fit_scope="split_train_only"` | Propagated Tier-2 findings |
| `recalibrate="oof_*"` | Inner-CV OOF fit for `fit_predict_fn`; fold-train fit for precomputed OOF scores | `recalibration_fit_scope="oof_train_folds"` | Propagated Tier-2 findings |

### 9. Training Boundary Ruling

Keep 3D deep-learning training loops, GPU `DataLoader` engineering, optimizer/scheduler tuning, custom checkpoint surgery, and AutoML hyperparameter search strictly external; trained models enter PyNumbra via `ModelAdapter` instances or out-of-fold score arrays. For rapid leak-free tabular/classification benchmarking, `AuditWorkflow` accepts precomputed arrays, `ModelAdapter`, or the existing stateless `FitPredictFn` protocol (`(x_train, y_train, x_val) -> scores`).

## Consequences

- **Positive:**
  - Eliminates repetitive multi-module orchestration boilerplate while keeping every patient-clustering, site-boundary, leakage, calibration, and outbound privacy guard enforced.
  - Promotes survival recalibration orchestration and `AuditReport -> viz.publication` figure rendering out of private CLI helpers into shared, tested public APIs.
  - Prevents global ComBat leakage and in-sample recalibration bias by construction.
  - Zero new required dependencies and 100% backward compatibility with all existing APIs.
- **Negative:**
  - Adds a thin `workflow/` subpackage that must stay strictly synchronized with Tier-2 contracts via bit-exact parity tests.
  - Slight call-stack indirection across Tier-3 -> Tier-2 delegation.

## Alternatives Considered

1. **Flat helper functions in `pynumbra/__init__.py`:** Rejected; expands an already large flat namespace without unifying state/provenance across workflow stages.
2. **Single 50-kwarg `run_audit(...)` God function:** Rejected; conflates tabular, volumetric, and model contracts with implicit flag interactions.
3. **Full Trainer / AutoML framework:** Rejected; violates ADR-0002 dependency hygiene and blurs model development vs. model auditing.
4. **Required `pandas` dependency:** Rejected; duck-typed column-protocol ingestion supports `pandas`, `polars`, `pyarrow` column dicts, and plain Python dicts with zero new dependencies.
5. **Reuse `studio/workspace.py` for Python scripting:** Rejected; couples headless batch scripts to HTTP/GUI session state.

## Open Questions

- None blocking PR 1. Follow-up milestones cover PR 2 (`VolumetricCohort` with eager + streaming `from_case_loader`) and PR 3 (`PyTorchModelAdapter.randomized_copy` + `AuditWorkflow.for_model` attribution/internals audit).
