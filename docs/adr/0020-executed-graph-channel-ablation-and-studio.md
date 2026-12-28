# ADR-0020: Executed Graph Tracing, Channel Diagnostics/Ablation, and PyNumbra Studio

- **Status:** Accepted
- **Date:** 2026-12-12
- **Related:** ADR-0001, ADR-0007, ADR-0008, ADR-0014, ADR-0015, ADR-0019

## Context

`PyNumbra` aims to support deep biomedical model introspection beyond final metrics or input-level sensitivity: researchers need to distinguish static `nn.Module` definitions from actual runtime control flow, quantify dead/saturated internal channels and their causal contribution via ablation, compare checkpoints consistently in prediction and representation space, and explore cohort cases interactively in a browser UI without duplicating scientific computation outside Python.

Meanwhile, [`pyproject.toml`](../../pyproject.toml) and [`docs/architecture/dependency-strategy.md`](../architecture/dependency-strategy.md) restrict core dependencies to lightweight packages (`numpy`, `pydicom`), keeping web/ML frameworks optional or avoided.

## Decisions

1. **Runtime forward-hook executed graph tracing with non-fatal `torch.fx` check (`pynumbra.models.graph`):**
   - `trace_executed_graph` traces actual forward execution using temporary PyTorch forward hooks (recording `call_index`, `execution_order`, `parent_path`, `depth`, leaf status, parameter counts, and producer-consumer tensor `GraphEdge`s via live tensor `id()` tracking), while holding references during the pass so Python `id()` addresses are never reused.
   - It optionally attempts `torch.fx.symbolic_trace` in a non-fatal check: models with data-dependent Python branching report `fx_traceable=False`, record exact `unexecuted_modules` and `reused_modules()`, and emit a structured `fx_fallback_to_runtime_hooks` `Finding`.
   - Prediction-only adapters fail loudly with `CapabilityError`.
2. **Bounded-memory channel diagnostics & controlled channel ablation (`pynumbra.analysis.channels`):**
   - `diagnose_layer_channels` inspects layers under `PyTorchModelAdapter.inspect(..., max_retained_bytes=...)`, classifying dead channels (`zero_fraction >= dead_zero_fraction` or zero-centered collapse `|mean| <= tol` and `std <= tol`—explicitly avoiding misclassifying non-zero constant channels) and saturated channels (`max(|min|, |max|) >= saturation_abs_limit`).
   - `run_channel_ablation` measures target prediction shifts when zeroing or mean-ablating selected channel slices via temporary forward hooks under `torch.no_grad()` (with guaranteed cleanup in `finally` and zero weight mutation), optionally paired with `matched_random_controls` random equal-cardinality channel masks.
3. **Cross-checkpoint comparison with bounded CKA sampling (`pynumbra.analysis.comparison`):**
   - `compare_model_adapters` computes prediction differences (`prediction_max_abs_diff`, `prediction_mean_abs_diff`), foreground Dice overlap (`prediction_dice`), named `TargetSpec` shifts (`target_delta`), and debiased linear CKA per shared layer. When spatial activations exceed `max_cka_samples` (default `512`), deterministic linspace subsampling keeps Gram matrix memory and runtime $O(N^2)$ bounded cleanly and logs a `cka_spatial_subsampled` finding.
4. **Zero-dependency stdlib read-only PyNumbra Studio (`pynumbra.studio` & `pynumbra studio` CLI):**
   - Instead of adding `fastapi`, `uvicorn`, or `streamlit` as core runtime dependencies, `pynumbra.studio` uses Python stdlib `http.server.ThreadingHTTPServer`, `importlib.resources`, and an offline self-contained HTML5 `<canvas>`/`JS` UI (`studio/_static/index.html`) backed strictly by serialized `StudioSession` engine artifacts (`CohortResult`, `ExecutedGraph`, `ChannelDiagnosticsReport`, `ChannelAblationResult`, `CheckpointComparisonResult`, and `RunManifest`).
   - Browser JavaScript performs zero scientific math: all metrics, segmentations, CKA, ablations, and slice pixel values come from `/api/*` JSON routes, and sessions persist deterministically (`session.json` + `.npz` arrays) for headless sharing via `pynumbra studio --export-demo` and `--session`.
   - Architecture layering (`tests/unit/test_architecture.py`) enforces that `studio/` imports only inward (`core`, `artifacts`, `models`, `evaluation`, `analysis`, `errors`), never `pydicom` or `imaging/`, and never from `core`/`models`/`evaluation`/`analysis` back into `studio/`.

## Alternatives Considered

- **Rely exclusively on `torch.fx.symbolic_trace`:** Rejected because dynamic `if/for` forward control flow raises tracing errors in clinical models and cannot detect which branches executed on a specific input.
- **Require `FastAPI` + Node/React frontend:** Deferred indefinitely to keep wheel size small, offline installs trivial, zero extra security surface/dependencies, and exact parity with pure-Python artifacts.

## Consequences

- `pynumbra studio --demo` works out of the box with zero extra web dependencies (and shows full deep-graph/channel panels when `[torch]` is installed or graceful capability guidance when absent).
- `_static/index.html` is packaged directly inside `pynumbra/studio/_static/` and verified in clean wheel tests.

## Amendments (2026-12-18)

Evolution across milestones `m01`–`m04` amended the original read-only prototype design as follows while preserving zero-dependency stdlib serving and inward layering:

1. **Localhost-only write endpoints:** Studio retains single-researcher `127.0.0.1` binding without authentication, but now exposes two explicit local write routes: `POST /api/workspace/save-session` (persisting `session.json` + `.npz` arrays) and `POST /api/workspace/export-slicer` (delegating to an injected `SlicerExportFn` callback wired by `pynumbra.cli.main` with `overwrite=False` default so `pynumbra.studio` stays free of `imaging/` and `pydicom`).
2. **Security and deserialization hardening:** `StudioSession.load` validates `array_file` as a non-empty relative path strictly inside `base_dir` (rejecting `..` traversal, absolute paths, symlink escapes, null bytes, and non-file targets) and enforces `np.load(..., allow_pickle=False)`. `export_for_slicer(..., extra_maps=...)` sanitizes `extra_<slug>.nii.gz` filenames and enforces `is_relative_to(output_dir.resolve())`. External PyTorch checkpoints are loaded exclusively from Python via `load_torch_state_dict` / `PyTorchModelAdapter.from_state_dict` with unconditional `torch.load(..., weights_only=True)` and SHA-256 provenance—no browser- or HTTP-triggered `torch.load` or pickle endpoint exists.
3. **DICOM `SEG` selection and multi-mask switching:** `StudioCaseBundle` supports immutable, shape-validated `reference_masks` / `reference_mask_key` (persisted via `ref_mask__<idx>` and `reference_masks_meta`, backward-compatible with legacy sessions) with `mask_key` filtering on `/api/cases/<id>/slice` and `/api/cases/<id>/voxel`, plus `--seg-series` discovery/selection.
4. **External adapter registration and live cohort evaluation:** `StudioWorkspace.register_adapter` (and `__init__` `adapters`/`default_model_key`/`include_demo_adapters`) registers validated external `ModelAdapter` instances with explicit `is_demo_adapter`, `weights_status`, and `checkpoint_sha256` badges. `StudioWorkspace.evaluate_active_model` (`POST /api/workspace/evaluate`) computes `full_volume`, `cropped_patch` (exterior voxels marked `255` = `UNEVALUATED`, never `0=TN`), or `prediction_only` (`missing_reference_mask`) results and appends a deterministic `RunManifest` while preserving `case_id -> patient_id` clustering.
5. **Multi-case DICOM cohort append and Slicer export parity:** `StudioWorkspace.load_dicom_directory(..., append=False, patient_id=None)` appends heterogeneous CT/MR/PT cases with disambiguated `<case_id>:<roi>` DVH keys and merged manifests. `pynumbra rt export-slicer` and Studio export share `export_for_slicer(..., extra_maps=...)` with full `geometry.axes` parity and preserved `case_manifests_payload()` metadata across saved/reloaded sessions.
6. **Packaging verification:** `scripts/check_dist.py` explicitly asserts `pynumbra/studio/_static/index.html` is bundled inside the built wheel (closing the previously unverified claim in Consequences above).

## Amendments (2026-12-27) — Studio UI v2 Offline React/Vite Frontend

To deliver an accessible, maintainable, stepped dark/light research workbench across all 7 primary workflows while preserving zero new Python runtime dependencies:

1. **Build-time-only React/TypeScript/Tailwind CSS v4 frontend (`studio-ui/`):** The frontend source lives under `studio-ui/` (`Vite`, `React 19`, `TypeScript` strict mode, `Tailwind CSS v4`, `lucide-react`, and Vitest + Testing Library tests) and compiles with `base: "./"` directly into `src/pynumbra/studio/_static/` (`index.html` and `assets/*`). Node/npm is strictly **build-time only**; Python runtime serving continues via zero-dependency stdlib `http.server.ThreadingHTTPServer` in `src/pynumbra/studio/server.py` with path-traversal-safe `/assets/*` serving, explicit MIME types, and `X-Content-Type-Options: nosniff`.
2. **Zero external CDN requests & zero frontend math:** All icons, styles, and scripts are bundled locally for offline/air-gapped environments. All scientific computations (metrics, survival curves, CIs, DVHs, CKA, ablations, occlusions, attributions, and slice arrays) stay strictly in Python; TypeScript helpers perform presentation formatting, sorting, colormap lookup, and canvas/SVG layout only.
3. **7 dedicated interactive views (retiring `SectionFallbackView`):** Studio UI v2 ships dedicated components for `Overview`, `3-View MPR` (imperative HTML5 `<canvas>` with LPS readout, multi-mask/SEG/RTDOSE/error overlays, hatched `255` unevaluated regions, and 3D Slicer export), `Neural Explorer` (adapter switcher, capability badges, executed graph SVG, layer feature maps, channel ablation, spherical occlusion, and multimodal branch gating), `Cohort & Integrity` (Track A audit, sortable sticky-header sample table, live `Evaluate Cohort`), `Survival & Analytics` (Okabe-Ito color-blind-safe palette + distinct stroke patterns, `ResizeObserver`-sized SVGs, step-`"pre"` PR curve with prevalence baseline, Y-clipped Binary/Survival DCA, compact horizontal KM at-risk matrix, and `SYNTHETIC DEMO` provenance badges), `Discovery & NLP` (PCA scatter with label collision avoidance, cluster stability ARI, modality coverage matrix, heuristic-badged ablation, privacy-safe NLP claim/span audit), and `Models & Provenance` (registered adapters, live checkpoint comparison, structured `RunManifest` table with raw JSON toggle, and session save/load).
4. **Additional read-only browse helper:** `GET /api/workspace/browse` accepts an optional `?include_files=1` flag (`browse_local_directory(..., include_tabular_files=True)`) returning non-hidden `.csv` / `.json` filenames (without reading file contents) so the CSV Cohort tab's `Browse` button can select tabular cohort files cleanly.
