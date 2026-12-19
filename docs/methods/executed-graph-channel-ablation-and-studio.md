# Executed Graph Tracing, Channel Ablation, Checkpoint Comparison, and PyNumbra Studio

- **Modules:** [`pynumbra.models.graph`](../../src/pynumbra/models/graph.py), [`pynumbra.models.pytorch`](../../src/pynumbra/models/pytorch.py), [`pynumbra.analysis.channels`](../../src/pynumbra/analysis/channels.py), [`pynumbra.analysis.comparison`](../../src/pynumbra/analysis/comparison.py), [`pynumbra.studio`](../../src/pynumbra/studio/__init__.py), [`pynumbra.imaging.pipeline`](../../src/pynumbra/imaging/pipeline.py)
- **CLI:**
  - `pynumbra studio` (`--demo`, `--session`, `--dicom-dir`, `--series`, `--seg-series`, `--recursive`, `--case-id`, `--export-demo`, `--host`, `--port`, `--open-browser`)
  - `pynumbra rt export-slicer <directory> --out <outdir>` (`--series`, `--rtstruct-series`, `--rtdose-series`, `--seg-series`, `--recursive`, `--case-id`, `--overwrite`, `--json`)
- **ADR:** [ADR-0020](../adr/0020-executed-graph-channel-ablation-and-studio.md)
- **Primary Reference Tests:** [`tests/scientific/test_graph_channels_and_comparison.py`](../../tests/scientific/test_graph_channels_and_comparison.py), [`tests/integration/test_studio_server.py`](../../tests/integration/test_studio_server.py)

## 1. Executed vs. Static Computation Graphs

Static `torch.nn.Module` inspection lists declared submodules but cannot reveal:
- **Unexecuted branches** skipped by input-dependent `if/else` control flow (`unexecuted_modules`).
- **Weight-tied / recurrent invocations** where the same submodule runs multiple times in one forward pass (`call_index = 0, 1, ...`, reported by `ExecutedGraph.reused_modules()`).
- **Symbolic trace failures** when custom control flow cannot be traced statically by `torch.fx` (`fx_traceable = False`, emitting `fx_fallback_to_runtime_hooks`).

`trace_executed_graph(adapter, image)` attaches non-mutating PyTorch forward hooks across target modules, retains intermediate tensor references solely during the forward pass so object IDs remain unique, reconstructs producer-to-consumer `GraphEdge` connections in `execution_order`, and exports structured JSON (`to_dict()`) and `flowchart TD` diagrams (`to_mermaid()`). Adapters lacking `ModelCapability.ACTIVATIONS` fail loudly with `CapabilityError`.

## 2. Channel Diagnostics and Controlled Channel Ablation

Given an inspected layer activation tensor $A \in \mathbb{R}^{B \times C \times \dots}$:

1. **Per-Channel Health (`diagnose_layer_channels`):**
   For each finite channel slice $A_{:, c}$:
   - Exact zero fraction $f_0 = \frac{1}{|A_{:, c}|} \sum \mathbf{1}[x = 0]$.
   - Dead indicator: $f_0 \ge \text{dead\_zero\_fraction}$ (default $0.95$) OR zero-centered collapse ($|\mu_c| \le \tau$ and $\sigma_c \le \tau$, avoiding false-positive dead flags on non-zero constant channels).
   - Saturated indicator: $\max(|\min|, |\max|) \ge \text{saturation\_abs\_limit}$ (default $10^3$).
2. **Causal Channel Ablation (`run_channel_ablation`):**
   Given a `TargetSpec` scalar summary $T(\text{model}(x))$ and baseline $T_0$:
   - Temporarily overrides selected channel slices $c \in S$ in `layer_name` to either `0` (`mode="zero"`) or channel spatial mean (`mode="mean"`) via a forward hook under `torch.no_grad()`, returning $\Delta T(S) = T(x \mid \text{do}(A_S)) - T_0$.
   - Optionally evaluates `matched_random_controls` random equal-size channel subsets (`seed` fixed) to compute `control_delta_mean`, `control_delta_std`, and `delta_vs_control`.
   - Removes all hooks in `finally` without mutating model weights.

## 3. Checkpoint-vs-Checkpoint Comparison

`compare_model_adapters(adapter_a, adapter_b, image, *, output_name=None, target=None, layers=None, max_cka_samples=512)` evaluates two adapters on the identical input case:
- `prediction_max_abs_diff`, `prediction_mean_abs_diff`, and foreground Dice overlap `prediction_dice`.
- Optional scalar target shift $\Delta T = T_B - T_A$.
- Per-layer representation similarity via debiased `linear_cka` (Kornblith et al., 2019). For volumetric layers where batch size $B = 1$ and spatial positions $N_{\text{vox}} > \text{max\_cka\_samples}$, deterministic uniform stride subsampling (`np.linspace`) caps Gram matrices at `max_cka_samples` ($\le 512$ default) to guarantee bounded $O(N^2)$ memory/latency and logs a `cka_spatial_subsampled` finding.

## 4. PyNumbra Studio Architecture, `m01`–`m04` Contracts & Security Boundaries

`PyNumbra Studio` (`StudioWorkspace`, `StudioSession`, `StudioCaseBundle`, `StudioOverlay`, `create_studio_server`, `serve_studio`) is a **local-first, Python-executed** web workbench served via Python's stdlib `ThreadingHTTPServer`:
- **Zero neural computation in JS:** All forward passes, PyTorch hooks, channel ablations, spherical occlusions, multimodal branch gating, `CohortResult`, `ExecutedGraph`, checkpoint comparisons, and 2D slices are executed and serialized in Python (`/api/*`, `/api/workspace/*`, `/api/explorer/*`) and rendered onto HTML5 `<canvas>` / SVG elements in the browser.
- **No raw PHI or paths:** `StudioSession` rejects non-pseudonymous identifiers and persists deterministically via `session.json` + `.npz` volume arrays (`StudioSession.save` / `StudioSession.load`).
- **Quickstart:**
  ```sh
  # Zero-flag launch (Tab 1 provides DICOM folder scan/load, presets, and model selection):
  uv run pynumbra studio --open-browser
  # Inspect a DICOM folder (CT/MR/PT + optional RTSTRUCT/RTDOSE/SEG) directly
  # (omit --seg-series to auto-select a single SEG, pass a key/UID, or pass none to skip):
  uv run pynumbra studio --dicom-dir /path/to/dicom_study --seg-series <SEG_KEY> --recursive --case-id CASE_01
  # Export a 3D Slicer NIfTI-1 bundle directly from CLI:
  uv run pynumbra rt export-slicer /path/to/dicom_study --out /tmp/slicer_bundle --recursive --case-id CASE_01
  # Or export/reload a Studio session offline:
  uv run pynumbra studio --export-demo /tmp/studio_demo
  uv run pynumbra studio --session /tmp/studio_demo
  ```

Studio organizes all PyNumbra research workflows into seven coordinated tabs (`1. Workspace & Load` for interactive DICOM/session loading, presets, cohort append, and model switching; `2. 3-View MPR Viewer` with true 3-plane Rose/Emerald/Amber synchronized crosshairs, `GT Mask:` switching, hatched `255` unevaluated regions, physical LPS voxel readouts, and 3D Slicer bundle export; `3. Neural Explorer (Live)` with interactive SVG architecture flow, live per-channel feature maps, click-to-ablate channels, spherical occlusion probes using crop-space `(s, r, c)` coordinates, and Brain SRS Recurrence-vs-Necrosis multimodal branch switches; `4. Cohort & Triage` with `<modality>: PRESENT`/`MISSING` pills and `Evaluate Cohort & Update Provenance`; `5. Analytics & Dose/DVH`; `6. Discovery & Clinical NLP`; and `7. Checkpoints & Provenance`), backed exclusively by Python engine outputs.

### Safe Checkpoint Loading, External Adapters & Live Evaluation (`m03`)

- **Safe PyTorch state-dict loading (`load_torch_state_dict`, `PyTorchModelAdapter.from_state_dict`):** Unconditionally calls `torch.load(..., map_location=map_location, weights_only=True)` with no `weights_only=False` fallback, validates non-empty `str -> torch.Tensor` mappings before mutating module weights, catches malformed ZIP/pickle errors (including `struct.error` and `zlib.error`) as `UnsupportedInputError` without leaking raw filenames, and records `ModelSpec.checkpoint_sha256` from `sha256_file(path)`.
- **External adapter registration (`StudioWorkspace.register_adapter`):** `StudioWorkspace.__init__` accepts `adapters`, `default_model_key`, and `include_demo_adapters`. Registered adapters are validated for identifier safety and `ModelAdapter` conformance (including exact `ModelCapability` enum equality). `status_dict()` reports `is_demo_adapter`, `weights_status` (`"rule_based_demo"`, `"synthetic_untrained"`, `"external_registered"`, etc.), and `checkpoint_sha256` badges in Tab 1. Tab 3 displays a warning banner when a built-in demo adapter runs on a non-synthetic session and suppresses it for external adapters (`is_demo_adapter === false`).
- **Generalized foreground output extraction:** Explorer routes and live evaluation share a foreground extractor preferring `probabilities` → `masks` → sigmoid-converted `logits`, selecting `"seg"` when present or the first available key (supporting `output_name="output"` across `PyTorchModelAdapter` and `MonaiSlidingWindowAdapter`), tracking explicit `target_source`/`slice_source`, and failing loudly with `UnsupportedInputError` on channel-less 4D outputs during channel ablation.
- **Live cohort evaluation (`StudioWorkspace.evaluate_active_model(*, case_ids=None, threshold=0.5)` / `POST /api/workspace/evaluate`):** Updates `prediction_mask`, `error_map`, `metrics`, `session.cohort`, and appends a deterministic `RunManifest` recording `model.checkpoint_sha256`, `input_digests`, `outputs.evaluation_scope`, and `findings`. Per-case scopes distinguish `"full_volume"`, `"cropped_patch"` (emitting `Finding(code="evaluation_cropped_patch")` and marking exterior voxels `255` = `UNEVALUATED`, never `0=TN`), and `"prediction_only"` when `reference_mask` is absent (emitting `Finding(code="missing_reference_mask")` without fabricating metrics); overall `evaluation_scope` is `"full_volume"`, `"cropped_patch"`, `"mixed"`, or `"none"`. Workspace-level `case_id -> patient_id` clustering is preserved across subset and missing-reference-only runs.

### DICOM `SEG` Selection, Multi-Mask Switching, Cohort Append & 3D Slicer Export (`m02`, `m04`)

- **DICOM `SEG` & multi-mask switching:** `pynumbra studio --dicom-dir --seg-series` (series key, UID, or `"none"` opt-out) auto-selects an unambiguous single binary `SEG` series, omits ambiguous multi-`SEG` sets (`seg_series_ambiguous_omitted`), omits mismatched `FrameOfReferenceUID` files (`seg_frame_of_reference_mismatch`), and selects primary ROIs via delimiter-aware token matching (`_select_primary_roi_name`). `StudioCaseBundle.reference_masks` / `reference_mask_key` are immutable, shape-validated, persisted via `ref_mask__<idx>` `.npz` arrays + `reference_masks_meta` JSON (backward-compatible with legacy `session.json`), and queried via `mask_key` (`?mask=` / `?mask_key=`) on `slice_payload`, `voxel_payload`, `GET /api/cases/<id>/slice`, and `GET /api/cases/<id>/voxel` (HTTP 400 on unknown masks).
- **Multi-case DICOM cohort append:** `StudioWorkspace.load_dicom_directory(..., append=False, patient_id=None)` and `POST /api/workspace/load-dicom` validate `patient_id` via `validate_identifier`, reject duplicate `case_id` (`InputError`), support heterogeneous shapes and CT/MR/PT modalities, merge `manifests` and `case_manifests` (including reloaded `_cached_sections`), disambiguate DVH curve keys as `<case_id>:<roi>` (handling colon-containing ROI names), clear stale `cohort` and single-case explorer sections, keep `preset_key="dicom_study"`, and preserve `case_id -> patient_id` clustering for `evaluate_active_model`.
- **3D Slicer bundle export (`SlicerExportFn`, `export_for_slicer(..., extra_maps=...)`):** `StudioWorkspace.__init__` accepts an optional `slicer_exporter: SlicerExportFn` callback (wired from `pynumbra.cli.main` so `pynumbra.studio` stays free of `imaging/` and `pydicom`). `StudioWorkspace.export_case_for_slicer(case_id, output_dir, *, overwrite=False)` and `POST /api/workspace/export-slicer` (HTTP 422 without exporter, `can_export_slicer` in `status_dict()`) export anatomy, masks, dose, overlays, optional `prediction_mask`/`error_map`, and an identifier-free `case.manifest.json`. `export_for_slicer(..., extra_maps=...)` validates shape, `axes`, `coordinate_system`, and `affine` parity (`GeometryError` / `ContractViolationError`) and records sanitized `extra_<slug>.nii.gz` entries under `outputs.extra_maps`.

### Strict Multimodal Branch Gating, Demo Provenance & State Consistency (`UC-001`, `UC-002`, `UC-013`)

- **No silent modality fabrication (`_BrainFusionSegClsNet`, `StudioWorkspace._model_input_with_slices`):**
  - `_BrainFusionSegClsNet.forward` strictly requires 5D inputs with 4 explicit channels (`t1c_mri`, `flair_mri`, `rcbv_perfusion`, `clinical_history`), raising `ContractViolationError` otherwise instead of copying `x[:, 0:1]` or injecting `0.5` constants. When all `active_branches` are `False`, it emits a literal zero fusion tensor without invoking `t1c_enc`.
  - Branch presence is derived strictly from `bundle.modalities_present.get(k, False)` (never defaulting missing keys to `True`), additionally requiring matching overlay arrays (`key in bundle.overlays`) for `flair_mri` and `rcbv_perfusion`. Absent tensor slots are zero-filled (`np.zeros_like(crop_img.array, dtype=np.float32)`).
  - `explorer_overview` exposes `branch_present`, `branch_provenance` (`"primary_image"`, `"overlay"`, `"synthetic_broadcast_tensor"`, or `"missing"`), `branch_simulated`, and `compatible_with_case`. Tab 3 displays `MISSING/UNAVAILABLE` badges with disabled checkboxes for absent branches, labels the demo `clinical_history` constant as `SYNTHETIC DUMMY BROADCAST TENSOR (demo=0.5)`, and shows an incompatibility warning banner when zero fusion branches are present.
  - `explorer_multimodal_probe` uses actually present modalities (never all-`True`) as its baseline, refuses zero-present-branch cases with `CapabilityError` (HTTP 422), refuses unknown branch keys or absent-branch activation with `InputError` (HTTP 400), and persists user-toggled `active_branches` per case across subsequent `explorer_overview`, `explorer_layer_maps`, `explorer_ablate_channels`, `explorer_occlude_region`, and `evaluate_active_model` calls (clamped to present modalities; cleared on `switch_preset`, non-append `load_dicom_directory`, and `load_session_directory`). `evaluate_active_model` likewise returns HTTP 422 on zero-present-branch cases for `brain_multimodal_fusion`.
- **Realistic demo metrics & backward-compatible provenance (`StudioSession`):**
  - `build_demo_session()` and `build_brain_multimodal_session()` produce deterministic, non-zero dose errors (`global_mae_gy > 0`, `dvh_score_gy > 0`) and imperfect discrimination (`classification.auroc` and `survival.c_index` strictly in `[0.65, 0.96]`).
  - `StudioSession` persists `is_synthetic_demo` (`True` for built-in synthetic demos; `False` for DICOM and legacy sessions without the field) and `modality_ablation_meta` (`scope`, `case_id`, `target_name`, `target_unit`, `baseline_score`, `source`, `is_heuristic`, `is_synthetic_demo`, `note`) across `save()`/`load()`, `_replace_session_analysis()`, and `evaluate_active_model()`.
  - Tab 5 displays `SYNTHETIC DEMO` badges on demo Calibration, Risk-Coverage, DVH, Dose Evaluation, Classification, and Survival cards (absent on real DICOM sessions). Tab 6 labels single-case additive formula outputs as `Single-Case Modality Ablation (<case_id> · <target_name>)` with baseline score, unit note, and `SYNTHETIC DEMO · HEURISTIC FORMULA` badge.
- **Header & Tab 3 state sync:** Global header `#model-badge` consistently tracks `state.wsStatus.active_model_key` (showing the adapter spec name only when distinct), and Tab 3 immediately updates displayed branch checkboxes and L2 norms from `multimodal-probe` responses.

## Known Limitations & Security Model

- `trace_executed_graph`, `diagnose_layer_channels`, and `run_channel_ablation` require PyTorch hook visibility (`PyTorchModelAdapter`); prediction-only `CallableModelAdapter` / `ScikitLearnModelAdapter` / tiled `MonaiSlidingWindowAdapter` correctly raise `CapabilityError` (HTTP 422 in Studio).
- Single-volume `linear_cka` on batch size $1$ measures similarity across subsampled spatial locations within that volume rather than across an evaluation cohort of multiple patients.
- **Localhost-only security model:** Studio binds to `127.0.0.1` by default without authentication or multi-user persistence, designed for a single researcher running locally. Two explicit localhost-only write endpoints exist: `POST /api/workspace/save-session` (persisting `session.json` + `.npz` arrays) and `POST /api/workspace/export-slicer` (defaulting to `overwrite=False`). `StudioSession.load` enforces path-traversal validation on `array_file` (non-empty relative path contained inside `base_dir`, rejecting `..`, absolute paths, symlink escapes, null bytes, and non-file targets) and passes `allow_pickle=False` to `np.load`. `export_for_slicer` sanitizes `extra_maps` slugs into collision-disambiguated `extra_<slug>.nii.gz` filenames and asserts `is_relative_to(output_dir.resolve())`. There is **no** HTTP or browser-triggered `torch.load` or pickle deserialization endpoint; external checkpoints are loaded exclusively from Python via `load_torch_state_dict` / `PyTorchModelAdapter.from_state_dict` with `weights_only=True`.
