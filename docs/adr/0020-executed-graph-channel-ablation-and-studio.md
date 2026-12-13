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
