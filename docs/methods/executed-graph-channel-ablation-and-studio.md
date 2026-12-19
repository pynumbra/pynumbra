# Executed Graph Tracing, Channel Ablation, Checkpoint Comparison, and PyNumbra Studio

- **Modules:** [`pynumbra.models.graph`](../../src/pynumbra/models/graph.py), [`pynumbra.analysis.channels`](../../src/pynumbra/analysis/channels.py), [`pynumbra.analysis.comparison`](../../src/pynumbra/analysis/comparison.py), [`pynumbra.studio`](../../src/pynumbra/studio/__init__.py)
- **CLI:** `pynumbra studio` (`--demo`, `--session`, `--export-demo`, `--host`, `--port`, `--open-browser`)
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

## 4. PyNumbra Studio Architecture & Privacy Boundaries

`PyNumbra Studio` (`StudioWorkspace`, `StudioSession`, `StudioCaseBundle`, `create_studio_server`, `serve_studio`) is a **local-first, Python-executed** web workbench served via Python's stdlib `ThreadingHTTPServer`:
- **Zero neural computation in JS:** All forward passes, PyTorch hooks, channel ablations, spherical occlusions, multimodal branch gating, `CohortResult`, `ExecutedGraph`, checkpoint comparisons, and 2D slices are executed and serialized in Python (`/api/*`, `/api/workspace/*`, `/api/explorer/*`) and rendered onto HTML5 `<canvas>` / SVG elements in the browser.
- **No raw PHI or paths:** `StudioSession` rejects non-pseudonymous identifiers and persists deterministically via `session.json` + `.npz` volume arrays (`StudioSession.save` / `StudioSession.load`).
- **Quickstart:**
  ```sh
  # Zero-flag launch (Tab 1 provides DICOM folder scan/load, presets, and model selection):
  uv run pynumbra studio --open-browser
  # Inspect a DICOM folder (CT + optional RTSTRUCT/RTDOSE) directly:
  uv run pynumbra studio --dicom-dir /path/to/dicom_study --recursive
  # Or export offline for inspection:
  uv run pynumbra studio --export-demo /tmp/studio_demo
  uv run pynumbra studio --session /tmp/studio_demo
  ```

Studio organizes all PyNumbra research workflows into seven coordinated tabs (`1. Workspace & Load` for interactive DICOM/session loading, presets, and model switching; `2. 3-View MPR Viewer` with true 3-plane Rose/Emerald/Amber synchronized crosshairs and physical LPS voxel readouts; `3. Neural Explorer (Live)` with interactive SVG architecture flow, live per-channel feature maps, click-to-ablate channels, spherical occlusion probes, and Brain SRS Recurrence-vs-Necrosis multimodal branch switches; `4. Channels & Interventions`; `5. Analytics & Dose/DVH`; `6. Discovery & Clinical NLP`; and `7. Checkpoints & Provenance`), backed exclusively by Python engine outputs.

## Known Limitations

- `trace_executed_graph`, `diagnose_layer_channels`, and `run_channel_ablation` require PyTorch hook visibility (`PyTorchModelAdapter`); prediction-only `CallableModelAdapter` / `ScikitLearnModelAdapter` / tiled `MonaiSlidingWindowAdapter` correctly raise `CapabilityError`.
- Single-volume `linear_cka` on batch size $1$ measures similarity across subsampled spatial locations within that volume rather than across an evaluation cohort of multiple patients.
- Studio intentionally omits authentication, multi-user persistence, and write endpoints because it is designed solely as a single-researcher local analysis view on `127.0.0.1`.
