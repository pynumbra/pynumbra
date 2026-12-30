import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "@/App";
import type {
  ExplorerOverviewPayload,
  OverviewPayload,
  SlicePayload,
  TabularPayload,
  VoxelPayload,
  WorkspaceStatusPayload,
} from "@/lib/types";
import { ModelsProvenanceView } from "@/views/ModelsProvenanceView";
import { MprView } from "@/views/MprView";
import { NeuralExplorerView } from "@/views/NeuralExplorerView";

function createDeferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makeSlice(
  plane: "axial" | "coronal" | "sagittal",
  index: number,
  shape: [number, number, number] = [10, 100, 100],
): SlicePayload {
  const height = plane === "axial" ? shape[1] : shape[0];
  const width = plane === "sagittal" ? shape[1] : shape[2];
  return {
    case_id: "CASE_01",
    plane,
    index,
    max_index: (plane === "axial" ? shape[0] : plane === "coronal" ? shape[1] : shape[2]) - 1,
    stride: 1,
    stride_r: 1,
    stride_c: 1,
    shape_3d: shape,
    spacing_mm: [1, 1, 1],
    height,
    width,
    pixel_aspect: 1,
    physical_width_mm: width,
    physical_height_mm: height,
    flip_vertical: false,
    intensity_unit: "HU",
    volume_min: -1000,
    volume_max: 1000,
    image: Array.from({ length: height }, () => Array.from({ length: width }, () => 0)),
    reference_mask: null,
    reference_mask_key: null,
    prediction_mask: null,
    error_map: null,
    overlay_key: null,
    overlay_meta: null,
    overlay_map: null,
    overlay_label: "",
    overlay_min: null,
    overlay_max: null,
  };
}

function makeVoxel(s: number, r: number, c: number): VoxelPayload {
  return {
    case_id: "CASE_01",
    voxel_index: [s, r, c],
    lps_mm: [c, r, s],
    coordinate_system: "LPS",
    intensity: 42,
    intensity_unit: "HU",
    reference_mask_key: null,
    in_reference_mask: false,
    in_prediction_mask: false,
    error_code: 0,
    overlays: {},
  };
}

function makeOverview(title: string, caseId = "CASE_01"): OverviewPayload {
  return {
    title,
    is_synthetic_demo: true,
    session_mode: "imaging",
    has_imaging: true,
    n_cases: 1,
    has_tabular: false,
    n_tabular_samples: 0,
    cases: [
      {
        case_id: caseId,
        subgroup: "Group A",
        shape: [10, 100, 100],
        spacing_mm: [2.0, 1.0, 1.0],
        coordinate_system: "LPS",
        intensity_unit: "HU",
        modalities_present: { ct: true },
        initial_crosshair: { s: 5, r: 50, c: 50 },
      },
    ],
    model_spec: { name: "demo_model", framework: "pytorch" },
    has_cohort: true,
    has_graph: true,
    has_channels: true,
    has_comparison: false,
    has_analytics: false,
    has_interventions: false,
    has_discovery: false,
    has_nlp: false,
    n_manifests: 1,
    n_case_manifests: 1,
  };
}

function makeStatus(presetKey = "preset_a"): WorkspaceStatusPayload {
  return {
    preset_key: presetKey,
    session_mode: "imaging",
    has_imaging: true,
    available_presets: [
      { key: "preset_a", label: "Preset A", description: "First synthetic preset" },
      { key: "preset_b", label: "Preset B", description: "Second synthetic preset" },
    ],
    active_model_key: "model_a",
    active_model_compatible: true,
    available_models: [
      {
        key: "model_a",
        name: "Model A",
        framework: "pytorch",
        capabilities: ["predict", "activations"],
        weights_status: "demo",
        is_demo_adapter: true,
        checkpoint_sha256: null,
        is_multimodal: false,
        output_names: ["prob"],
      },
      {
        key: "model_b",
        name: "Model B",
        framework: "pytorch",
        capabilities: ["predict", "activations"],
        weights_status: "demo",
        is_demo_adapter: true,
        checkpoint_sha256: null,
        is_multimodal: false,
        output_names: ["prob"],
      },
      {
        key: "model_c",
        name: "Model C",
        framework: "pytorch",
        capabilities: ["predict", "activations"],
        weights_status: "demo",
        is_demo_adapter: true,
        checkpoint_sha256: null,
        is_multimodal: false,
        output_names: ["prob"],
      },
    ],
    can_scan_dicom: true,
    can_export_slicer: true,
    can_load_tabular: true,
    has_torch: true,
    local_data_hints: [],
    local_tabular_hints: [],
  };
}

function makeExplorerOverview(caseId: string, modelKey: string): ExplorerOverviewPayload {
  return {
    case_id: caseId,
    model_key: modelKey,
    model_spec: { name: modelKey, framework: "pytorch", task: "segmentation" },
    is_multimodal: false,
    modalities_present: { ct: true },
    branch_present: null,
    branch_provenance: null,
    branch_simulated: null,
    compatible_with_case: true,
    active_branches: null,
    branch_norms: null,
    cls_probs: null,
    crop_shape: [4, 8, 8],
    was_cropped: false,
    slice_index: 2,
    max_slice_index: 3,
    input_slice: [[0]],
    baseline_prob_slice: [[0.5]],
    baseline_mean_prob: 0.5,
    executed_graph: null,
    layers: [],
  };
}

function makeTabular(subgroups: string[]): TabularPayload {
  return {
    format: "csv",
    cohort_name: "cohort_demo",
    n_samples: subgroups.length,
    n_patients: subgroups.length,
    n_features_total: 4,
    time_unit: "months",
    modalities: [{ name: "clinical", n_features: 4, n_samples: subgroups.length, missing_fraction: 0 }],
    rows: subgroups.map((sg, idx) => ({
      case_id: `ROW_${idx + 1}`,
      patient_id: `PT_${idx + 1}`,
      subgroup: sg,
      event_time: 10 + idx,
      event_observed: idx % 2,
      label: idx % 2,
      score: 0.5,
      n_missing_features: 0,
      n_total_features: 4,
      missing_fraction: 0,
      modality_missing: { clinical: 0 },
    })),
    findings: [],
  };
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("AUD-23: stale React state and out-of-order async races", () => {
  it("guards App workspace reloads with reloadSeqRef so an older response cannot overwrite a newer one", async () => {
    const user = userEvent.setup();
    let overviewCallCount = 0;
    const reload1Overview = createDeferred<Response>();
    const reload2Overview = createDeferred<Response>();

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/overview") {
        overviewCallCount += 1;
        if (overviewCallCount === 1) {
          return new Response(JSON.stringify(makeOverview("Initial Workspace")), { status: 200 });
        }
        if (overviewCallCount === 2) {
          return reload1Overview.promise;
        }
        return reload2Overview.promise;
      }
      if (url === "/api/workspace/status") {
        return new Response(JSON.stringify(makeStatus()), { status: 200 });
      }
      if (url === "/api/tabular" || url === "/api/cohort" || url === "/api/imaging-audit" || url === "/api/comparison" || url === "/api/nlp") {
        return new Response("null", { status: 200 });
      }
      if (url === "/api/analytics") {
        return new Response("{}", { status: 200 });
      }
      if (url === "/api/manifests") {
        return new Response("[]", { status: 200 });
      }
      if (url === "/api/discovery") {
        return new Response(JSON.stringify({ failure_discovery: null, representation_points: [], modality_columns: [] }), { status: 200 });
      }
      if (url === "/api/workspace/run-model") {
        return new Response(JSON.stringify(makeExplorerOverview("CASE_01", "model_b")), { status: 200 });
      }
      return new Response("{}", { status: 200 });
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Initial Workspace" })).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Models & Provenance/i }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Models & Provenance" })).toBeInTheDocument();
    });

    // Trigger reload #1 via Set Active (leaves overviewCallCount === 2 pending)
    const setActiveButtons = screen.getAllByRole("button", { name: /Set Active/i });
    await user.click(setActiveButtons[0]!);
    await waitFor(() => {
      expect(overviewCallCount).toBe(2);
    });

    // Trigger reload #2 via Load Data modal preset switch (overviewCallCount === 3)
    await user.click(screen.getByRole("button", { name: /Load Data/i }));
    const presetButton = await screen.findByRole("button", { name: /^Load Preset$/i });
    await user.click(presetButton);
    await waitFor(() => {
      expect(overviewCallCount).toBe(3);
    });

    // Resolve reload #2 FIRST (latest)
    await act(async () => {
      reload2Overview.resolve(
        new Response(JSON.stringify(makeOverview("Latest Workspace B")), { status: 200 }),
      );
    });

    await user.click(screen.getByRole("button", { name: /Overview/i }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Latest Workspace B" })).toBeInTheDocument();
    });

    // Now resolve stale reload #1 AFTER reload #2 — must NOT clobber latest state
    await act(async () => {
      reload1Overview.resolve(
        new Response(JSON.stringify(makeOverview("Stale Workspace A")), { status: 200 }),
      );
    });

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Latest Workspace B" })).toBeInTheDocument();
    });
    expect(screen.queryByRole("heading", { name: "Stale Workspace A" })).not.toBeInTheDocument();
  });

  it("remounts CohortView on dataset reload so evalResult and subgroupFilter reset", async () => {
    const user = userEvent.setup();
    let currentDataset: "A" | "B" = "A";

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/overview") {
        return new Response(
          JSON.stringify(makeOverview(currentDataset === "A" ? "Dataset A" : "Dataset B")),
          { status: 200 },
        );
      }
      if (url === "/api/workspace/status") {
        return new Response(JSON.stringify(makeStatus(currentDataset === "A" ? "preset_a" : "preset_b")), { status: 200 });
      }
      if (url === "/api/tabular") {
        return new Response(
          JSON.stringify(
            currentDataset === "A"
              ? makeTabular(["Alpha", "Beta"])
              : makeTabular(["Gamma", "Delta"]),
          ),
          { status: 200 },
        );
      }
      if (url === "/api/workspace/evaluate") {
        return new Response(
          JSON.stringify({
            model_key: "model_a",
            evaluation_scope: "full_volume",
            n_requested: 1,
            n_evaluated_full: 1,
            n_evaluated_cropped: 0,
            n_missing_reference: 0,
            case_scopes: { CASE_01: "full_volume" },
            cohort: null,
            findings: [],
          }),
          { status: 200 },
        );
      }
      if (url === "/api/workspace/preset") {
        currentDataset = "B";
        return new Response(JSON.stringify(makeStatus("preset_b")), { status: 200 });
      }
      if (url === "/api/cohort" || url === "/api/imaging-audit" || url === "/api/nlp") {
        return new Response("null", { status: 200 });
      }
      if (url === "/api/analytics") {
        return new Response("{}", { status: 200 });
      }
      if (url === "/api/manifests") {
        return new Response("[]", { status: 200 });
      }
      if (url === "/api/discovery") {
        return new Response(JSON.stringify({ failure_discovery: null, representation_points: [], modality_columns: [] }), { status: 200 });
      }
      return new Response("{}", { status: 200 });
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Dataset A" })).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Cohort/i }));
    const subgroupSelect = await screen.findByLabelText("Filter by subgroup");
    await user.selectOptions(subgroupSelect, "Alpha");
    expect(subgroupSelect).toHaveValue("Alpha");

    await user.click(screen.getByTestId("btn-evaluate-cohort"));
    await waitFor(() => {
      expect(screen.getByText(/Evaluated 1 case\(s\):/i)).toBeInTheDocument();
      expect(screen.getByTestId("cohort-eval-scope-badge")).toHaveTextContent(
        "scope: full_volume",
      );
    });

    // Switch dataset via Load Data modal (increments datasetReloadToken)
    await user.click(screen.getByRole("button", { name: /Load Data/i }));
    const presetButton = await screen.findByRole("button", { name: /^Load Preset$/i });
    await user.click(presetButton);

    await waitFor(() => {
      const nextSubgroupSelect = screen.getByLabelText("Filter by subgroup");
      expect(nextSubgroupSelect).toHaveValue("__all__");
      expect(screen.queryByText(/Evaluated 1 case\(s\):/i)).not.toBeInTheDocument();
      expect(screen.queryByTestId("cohort-eval-scope-badge")).not.toBeInTheDocument();
    });
  });

  it("resets ModelsProvenanceView transient notices and expanded manifest state when datasetReloadToken increments", async () => {
    const user = userEvent.setup();
    const manifest = {
      workflow: "segmentation_eval",
      scope: "cohort",
      model_name: "model_a",
      findings: [],
      timestamp: "2026-01-01T00:00:00Z",
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/comparison") {
        return new Response("null", { status: 200 });
      }
      if (url === "/api/workspace/export-slicer") {
        return new Response(JSON.stringify({ case_id: "CASE_01", output_dir: "/tmp/out" }), { status: 200 });
      }
      if (url === "/api/workspace/save-session") {
        return new Response(JSON.stringify({ saved_path: "/tmp/my_session" }), { status: 200 });
      }
      if (url === "/api/workspace/evaluate") {
        return new Response(JSON.stringify({ error: "Eval failed mock" }), { status: 500 });
      }
      return new Response("{}", { status: 200 });
    });

    const props = {
      overview: makeOverview("Dataset A"),
      status: makeStatus("preset_a"),
      manifests: [manifest],
      hasImaging: true,
      onWorkspaceUpdated: vi.fn(async () => undefined),
      onDatasetReload: vi.fn(async () => undefined),
    };

    const { rerender } = render(<ModelsProvenanceView {...props} datasetReloadToken={0} />);

    // Expand manifest JSON and raw JSON view
    await user.click(screen.getByRole("button", { name: /^JSON$/i }));
    await user.click(screen.getByRole("button", { name: /Toggle Raw JSON/i }));
    expect(screen.getByRole("button", { name: /Hide Raw JSON/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Hide$/i })).toBeInTheDocument();

    // Create transient notices: save session msg, slicer export msg, eval error
    await user.type(screen.getByLabelText("Session directory path"), "/tmp/my_session");
    await user.click(screen.getByRole("button", { name: /^Save$/i }));
    await waitFor(() => {
      expect(screen.getByText(/Saved session to folder "my_session"/i)).toBeInTheDocument();
    });

    await user.type(screen.getByLabelText("Slicer export directory"), "/tmp/out");
    await user.click(screen.getByTestId("btn-models-export-slicer"));
    await waitFor(() => {
      expect(screen.getByText(/Exported 3D Slicer bundle for CASE_01/i)).toBeInTheDocument();
    });

    await user.click(screen.getByTestId("btn-models-evaluate"));
    await waitFor(() => {
      expect(screen.getByText(/Eval failed mock/i)).toBeInTheDocument();
    });

    // Bump datasetReloadToken -> all transient notices and manifest expansions reset
    rerender(<ModelsProvenanceView {...props} datasetReloadToken={1} />);

    await waitFor(() => {
      expect(screen.queryByText(/Saved session to folder "my_session"/i)).not.toBeInTheDocument();
      expect(screen.queryByText(/Exported 3D Slicer bundle for CASE_01/i)).not.toBeInTheDocument();
      expect(screen.queryByText(/Eval failed mock/i)).not.toBeInTheDocument();
      expect(screen.getByRole("button", { name: /^JSON$/i })).toBeInTheDocument();
      expect(screen.getByRole("button", { name: /Toggle Raw JSON/i })).toBeInTheDocument();
    });
  });

  it("guards NeuralExplorerView model switches with modelReqSeqRef and disables select while loading", async () => {
    const reqB = createDeferred<Response>();
    const reqC = createDeferred<Response>();

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith("/api/explorer/overview")) {
        return new Response(JSON.stringify(makeExplorerOverview("CASE_01", "model_a")), { status: 200 });
      }
      if (url === "/api/workspace/run-model") {
        const body = JSON.parse(String(init?.body ?? "{}")) as { model_key?: string };
        if (body.model_key === "model_b") return reqB.promise;
        if (body.model_key === "model_c") return reqC.promise;
      }
      return new Response("{}", { status: 200 });
    });

    render(
      <NeuralExplorerView
        overview={makeOverview("Dataset A")}
        status={makeStatus("preset_a")}
        hasImaging={true}
        datasetReloadToken={0}
        onOpenLoadData={vi.fn()}
      />,
    );

    const select = await screen.findByTestId("neural-model-select");
    await waitFor(() => {
      expect(select).toHaveValue("model_a");
      expect(select).toBeEnabled();
    });

    // Switch to model_b (slow request) -> select must disable while loading
    fireEvent.change(select, { target: { value: "model_b" } });
    await waitFor(() => {
      expect(select).toBeDisabled();
    });

    // Simulate overlapping/out-of-order switch to model_c
    fireEvent.change(select, { target: { value: "model_c" } });

    // Resolve model_c FIRST (latest)
    await act(async () => {
      reqC.resolve(
        new Response(JSON.stringify(makeExplorerOverview("CASE_01", "model_c")), { status: 200 }),
      );
    });

    await waitFor(() => {
      expect(select).toHaveValue("model_c");
      expect(select).toBeEnabled();
    });

    // Now resolve stale model_b AFTER model_c — must NOT clobber model_c
    await act(async () => {
      reqB.resolve(
        new Response(JSON.stringify(makeExplorerOverview("CASE_01", "model_b")), { status: 200 }),
      );
    });

    await waitFor(() => {
      expect(select).toHaveValue("model_c");
    });
  });
});

describe("AUD-24: MprView per-plane slice effects, AbortSignal, and rAF drag coalescing", () => {
  it("does not re-fetch axial when dragging on axial canvas, coalesces mousemove via rAF, and aborts superseded requests", async () => {
    const rafQueue: FrameRequestCallback[] = [];
    let nextRafId = 1;
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      rafQueue.push(cb);
      return nextRafId++;
    });
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => {
      // Queue flushed manually in test
    });

    const recorded: Array<{ url: string; plane: string | null; signal: AbortSignal | null }> = [];
    let holdCoronalPending = false;
    const heldCoronal: Array<{ deferred: ReturnType<typeof createDeferred<Response>>; signal: AbortSignal | null }> = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      const parsed = new URL(url, "http://127.0.0.1");
      const signal = init?.signal ?? null;

      if (parsed.pathname.endsWith("/slice")) {
        const plane = parsed.searchParams.get("plane") as "axial" | "coronal" | "sagittal";
        const idx = Number(parsed.searchParams.get("index") ?? "0");
        recorded.push({ url, plane, signal });
        if (holdCoronalPending && plane === "coronal") {
          const deferred = createDeferred<Response>();
          heldCoronal.push({ deferred, signal });
          return deferred.promise;
        }
        return new Response(JSON.stringify(makeSlice(plane, idx)), { status: 200 });
      }
      if (parsed.pathname.endsWith("/voxel")) {
        const s = Number(parsed.searchParams.get("s") ?? "0");
        const r = Number(parsed.searchParams.get("r") ?? "0");
        const c = Number(parsed.searchParams.get("c") ?? "0");
        recorded.push({ url, plane: "voxel", signal });
        return new Response(JSON.stringify(makeVoxel(s, r, c)), { status: 200 });
      }
      return new Response("{}", { status: 200 });
    });

    const { unmount } = render(
      <MprView
        overview={makeOverview("MPR Perf Test")}
        status={makeStatus("preset_a")}
        hasImaging={true}
        onOpenLoadData={vi.fn()}
      />,
    );

    // Wait for initial 3-plane + voxel load
    await waitFor(() => {
      expect(recorded.filter((r) => r.plane === "axial")).toHaveLength(1);
      expect(recorded.filter((r) => r.plane === "coronal")).toHaveLength(1);
      expect(recorded.filter((r) => r.plane === "sagittal")).toHaveLength(1);
    });
    expect(recorded.every((r) => r.signal instanceof AbortSignal)).toBe(true);

    const axialCanvas = screen.getByLabelText("Axial slice canvas");
    vi.spyOn(axialCanvas, "getBoundingClientRect").mockReturnValue({
      left: 0,
      top: 0,
      width: 100,
      height: 100,
      right: 100,
      bottom: 100,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    });

    recorded.length = 0;

    // Start dragging on axial canvas (initial mouseDown triggers immediate update to (5,20,20))
    fireEvent.mouseDown(axialCanvas, { clientX: 20, clientY: 20 });
    await waitFor(() => {
      expect(recorded.filter((r) => r.plane === "coronal")).toHaveLength(1);
      expect(recorded.filter((r) => r.plane === "sagittal")).toHaveLength(1);
    });
    expect(recorded.filter((r) => r.plane === "axial")).toHaveLength(0);

    // Rapid mouseMove drag updates — must coalesce into a single rAF callback
    recorded.length = 0;
    holdCoronalPending = true;
    fireEvent.mouseMove(axialCanvas, { clientX: 30, clientY: 30 });
    fireEvent.mouseMove(axialCanvas, { clientX: 40, clientY: 40 });
    fireEvent.mouseMove(axialCanvas, { clientX: 60, clientY: 60 });

    // Before rAF fires, zero slice fetches should have been triggered
    expect(rafQueue).toHaveLength(1);
    expect(recorded).toHaveLength(0);

    // Flush rAF -> only final position (5,60,60) triggers coronal+sagittal; axial NOT refetched!
    act(() => {
      const cb = rafQueue.shift()!;
      cb(16);
    });

    await waitFor(() => {
      expect(heldCoronal).toHaveLength(1);
      expect(recorded.filter((r) => r.plane === "coronal")).toHaveLength(1);
      expect(recorded.filter((r) => r.plane === "sagittal")).toHaveLength(1);
    });
    expect(recorded.filter((r) => r.plane === "axial")).toHaveLength(0);
    expect(recorded.find((r) => r.plane === "coronal")?.url).toContain("index=60");
    expect(recorded.find((r) => r.plane === "sagittal")?.url).toContain("index=60");

    // Drag to (5,80,80) while coronal request #1 is still pending -> #1 MUST be aborted!
    fireEvent.mouseMove(axialCanvas, { clientX: 80, clientY: 80 });
    act(() => {
      const cb = rafQueue.shift()!;
      cb(32);
    });

    await waitFor(() => {
      expect(heldCoronal).toHaveLength(2);
    });
    expect(heldCoronal[0]!.signal?.aborted).toBe(true);
    expect(heldCoronal[1]!.signal?.aborted).toBe(false);
    expect(recorded.filter((r) => r.plane === "axial")).toHaveLength(0);

    fireEvent.mouseUp(axialCanvas);

    // Unmounting must abort any remaining in-flight request
    unmount();
    expect(heldCoronal[1]!.signal?.aborted).toBe(true);
  });
});

describe("AUD-40: MprView non-passive native wheel listener", () => {
  it("attaches { passive: false } wheel listeners, calls preventDefault(), scrolls slice, and cleans up on unmount", async () => {
    const attached: Array<{ target: EventTarget; options: AddEventListenerOptions | boolean | undefined }> = [];
    const removed: EventTarget[] = [];

    const origAdd = EventTarget.prototype.addEventListener;
    const origRemove = EventTarget.prototype.removeEventListener;
    vi.spyOn(EventTarget.prototype, "addEventListener").mockImplementation(function (
      this: EventTarget,
      type: string,
      listener: EventListenerOrEventListenerObject | null,
      options?: AddEventListenerOptions | boolean,
    ) {
      if (type === "wheel") {
        attached.push({ target: this, options });
      }
      return origAdd.call(this, type, listener, options);
    });
    vi.spyOn(EventTarget.prototype, "removeEventListener").mockImplementation(function (
      this: EventTarget,
      type: string,
      listener: EventListenerOrEventListenerObject | null,
      options?: EventListenerOptions | boolean,
    ) {
      if (type === "wheel") {
        removed.push(this);
      }
      return origRemove.call(this, type, listener, options);
    });

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      const parsed = new URL(url, "http://127.0.0.1");
      if (parsed.pathname.endsWith("/slice")) {
        const plane = parsed.searchParams.get("plane") as "axial" | "coronal" | "sagittal";
        const idx = Number(parsed.searchParams.get("index") ?? "0");
        return new Response(JSON.stringify(makeSlice(plane, idx)), { status: 200 });
      }
      if (parsed.pathname.endsWith("/voxel")) {
        return new Response(
          JSON.stringify(
            makeVoxel(
              Number(parsed.searchParams.get("s") ?? "0"),
              Number(parsed.searchParams.get("r") ?? "0"),
              Number(parsed.searchParams.get("c") ?? "0"),
            ),
          ),
          { status: 200 },
        );
      }
      return new Response("{}", { status: 200 });
    });

    const { unmount } = render(
      <MprView
        overview={makeOverview("Wheel Test")}
        status={makeStatus("preset_a")}
        hasImaging={true}
        onOpenLoadData={vi.fn()}
      />,
    );

    const axialViewport = await screen.findByTestId("mpr-viewport-axial");
    const coronalViewport = screen.getByTestId("mpr-viewport-coronal");
    const sagittalViewport = screen.getByTestId("mpr-viewport-sagittal");

    for (const vp of [axialViewport, coronalViewport, sagittalViewport]) {
      const entry = attached.find((a) => a.target === vp);
      expect(entry).toBeDefined();
      expect(entry?.options).toEqual({ passive: false });
    }

    const axialSlider = screen.getByLabelText("Axial slice index") as HTMLInputElement;
    expect(axialSlider.value).toBe("5");

    const wheelDown = new WheelEvent("wheel", { deltaY: 120, cancelable: true, bubbles: true });
    act(() => {
      axialViewport.dispatchEvent(wheelDown);
    });
    expect(wheelDown.defaultPrevented).toBe(true);
    expect(axialSlider.value).toBe("6");

    const wheelUp = new WheelEvent("wheel", { deltaY: -120, cancelable: true, bubbles: true });
    act(() => {
      axialViewport.dispatchEvent(wheelUp);
    });
    expect(wheelUp.defaultPrevented).toBe(true);
    expect(axialSlider.value).toBe("5");

    unmount();
    expect(removed).toContain(axialViewport);
    expect(removed).toContain(coronalViewport);
    expect(removed).toContain(sagittalViewport);
  });
});
