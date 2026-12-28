import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "@/App";
import { LoadDataModal } from "@/components/LoadDataModal";
import { renderMprPlaneCanvas } from "@/lib/mprCanvas";
import type {
  ExplorerOverviewPayload,
  OverviewPayload,
  SlicePayload,
  TabularPayload,
  VoxelPayload,
  WorkspaceStatusPayload,
} from "@/lib/types";
import { MprView } from "@/views/MprView";
import { NeuralExplorerView } from "@/views/NeuralExplorerView";

function mockCanvas2dContext() {
  const strokeSpy = vi.fn();
  const beginPathSpy = vi.fn();
  const moveToSpy = vi.fn();
  const lineToSpy = vi.fn();
  const putImageDataSpy = vi.fn();
  const fakeCtx = {
    createImageData: (w: number, h: number) => ({
      width: w,
      height: h,
      data: new Uint8ClampedArray(w * h * 4),
    }),
    putImageData: putImageDataSpy,
    save: vi.fn(),
    restore: vi.fn(),
    beginPath: beginPathSpy,
    moveTo: moveToSpy,
    lineTo: lineToSpy,
    stroke: strokeSpy,
    globalAlpha: 1,
    lineWidth: 1,
    strokeStyle: "#ffffff",
  } as unknown as CanvasRenderingContext2D;

  const getContextSpy = vi
    .spyOn(HTMLCanvasElement.prototype, "getContext")
    .mockReturnValue(fakeCtx);

  return { strokeSpy, beginPathSpy, moveToSpy, lineToSpy, putImageDataSpy, getContextSpy };
}

function makeSlice(plane: "axial" | "coronal" | "sagittal", index: number): SlicePayload {
  return {
    case_id: "DICOM_01",
    plane,
    index,
    max_index: 9,
    stride: 1,
    stride_r: 1,
    stride_c: 1,
    shape_3d: [10, 20, 30],
    spacing_mm: [2.0, 1.0, 1.0],
    height: plane === "axial" ? 20 : 10,
    width: plane === "sagittal" ? 20 : 30,
    pixel_aspect: 1,
    physical_height_mm: plane === "axial" ? 20 : 20,
    physical_width_mm: plane === "sagittal" ? 20 : 30,
    flip_vertical: false,
    intensity_unit: "HU",
    volume_min: -1000,
    volume_max: 500,
    image: Array.from({ length: plane === "axial" ? 20 : 10 }, () =>
      Array.from({ length: plane === "sagittal" ? 20 : 30 }, () => 40),
    ),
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
    case_id: "DICOM_01",
    voxel_index: [s, r, c],
    lps_mm: [c * 1.0, r * 1.0, s * 2.0],
    coordinate_system: "LPS",
    intensity: 42.5,
    intensity_unit: "HU",
    reference_mask_key: null,
    in_reference_mask: false,
    in_prediction_mask: false,
    error_code: 0,
    overlays: {},
  };
}

const BASE_STATUS: WorkspaceStatusPayload = {
  preset_key: "dicom_study",
  session_mode: "imaging",
  has_imaging: true,
  available_presets: [
    { key: "rt_demo", label: "RT Thoracic Phantom", description: "Synthetic CT phantom" },
  ],
  active_model_key: "pytorch_3d_cnn",
  active_model_compatible: true,
  available_models: [
    {
      key: "pytorch_3d_cnn",
      name: "studio_3d_segnet",
      framework: "pytorch",
      capabilities: ["activations", "predict"],
      is_demo_adapter: true,
      weights_status: "untrained_demo",
      checkpoint_sha256: null,
      is_multimodal: false,
      compatible_with_session: true,
      output_names: ["seg_probs"],
    },
  ],
  can_scan_dicom: true,
  can_export_slicer: false,
  can_load_tabular: true,
  can_inspect_csv: true,
  has_torch: true,
  local_data_hints: ["/data/study_alpha", "/data/study_beta"],
  local_tabular_hints: [],
};

const PLAIN_DICOM_OVERVIEW: OverviewPayload = {
  title: "Loaded DICOM Study",
  is_synthetic_demo: false,
  session_mode: "imaging",
  has_imaging: true,
  n_cases: 1,
  has_tabular: false,
  n_tabular_samples: 0,
  cases: [
    {
      case_id: "DICOM_01",
      shape: [10, 20, 30],
      spacing_mm: [2.0, 1.0, 1.0],
      coordinate_system: "LPS",
      intensity_unit: "HU",
      initial_crosshair: { s: 4, r: 10, c: 15 },
    },
  ],
  model_spec: null,
  has_cohort: false,
  has_graph: false,
  has_channels: false,
  has_comparison: false,
  has_analytics: false,
  has_interventions: false,
  has_discovery: false,
  has_nlp: false,
  n_manifests: 0,
  n_case_manifests: 0,
};

const EXPLORER_PAYLOAD: ExplorerOverviewPayload = {
  case_id: "DICOM_01",
  model_key: "pytorch_3d_cnn",
  model_spec: { name: "studio_3d_segnet", framework: "pytorch", task: "segmentation" },
  is_multimodal: false,
  modalities_present: { ct: true },
  branch_present: null,
  branch_provenance: null,
  branch_simulated: null,
  compatible_with_case: true,
  active_branches: null,
  branch_norms: null,
  cls_probs: null,
  crop_shape: [8, 16, 16],
  was_cropped: false,
  slice_index: 3,
  max_slice_index: 7,
  input_slice: [[0.1]],
  baseline_prob_slice: [[0.5]],
  baseline_mean_prob: 0.5,
  executed_graph: {
    model_name: "studio_3d_segnet",
    trace_method: "runtime_hooks",
    fx_traceable: true,
    nodes: [
      {
        node_id: "conv1#0",
        module_name: "conv1",
        module_type: "Conv3d",
        call_index: 0,
        execution_order: 0,
        parent_path: null,
        depth: 1,
        is_leaf: true,
        param_count: 256,
        input_shapes: [[1, 1, 8, 16, 16]],
        output_shapes: [[1, 4, 8, 16, 16]],
        dtype: "float32",
      },
      {
        node_id: "conv2#0",
        module_name: "conv2",
        module_type: "Conv3d",
        call_index: 0,
        execution_order: 1,
        parent_path: null,
        depth: 1,
        is_leaf: true,
        param_count: 512,
        input_shapes: [[1, 4, 8, 16, 16]],
        output_shapes: [[1, 8, 8, 16, 16]],
        dtype: "float32",
      },
      {
        node_id: "meta_op#0",
        module_name: "meta_op",
        module_type: "Identity",
        call_index: 0,
        execution_order: 2,
        parent_path: null,
        depth: 1,
        is_leaf: true,
        param_count: 0,
        input_shapes: [[1, 8, 8, 16, 16]],
        output_shapes: [[1, 8, 8, 16, 16]],
        dtype: "float32",
      },
    ],
    edges: [
      { source: "input", target: "conv1#0", tensor_shape: [1, 1, 8, 16, 16], dtype: "float32" },
      { source: "conv1#0", target: "conv2#0", tensor_shape: [1, 4, 8, 16, 16], dtype: "float32" },
      { source: "conv2#0", target: "meta_op#0", tensor_shape: [1, 8, 8, 16, 16], dtype: "float32" },
      { source: "meta_op#0", target: "output", tensor_shape: [1, 8, 8, 16, 16], dtype: "float32" },
    ],
    reused_modules: [],
    unexecuted_modules: [],
    findings: [],
  },
  layers: [
    {
      node_id: "conv1#0",
      layer_name: "conv1",
      module_type: "Conv3d",
      call_index: 0,
      param_count: 256,
      output_shape: [1, 4, 8, 16, 16],
      n_channels: 4,
    },
    {
      node_id: "conv2#0",
      layer_name: "conv2",
      module_type: "Conv3d",
      call_index: 0,
      param_count: 512,
      output_shape: [1, 8, 8, 16, 16],
      n_channels: 8,
    },
  ],
};

function makeLayerMaps(layerName: string) {
  return {
    case_id: "DICOM_01",
    layer_name: layerName,
    slice_index: 3,
    shape: [1, 4, 8, 16, 16],
    global_min: 0,
    global_max: 2,
    channels: [
      {
        channel_index: 0,
        mean: layerName === "conv2" ? 0.88 : 0.22,
        std: 0.15,
        zero_fraction: 0.05,
        is_dead: false,
        is_saturated: false,
        slice_map: [[layerName === "conv2" ? 1.5 : 0.3]],
      },
    ],
  };
}

describe("Studio UI v2 UX Polish", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders a prominent DICOM Detected local datasets section with clear active selection highlighting", async () => {
    const user = userEvent.setup();
    render(
      <LoadDataModal
        open={true}
        onClose={vi.fn()}
        status={BASE_STATUS}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
        initialTab="dicom"
      />,
    );

    const section = screen.getByTestId("dicom-detected-datasets");
    expect(within(section).getByText("Detected local datasets")).toBeInTheDocument();
    expect(within(section).getByText("2 folders")).toBeInTheDocument();

    const alphaBtn = within(section).getByRole("button", { name: "study_alpha" });
    const betaBtn = within(section).getByRole("button", { name: "study_beta" });
    expect(alphaBtn).toHaveAttribute("aria-pressed", "false");
    expect(alphaBtn).toHaveAttribute("data-selected", "false");
    expect(within(alphaBtn).queryByText("Selected")).not.toBeInTheDocument();

    await user.click(alphaBtn);
    expect(screen.getByLabelText("DICOM Folder Path")).toHaveValue("/data/study_alpha");
    expect(alphaBtn).toHaveAttribute("aria-pressed", "true");
    expect(alphaBtn).toHaveAttribute("data-selected", "true");
    expect(alphaBtn.className).toContain("border-[var(--accent)]");
    expect(alphaBtn.className).toContain("bg-[var(--accent-muted)]");
    expect(within(alphaBtn).getByText("Selected")).toBeInTheDocument();
    expect(betaBtn).toHaveAttribute("aria-pressed", "false");

    // Trailing slash typed manually still highlights matching dataset
    const pathInput = screen.getByLabelText("DICOM Folder Path");
    await user.clear(pathInput);
    await user.type(pathInput, "/data/study_beta/");
    expect(betaBtn).toHaveAttribute("aria-pressed", "true");
    expect(betaBtn).toHaveAttribute("data-selected", "true");
    expect(alphaBtn).toHaveAttribute("aria-pressed", "false");
  });

  it("renderMprPlaneCanvas omits crosshair strokes when showCrosshairs is false", () => {
    const { strokeSpy } = mockCanvas2dContext();
    const canvas = document.createElement("canvas");
    const baseOpts = {
      baseImage: [
        [0, 10],
        [20, 30],
      ],
      windowCenter: 15,
      windowWidth: 50,
      flipVertical: false,
      referenceMask: null,
      predictionMask: null,
      errorMap: null,
      overlayMap: null,
      overlayMin: null,
      overlayMax: null,
      overlayColormap: "turbo",
      showRefMask: false,
      showPredMask: false,
      showErrorMap: false,
      showOverlay: false,
      overlayOpacity: 0.5,
      crosshairRow: 1,
      crosshairCol: 1,
      crosshairColorRow: "#e69f00",
      crosshairColorCol: "#f0e442",
    };

    renderMprPlaneCanvas(canvas, baseOpts);
    expect(strokeSpy).toHaveBeenCalledTimes(2);

    strokeSpy.mockClear();
    renderMprPlaneCanvas(canvas, { ...baseOpts, showCrosshairs: false });
    expect(strokeSpy).not.toHaveBeenCalled();
  });

  it("toggles Crosshairs visibility across all 3 MPR canvases while preserving slice and voxel readouts", async () => {
    const user = userEvent.setup();
    const { strokeSpy } = mockCanvas2dContext();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/slice?")) {
        const u = new URL(url, "http://localhost");
        const plane = (u.searchParams.get("plane") ?? "axial") as "axial" | "coronal" | "sagittal";
        const idx = Number(u.searchParams.get("index") ?? "0");
        return new Response(JSON.stringify(makeSlice(plane, idx)), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/voxel?")) {
        const u = new URL(url, "http://localhost");
        return new Response(
          JSON.stringify(
            makeVoxel(
              Number(u.searchParams.get("s")),
              Number(u.searchParams.get("r")),
              Number(u.searchParams.get("c")),
            ),
          ),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    render(
      <MprView
        overview={PLAIN_DICOM_OVERVIEW}
        status={BASE_STATUS}
        hasImaging={true}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("(4, 10, 15)")).toBeInTheDocument();
      expect(screen.getByText("(15.0, 10.0, 8.0)")).toBeInTheDocument();
      expect(strokeSpy).toHaveBeenCalled();
    });

    const toggleBtn = screen.getByTestId("mpr-toggle-crosshairs");
    expect(toggleBtn).toHaveAttribute("aria-pressed", "true");

    strokeSpy.mockClear();
    await user.click(toggleBtn);
    expect(toggleBtn).toHaveAttribute("aria-pressed", "false");
    expect(strokeSpy).not.toHaveBeenCalled();
    // Coordinates and LPS readout remain intact
    expect(screen.getByText("(4, 10, 15)")).toBeInTheDocument();
    expect(screen.getByText("(15.0, 10.0, 8.0)")).toBeInTheDocument();

    strokeSpy.mockClear();
    await user.click(toggleBtn);
    expect(toggleBtn).toHaveAttribute("aria-pressed", "true");
    // 2 strokes x 3 planes = 6 stroke calls
    expect(strokeSpy).toHaveBeenCalledTimes(6);
  });

  it("supports 3-Up Grid, Stacked, Single (with expand/restore), viewport size scaling, and accurate click-to-voxel LPS mapping", async () => {
    const user = userEvent.setup();
    mockCanvas2dContext();
    const voxelCalls: Array<[number, number, number]> = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/slice?")) {
        const u = new URL(url, "http://localhost");
        const plane = (u.searchParams.get("plane") ?? "axial") as "axial" | "coronal" | "sagittal";
        const idx = Number(u.searchParams.get("index") ?? "0");
        return new Response(JSON.stringify(makeSlice(plane, idx)), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/voxel?")) {
        const u = new URL(url, "http://localhost");
        const coords: [number, number, number] = [
          Number(u.searchParams.get("s")),
          Number(u.searchParams.get("r")),
          Number(u.searchParams.get("c")),
        ];
        voxelCalls.push(coords);
        return new Response(JSON.stringify(makeVoxel(...coords)), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("{}", { status: 404 });
    });

    render(
      <MprView
        overview={PLAIN_DICOM_OVERVIEW}
        status={BASE_STATUS}
        hasImaging={true}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("mpr-plane-axial")).toBeInTheDocument();
      expect(screen.getByText("(4, 10, 15)")).toBeInTheDocument();
    });

    const container = screen.getByTestId("mpr-planes-container");
    expect(container).toHaveAttribute("data-layout-mode", "grid");
    expect(container).toHaveAttribute("data-viewport-size", "standard");
    expect(container).toHaveClass("xl:grid-cols-3", "max-w-5xl");
    expect(screen.getByTestId("mpr-viewport-axial")).toHaveClass("h-64");

    // Switch to Wide & Full sizes
    await user.click(screen.getByTestId("mpr-size-wide"));
    expect(container).toHaveAttribute("data-viewport-size", "wide");
    expect(screen.getByTestId("mpr-viewport-axial")).toHaveClass("h-80");

    await user.click(screen.getByTestId("mpr-size-full"));
    expect(container).toHaveAttribute("data-viewport-size", "full");
    expect(container).toHaveClass("max-w-none");

    // Switch to Stacked layout (1 full-width column, all 3 planes visible)
    await user.click(screen.getByTestId("mpr-layout-stacked"));
    expect(container).toHaveAttribute("data-layout-mode", "stacked");
    expect(container).toHaveClass("grid-cols-1");
    expect(screen.getByTestId("mpr-plane-axial")).toBeInTheDocument();
    expect(screen.getByTestId("mpr-plane-coronal")).toBeInTheDocument();
    expect(screen.getByTestId("mpr-plane-sagittal")).toBeInTheDocument();

    // Verify click-to-voxel LPS mapping in Stacked layout using getBoundingClientRect()
    const axialCanvas = screen.getByLabelText("Axial slice canvas");
    vi.spyOn(axialCanvas, "getBoundingClientRect").mockReturnValue({
      left: 50,
      top: 100,
      width: 300,
      height: 200,
      right: 350,
      bottom: 300,
      x: 50,
      y: 100,
      toJSON: () => ({}),
    });
    // fx=0.2 -> col=floor(0.2*30)=6, fy=0.25 -> row=floor(0.25*20)=5
    fireEvent.mouseDown(axialCanvas, { clientX: 110, clientY: 150 });
    fireEvent.mouseUp(axialCanvas);
    await waitFor(() => {
      expect(voxelCalls[voxelCalls.length - 1]).toEqual([4, 5, 6]);
    });

    // Maximize Sagittal plane from Stacked -> Single
    await user.click(screen.getByTestId("mpr-expand-sagittal"));
    expect(container).toHaveAttribute("data-layout-mode", "single");
    expect(screen.queryByTestId("mpr-plane-axial")).not.toBeInTheDocument();
    expect(screen.getByTestId("mpr-plane-sagittal")).toBeInTheDocument();

    // Switch Single plane selector to Coronal
    await user.click(screen.getByTestId("mpr-single-plane-coronal"));
    expect(screen.queryByTestId("mpr-plane-sagittal")).not.toBeInTheDocument();
    expect(screen.getByTestId("mpr-plane-coronal")).toBeInTheDocument();

    // Click-to-voxel works inside maximized Single Coronal view
    const coronalCanvas = screen.getByLabelText("Coronal slice canvas");
    vi.spyOn(coronalCanvas, "getBoundingClientRect").mockReturnValue({
      left: 0,
      top: 0,
      width: 300,
      height: 100,
      right: 300,
      bottom: 100,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    });
    // fx=0.5 -> col=15, fy=0.2 -> slice=2 (preserves row=5 from axial click)
    fireEvent.mouseDown(coronalCanvas, { clientX: 150, clientY: 20 });
    fireEvent.mouseUp(coronalCanvas);
    await waitFor(() => {
      expect(voxelCalls[voxelCalls.length - 1]).toEqual([2, 5, 15]);
    });

    // Restore returns to previous multi-plane layout (Stacked!)
    await user.click(screen.getByTestId("mpr-restore-coronal"));
    expect(container).toHaveAttribute("data-layout-mode", "stacked");
    expect(screen.getByTestId("mpr-plane-axial")).toBeInTheDocument();
    expect(screen.getByTestId("mpr-plane-coronal")).toBeInTheDocument();
    expect(screen.getByTestId("mpr-plane-sagittal")).toBeInTheDocument();
  });

  it("supports click and keyboard inspection on ExecutedGraphSvg nodes with stale-response protection", async () => {
    const user = userEvent.setup();
    mockCanvas2dContext();
    const layerCalls: string[] = [];
    const deferred: { resolveConv1: ((res: Response) => void) | null } = { resolveConv1: null };

    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith("/api/explorer/overview")) {
        return Promise.resolve(
          new Response(JSON.stringify(EXPLORER_PAYLOAD), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url.startsWith("/api/explorer/layer")) {
        const u = new URL(url, "http://localhost");
        const layer = u.searchParams.get("layer") ?? "";
        layerCalls.push(layer);
        if (layer === "conv1" && deferred.resolveConv1 === null && layerCalls.length === 1) {
          return new Promise<Response>((resolve) => {
            deferred.resolveConv1 = resolve;
          });
        }
        return Promise.resolve(
          new Response(JSON.stringify(makeLayerMaps(layer)), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      return Promise.resolve(new Response("{}", { status: 404 }));
    });

    render(
      <NeuralExplorerView
        overview={PLAIN_DICOM_OVERVIEW}
        status={BASE_STATUS}
        hasImaging={true}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("graph-click-hint")).toBeInTheDocument();
    });

    const conv1Node = screen.getByRole("button", { name: /Inspect layer conv1/i });
    const conv2Node = screen.getByRole("button", { name: /Inspect layer conv2/i });
    const nonInspectableNode = document.querySelector('g[data-node-id="meta_op#0"]');
    const inputNode = document.querySelector('g[data-node-id="input"]');

    expect(conv1Node).toHaveAttribute("data-clickable", "true");
    expect(conv1Node).toHaveAttribute("tabindex", "0");
    expect(nonInspectableNode).toHaveAttribute("data-clickable", "false");
    expect(nonInspectableNode).not.toHaveAttribute("role");
    expect(inputNode).toHaveAttribute("data-clickable", "false");

    // Clicking non-inspectable node does nothing
    fireEvent.click(nonInspectableNode!);
    expect(layerCalls).toHaveLength(0);

    // Click conv1 (stays pending), then immediately activate conv2 with Enter
    await user.click(conv1Node);
    expect(screen.getByLabelText("Select model layer")).toHaveValue("conv1");

    conv2Node.focus();
    await user.keyboard("{Enter}");
    expect(screen.getByLabelText("Select model layer")).toHaveValue("conv2");
    expect(conv2Node).toHaveAttribute("aria-pressed", "true");

    await waitFor(() => {
      expect(screen.getByText("μ=0.88")).toBeInTheDocument();
    });

    // Resolving stale conv1 response must NOT overwrite conv2 feature maps
    deferred.resolveConv1?.(
      new Response(JSON.stringify(makeLayerMaps("conv1")), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    await new Promise((r) => setTimeout(r, 20));
    expect(screen.getByText("μ=0.88")).toBeInTheDocument();
    expect(screen.queryByText("μ=0.22")).not.toBeInTheDocument();

    // Pressing Space on conv1 loads conv1 feature maps automatically
    conv1Node.focus();
    await user.keyboard(" ");
    await waitFor(() => {
      expect(screen.getByLabelText("Select model layer")).toHaveValue("conv1");
      expect(screen.getByText("μ=0.22")).toBeInTheDocument();
    });
    expect(layerCalls).toEqual(["conv1", "conv2", "conv1"]);
  });

  it("dims all inapplicable sidebar sections accurately for plain DICOM, tabular CSV, and RTDOSE DICOM sessions", async () => {
    const user = userEvent.setup();
    const routes: Record<string, unknown> = {
      "/api/overview": {
        ...PLAIN_DICOM_OVERVIEW,
        // Real backend sets has_discovery=true solely from modality_columns on imaging studies.
        has_discovery: true,
      },
      "/api/workspace/status": BASE_STATUS,
      "/api/tabular": null,
      "/api/cohort": null,
      "/api/analytics": { dvh_curves: {}, kaplan_meier: null },
      "/api/manifests": [],
      "/api/discovery": { failure_discovery: null, representation_points: [], modality_columns: ["ct"], modality_matrix: [{ case_id: "DICOM_01", modalities: { ct: true } }] },
      "/api/interventions": { occlusion: null, attribution: null, modality_ablation: null, modality_ablation_meta: null },
      "/api/nlp": null,
    };

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      return new Response(JSON.stringify(routes[url] ?? null), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const { unmount } = render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Loaded DICOM Study" })).toBeInTheDocument();
    });

    const mprBtn = screen.getByRole("button", { name: /3-View MPR/i });
    const neuralBtn = screen.getByRole("button", { name: /Neural Explorer/i });
    const cohortBtn = screen.getByRole("button", { name: /Cohort & Integrity/i });
    const analyticsBtn = screen.getByRole("button", { name: /Survival & Analytics/i });
    const discoveryBtn = screen.getByRole("button", { name: /Discovery & NLP/i });
    const modelsBtn = screen.getByRole("button", { name: /Models & Provenance/i });

    expect(mprBtn).toHaveAttribute("data-unavailable", "false");
    expect(neuralBtn).toHaveAttribute("data-unavailable", "false");

    expect(cohortBtn).toHaveAttribute("data-unavailable", "true");
    expect(cohortBtn).toHaveAttribute("data-availability-badge", "No cohort");
    expect(cohortBtn).toHaveAttribute("title", expect.stringMatching(/no cohort evaluation/i));

    expect(analyticsBtn).toHaveAttribute("data-unavailable", "true");
    expect(analyticsBtn).toHaveAttribute("data-availability-badge", "No data");
    expect(analyticsBtn).toHaveAttribute("title", expect.stringMatching(/no survival/i));

    expect(discoveryBtn).toHaveAttribute("data-unavailable", "true");
    expect(discoveryBtn).toHaveAttribute("data-availability-badge", "No discovery");

    expect(modelsBtn).toHaveAttribute("data-unavailable", "true");
    expect(modelsBtn).toHaveAttribute("data-availability-badge", "No data");

    // Dimmed tabs remain clickable to view honest empty states / raw coverage
    await user.click(analyticsBtn);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Survival & Analytics" })).toBeInTheDocument();
      expect(screen.getByRole("tablist", { name: "Analytics sections" })).toBeInTheDocument();
    });

    await user.click(discoveryBtn);
    await waitFor(() => {
      expect(screen.getByText("Modality Coverage Matrix")).toBeInTheDocument();
      expect(screen.queryByText("Representation Space (PCA)")).not.toBeInTheDocument();
    });

    unmount();

    // Tabular CSV cohort: imaging & discovery dimmed, cohort/analytics/models active
    const tabularData: TabularPayload = {
      format: "csv",
      cohort_name: "csv_cohort",
      n_samples: 80,
      n_patients: 80,
      n_features_total: 10,
      time_unit: "months",
      modalities: [],
    };
    fetchSpy.mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      const map: Record<string, unknown> = {
        "/api/overview": {
          ...PLAIN_DICOM_OVERVIEW,
          title: "CSV Cohort",
          session_mode: "tabular",
          has_imaging: false,
          n_cases: 0,
          cases: [],
          has_tabular: true,
          n_tabular_samples: 80,
          has_analytics: true,
          n_manifests: 1,
        },
        "/api/workspace/status": {
          ...BASE_STATUS,
          session_mode: "tabular",
          has_imaging: false,
          active_model_key: null,
          active_model_compatible: false,
        },
        "/api/tabular": tabularData,
        "/api/cohort": null,
        "/api/analytics": {},
        "/api/manifests": [{ workflow: "tabular_audit" }],
      };
      return new Response(JSON.stringify(map[url] ?? null), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const { unmount: unmountCsv } = render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "CSV Cohort" })).toBeInTheDocument();
    });

    expect(screen.getByRole("button", { name: /3-View MPR/i })).toHaveAttribute(
      "data-availability-badge",
      "No imaging",
    );
    expect(screen.getByRole("button", { name: /Neural Explorer/i })).toHaveAttribute(
      "data-availability-badge",
      "No imaging",
    );
    expect(screen.getByRole("button", { name: /Discovery & NLP/i })).toHaveAttribute(
      "data-availability-badge",
      "No discovery",
    );
    expect(screen.getByRole("button", { name: /Cohort & Integrity/i })).toHaveAttribute(
      "data-unavailable",
      "false",
    );
    expect(screen.getByRole("button", { name: /Survival & Analytics/i })).toHaveAttribute(
      "data-unavailable",
      "false",
    );
    expect(screen.getByRole("button", { name: /Models & Provenance/i })).toHaveAttribute(
      "data-unavailable",
      "false",
    );

    unmountCsv();

    // Non-empty dvh_curves lights up Survival & Analytics even if overview.has_analytics is false
    fetchSpy.mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      const map: Record<string, unknown> = {
        "/api/overview": {
          ...PLAIN_DICOM_OVERVIEW,
          title: "RTDOSE Study",
          n_case_manifests: 1,
        },
        "/api/workspace/status": BASE_STATUS,
        "/api/tabular": null,
        "/api/cohort": null,
        "/api/analytics": {
          dvh_curves: {
            PTV: {
              roi_name: "PTV",
              dose_unit: "Gy",
              volume_unit: "%",
              voxel_count: 100,
              volume_cc: 12.0,
              min_gy: 50,
              max_gy: 66,
              mean_gy: 60,
              d98_gy: 56,
              d95_gy: 58,
              d50_gy: 60,
              d2_gy: 64,
              bin_width_gy: 1,
              n_bins: 17,
            },
          },
        },
        "/api/manifests": [],
      };
      return new Response(JSON.stringify(map[url] ?? null), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "RTDOSE Study" })).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Survival & Analytics/i })).toHaveAttribute(
      "data-unavailable",
      "false",
    );
    expect(screen.getByRole("button", { name: /Models & Provenance/i })).toHaveAttribute(
      "data-unavailable",
      "false",
    );
  });

  it("uses container-query fit sizing without conflicting 100% axis lock for landscape and portrait MPR canvases (CA-001)", async () => {
    const user = userEvent.setup();
    mockCanvas2dContext();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/slice?")) {
        const u = new URL(url, "http://localhost");
        const plane = (u.searchParams.get("plane") ?? "axial") as "axial" | "coronal" | "sagittal";
        const idx = Number(u.searchParams.get("index") ?? "0");
        const base = makeSlice(plane, idx);
        // Portrait axial (aspect=0.5), landscape coronal (aspect=1.6), near-square sagittal (aspect=1.0667)
        const phys =
          plane === "axial"
            ? { w: 40, h: 80 }
            : plane === "coronal"
              ? { w: 96, h: 60 }
              : { w: 64, h: 60 };
        return new Response(
          JSON.stringify({ ...base, physical_width_mm: phys.w, physical_height_mm: phys.h }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/voxel?")) {
        return new Response(JSON.stringify(makeVoxel(4, 10, 15)), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("{}", { status: 404 });
    });

    render(
      <MprView
        overview={PLAIN_DICOM_OVERVIEW}
        status={BASE_STATUS}
        hasImaging={true}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("mpr-viewport-axial")).toBeInTheDocument();
      expect(screen.getByLabelText("Axial slice canvas").style.width).toBe("min(100cqw, 50cqh)");
    });

    for (const modeTestId of ["mpr-layout-grid", "mpr-layout-stacked"]) {
      await user.click(screen.getByTestId(modeTestId));
      for (const [plane, label, wExpr, hExpr] of [
        ["axial", "Axial slice canvas", "min(100cqw, 50cqh)", "min(100cqh, 200cqw)"],
        ["coronal", "Coronal slice canvas", "min(100cqw, 160cqh)", "min(100cqh, 62.5cqw)"],
        ["sagittal", "Sagittal slice canvas", "min(100cqw, 106.6667cqh)", "min(100cqh, 93.75cqw)"],
      ] as const) {
        const vp = screen.getByTestId(`mpr-viewport-${plane}`);
        expect(vp.style.containerType).toBe("size");
        const canvas = screen.getByLabelText(label);
        expect(canvas).toHaveClass("shrink-0");
        expect(canvas.style.width).toBe(wExpr);
        expect(canvas.style.height).toBe(hExpr);
        expect(canvas.style.maxWidth).toBe("");
        expect(canvas.style.maxHeight).toBe("");
      }
    }
  });

  it("decouples /api/discovery and /api/nlp fallback checks on single-endpoint HTTP 500 (CA-002)", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");

    // Case 1: /api/discovery HTTP 500, /api/nlp OK (null), overview.has_discovery=true -> stays available
    fetchSpy.mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/discovery") {
        return new Response(JSON.stringify({ error: "transient" }), { status: 500 });
      }
      const map: Record<string, unknown> = {
        "/api/overview": { ...PLAIN_DICOM_OVERVIEW, title: "Discovery 500", has_discovery: true, has_nlp: false },
        "/api/workspace/status": BASE_STATUS,
        "/api/tabular": null,
        "/api/cohort": null,
        "/api/analytics": {},
        "/api/manifests": [],
        "/api/nlp": null,
      };
      return new Response(JSON.stringify(map[url] ?? null), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const { unmount: u1 } = render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Discovery 500" })).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Discovery & NLP/i })).toHaveAttribute(
      "data-unavailable",
      "false",
    );
    u1();

    // Case 2: /api/discovery OK (modality-only empty), /api/nlp HTTP 500, overview.has_nlp=true -> stays available
    fetchSpy.mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/nlp") {
        return new Response(JSON.stringify({ error: "transient" }), { status: 500 });
      }
      const map: Record<string, unknown> = {
        "/api/overview": { ...PLAIN_DICOM_OVERVIEW, title: "NLP 500 True", has_discovery: true, has_nlp: true },
        "/api/workspace/status": BASE_STATUS,
        "/api/tabular": null,
        "/api/cohort": null,
        "/api/analytics": {},
        "/api/manifests": [],
        "/api/discovery": { failure_discovery: null, representation_points: [], modality_columns: ["ct"], modality_matrix: [] },
      };
      return new Response(JSON.stringify(map[url] ?? null), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const { unmount: u2 } = render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "NLP 500 True" })).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Discovery & NLP/i })).toHaveAttribute(
      "data-unavailable",
      "false",
    );
    u2();

    // Case 3: /api/discovery OK (modality-only empty), /api/nlp HTTP 500, overview.has_nlp=false -> dimmed
    fetchSpy.mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/nlp") {
        return new Response(JSON.stringify({ error: "transient" }), { status: 500 });
      }
      const map: Record<string, unknown> = {
        "/api/overview": { ...PLAIN_DICOM_OVERVIEW, title: "NLP 500 False", has_discovery: true, has_nlp: false },
        "/api/workspace/status": BASE_STATUS,
        "/api/tabular": null,
        "/api/cohort": null,
        "/api/analytics": {},
        "/api/manifests": [],
        "/api/discovery": { failure_discovery: null, representation_points: [], modality_columns: ["ct"], modality_matrix: [] },
      };
      return new Response(JSON.stringify(map[url] ?? null), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "NLP 500 False" })).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Discovery & NLP/i })).toHaveAttribute(
      "data-availability-badge",
      "No discovery",
    );
  });

  it("badges loaded layer maps with layer name/slice and clears stale maps on layer fetch error (CA-003)", async () => {
    const user = userEvent.setup();
    mockCanvas2dContext();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith("/api/explorer/overview")) {
        return new Response(JSON.stringify(EXPLORER_PAYLOAD), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.startsWith("/api/explorer/layer")) {
        const u = new URL(url, "http://localhost");
        const layer = u.searchParams.get("layer") ?? "";
        if (layer === "conv2") {
          return new Response(JSON.stringify({ error: "conv2 activation hook failed" }), {
            status: 500,
            headers: { "Content-Type": "application/json" },
          });
        }
        return new Response(JSON.stringify(makeLayerMaps(layer)), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("{}", { status: 404 });
    });

    render(
      <NeuralExplorerView
        overview={PLAIN_DICOM_OVERVIEW}
        status={BASE_STATUS}
        hasImaging={true}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Inspect layer conv1/i })).toBeInTheDocument();
    });

    // Load conv1 successfully and verify explicit layer+slice badge
    await user.click(screen.getByRole("button", { name: /Inspect layer conv1/i }));
    await waitFor(() => {
      expect(screen.getByTestId("active-layer-maps-badge")).toHaveTextContent("conv1 · slice 3");
      expect(screen.getByText("μ=0.22")).toBeInTheDocument();
    });

    // Click conv2 which fails -> stale conv1 maps and badge must be cleared
    await user.click(screen.getByRole("button", { name: /Inspect layer conv2/i }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("conv2 activation hook failed");
    });
    expect(screen.queryByTestId("active-layer-maps-badge")).not.toBeInTheDocument();
    expect(screen.queryByText("μ=0.22")).not.toBeInTheDocument();
  });
});
