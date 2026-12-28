import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MPR_COLORS } from "@/lib/mprCanvas";
import type {
  AnalyticsPayload,
  CohortPayload,
  ComparisonPayload,
  ExplorerOverviewPayload,
  OverviewPayload,
  SlicePayload,
  TabularPayload,
  VoxelPayload,
  WorkspaceStatusPayload,
} from "@/lib/types";
import { DecisionCurvesTab } from "@/views/analytics/DecisionCurvesTab";
import { MultiSiteTab } from "@/views/analytics/MultiSiteTab";
import { AnalyticsOverviewTab } from "@/views/analytics/OverviewTab";
import { CohortView } from "@/views/CohortView";
import { ModelsProvenanceView } from "@/views/ModelsProvenanceView";
import { MprView } from "@/views/MprView";
import { NeuralExplorerView } from "@/views/NeuralExplorerView";

afterEach(() => {
  vi.restoreAllMocks();
});

if (typeof HTMLCanvasElement !== "undefined") {
  Object.defineProperty(HTMLCanvasElement.prototype, "getContext", {
    configurable: true,
    value: () => null,
  });
}

function makeSlicePayload(
  plane: "axial" | "coronal" | "sagittal",
  unit: string,
  shape: [number, number, number],
  vmin: number,
  vmax: number,
): SlicePayload {
  const height = plane === "axial" ? shape[1] : shape[0];
  const width = plane === "sagittal" ? shape[1] : shape[2];
  return {
    case_id: "DICOM_CASE_01",
    plane,
    index: 0,
    max_index: shape[plane === "axial" ? 0 : plane === "coronal" ? 1 : 2] - 1,
    stride: 1,
    stride_r: 1,
    stride_c: 1,
    shape_3d: shape,
    spacing_mm: [1.0, 1.0, 1.0],
    height,
    width,
    pixel_aspect: 1.0,
    physical_height_mm: height,
    physical_width_mm: width,
    flip_vertical: false,
    intensity_unit: unit,
    volume_min: vmin,
    volume_max: vmax,
    image: Array.from({ length: Math.min(height, 4) }, () =>
      Array.from({ length: Math.min(width, 4) }, () => (vmin + vmax) / 2),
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

const MR_OVERVIEW: OverviewPayload = {
  title: "Vestibular MR",
  is_synthetic_demo: false,
  session_mode: "imaging",
  has_imaging: true,
  n_cases: 1,
  has_tabular: false,
  n_tabular_samples: 0,
  cases: [
    {
      case_id: "DICOM_CASE_01",
      shape: [20, 384, 384],
      spacing_mm: [1.5, 0.5, 0.5],
      coordinate_system: "LPS",
      intensity_unit: "MR_signal",
      available_reference_masks: ["gtv"],
      default_reference_mask_key: "gtv",
      has_prediction_mask: true,
      has_error_map: true,
      available_overlays: {},
      initial_crosshair: { s: 10, r: 192, c: 192 },
    },
  ],
  model_spec: null,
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

const CT_OVERVIEW: OverviewPayload = {
  ...MR_OVERVIEW,
  title: "NSCLC CT",
  cases: [
    {
      case_id: "DICOM_CASE_01",
      shape: [75, 512, 512],
      spacing_mm: [2.0, 0.9, 0.9],
      coordinate_system: "LPS",
      intensity_unit: "HU",
      available_reference_masks: ["lung"],
      default_reference_mask_key: "lung",
      has_prediction_mask: true,
      has_error_map: true,
      available_overlays: {},
      initial_crosshair: { s: 37, r: 256, c: 256 },
    },
  ],
};

const DICOM_STATUS: WorkspaceStatusPayload = {
  preset_key: "dicom_study",
  session_mode: "imaging",
  has_imaging: true,
  available_presets: [],
  active_model_key: "model_a",
  active_model_compatible: true,
  available_models: [
    {
      key: "model_a",
      name: "model_a",
      framework: "pytorch",
      capabilities: ["predict", "activations"],
      is_demo_adapter: false,
      weights_status: "loaded",
      checkpoint_sha256: "aaaa",
      is_multimodal: false,
      compatible_with_session: true,
      output_names: ["seg"],
    },
    {
      key: "model_b",
      name: "model_b",
      framework: "pytorch",
      capabilities: ["predict", "activations"],
      is_demo_adapter: false,
      weights_status: "loaded",
      checkpoint_sha256: "bbbb",
      is_multimodal: false,
      compatible_with_session: true,
      output_names: ["seg"],
    },
  ],
  can_scan_dicom: true,
  can_export_slicer: true,
  can_load_tabular: true,
  can_inspect_csv: true,
  has_torch: true,
  local_data_hints: [],
  local_tabular_hints: [],
};

describe("MPR Reload Staleness, Voxel States, Swatches & Pan (UC-018, UI-017, UI-019, UI-020)", () => {
  it("remounts MprCaseViewer on same-case_id MR -> CT reload, clears stale readout, resets W/L and crosshair", async () => {
    const user = userEvent.setup();
    let mode: "mr" | "ct" = "mr";
    let voxelCallCount = 0;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/slice?")) {
        const planeMatch = url.match(/plane=(axial|coronal|sagittal)/);
        const plane = (planeMatch?.[1] ?? "axial") as "axial" | "coronal" | "sagittal";
        const payload =
          mode === "mr"
            ? makeSlicePayload(plane, "MR_signal", [20, 384, 384], 0, 1000)
            : makeSlicePayload(plane, "HU", [75, 512, 512], -1000, 1000);
        return new Response(JSON.stringify(payload), { status: 200 });
      }
      if (url.includes("/voxel?")) {
        voxelCallCount += 1;
        const voxel: VoxelPayload =
          mode === "mr"
            ? {
                case_id: "DICOM_CASE_01",
                voxel_index: [10, 192, 192],
                lps_mm: [10.0, 20.0, 30.0],
                coordinate_system: "LPS",
                intensity: 337.0,
                intensity_unit: "MR_signal",
                reference_mask_key: "gtv",
                in_reference_mask: false,
                in_prediction_mask: false,
                error_code: 0,
                overlays: {},
              }
            : {
                case_id: "DICOM_CASE_01",
                voxel_index: [37, 256, 256],
                lps_mm: [-12.5, 45.0, -88.0],
                coordinate_system: "LPS",
                intensity: -650.25,
                intensity_unit: "HU",
                reference_mask_key: "lung",
                in_reference_mask: true,
                in_prediction_mask: false,
                error_code: 3,
                overlays: {},
              };
        return new Response(JSON.stringify(voxel), { status: 200 });
      }
      return new Response("{}", { status: 404 });
    });

    const { rerender } = render(
      <MprView
        overview={MR_OVERVIEW}
        status={DICOM_STATUS}
        hasImaging={true}
        refreshToken={1}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("337.00 MR_signal")).toBeInTheDocument();
    });

    // Zoom in and pan on MR before reload
    fireEvent.change(screen.getByLabelText("Zoom factor"), { target: { value: "2" } });
    await user.click(screen.getByTestId("mpr-tool-pan"));
    const axialCanvasMr = screen.getByLabelText("Axial slice canvas");
    fireEvent.mouseDown(axialCanvasMr, { clientX: 100, clientY: 100 });
    fireEvent.mouseMove(axialCanvasMr, { clientX: 130, clientY: 120 });
    fireEvent.mouseUp(axialCanvasMr);
    expect(axialCanvasMr).toHaveStyle({ transform: "translate(30px, 20px) scale(2)" });

    const prevVoxelCalls = voxelCallCount;
    mode = "ct";
    rerender(
      <MprView
        overview={CT_OVERVIEW}
        status={DICOM_STATUS}
        hasImaging={true}
        refreshToken={2}
        onOpenLoadData={vi.fn()}
      />,
    );

    // Immediately after reload, MR intensity must NOT remain visible
    expect(screen.queryByText(/337\.00 MR_signal/)).not.toBeInTheDocument();
    expect(screen.getByText("(37, 256, 256)")).toBeInTheDocument();

    // Window/Level resets to CT HU (40/400) and zoom/pan reset to 1x / (0, 0)
    expect(screen.getByLabelText("Level (Center)")).toHaveValue(40);
    expect(screen.getByLabelText("Width")).toHaveValue(400);
    expect(screen.getByLabelText("Axial slice canvas")).toHaveStyle({
      transform: "translate(0px, 0px) scale(1)",
    });

    await waitFor(() => {
      expect(voxelCallCount).toBeGreaterThan(prevVoxelCalls);
      expect(screen.getByText("-650.25 HU")).toBeInTheDocument();
    });
    expect(screen.queryByText(/MR_signal/)).not.toBeInTheDocument();
  });

  it("shows loading state while fetchVoxel is in flight and renders inline error on failure (UI-017)", async () => {
    let rejectVoxel: ((err: Error) => void) | null = null;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/slice?")) {
        return new Response(
          JSON.stringify(makeSlicePayload("axial", "HU", [10, 16, 16], -1000, 1000)),
          { status: 200 },
        );
      }
      if (url.includes("/voxel?")) {
        return new Promise<Response>((_, reject) => {
          rejectVoxel = reject;
        });
      }
      return new Response("{}", { status: 404 });
    });

    render(
      <MprView
        overview={CT_OVERVIEW}
        status={DICOM_STATUS}
        hasImaging={true}
        refreshToken={1}
        onOpenLoadData={vi.fn()}
      />,
    );

    expect(screen.getByTestId("voxel-loading-indicator")).toBeInTheDocument();

    await waitFor(() => {
      expect(rejectVoxel).not.toBeNull();
    });
    rejectVoxel!(new Error("Voxel service unreachable"));

    await waitFor(() => {
      expect(screen.getByTestId("voxel-error-notice")).toHaveTextContent(
        "Voxel service unreachable",
      );
    });
    expect(screen.queryByTestId("voxel-loading-indicator")).not.toBeInTheDocument();
  });

  it("renders inline legend swatches, separates Prediction hue from TP emerald, and shows color-blind-safe crosshair legend (UI-019)", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/slice?")) {
        return new Response(
          JSON.stringify(makeSlicePayload("axial", "HU", [10, 16, 16], -1000, 1000)),
          { status: 200 },
        );
      }
      return new Response(
        JSON.stringify({
          case_id: "DICOM_CASE_01",
          s: 0,
          r: 0,
          c: 0,
          lps_mm: [0, 0, 0],
          intensity: 0,
          intensity_unit: "HU",
          in_reference_mask: false,
          in_prediction_mask: false,
          error_code: 0,
          overlays: {},
        }),
        { status: 200 },
      );
    });

    render(
      <MprView
        overview={CT_OVERVIEW}
        status={DICOM_STATUS}
        hasImaging={true}
        refreshToken={1}
        onOpenLoadData={vi.fn()}
      />,
    );

    const swatchRef = screen.getByTestId("legend-swatch-ref");
    const swatchPred = screen.getByTestId("legend-swatch-pred");
    const swatchTp = screen.getByTestId("legend-swatch-tp");
    const swatchFp = screen.getByTestId("legend-swatch-fp");
    const swatchFn = screen.getByTestId("legend-swatch-fn");
    const swatchUneval = screen.getByTestId("legend-swatch-unevaluated");

    expect(swatchRef).toBeInTheDocument();
    expect(swatchPred).toBeInTheDocument();
    expect(swatchTp).toBeInTheDocument();
    expect(swatchFp).toBeInTheDocument();
    expect(swatchFn).toBeInTheDocument();
    expect(swatchUneval.getAttribute("style")).toContain("repeating-linear-gradient");

    // Distinct RGB colors for Prediction vs TP emerald vs GT sky blue
    expect(MPR_COLORS.predMask.css).not.toBe(MPR_COLORS.tp.css);
    expect(MPR_COLORS.predMask.css).not.toBe(MPR_COLORS.refMask.css);
    expect(swatchPred.getAttribute("style")).toContain(MPR_COLORS.predMask.css);
    expect(swatchTp.getAttribute("style")).toContain(MPR_COLORS.tp.css);

    // Color-blind-safe Okabe-Ito crosshairs legend (Sky / Orange / Yellow, no red/green pair)
    expect(screen.getByTestId("crosshair-legend-swatch-axial")).toHaveStyle({
      backgroundColor: "#56b4e9",
    });
    expect(screen.getByTestId("crosshair-legend-swatch-coronal")).toHaveStyle({
      backgroundColor: "#e69f00",
    });
    expect(screen.getByTestId("crosshair-legend-swatch-sagittal")).toHaveStyle({
      backgroundColor: "#f0e442",
    });

    await waitFor(() => {
      expect(screen.getByText("0.00 HU")).toBeInTheDocument();
    });
  });

  it("supports panning zoomed MPR canvases, resets pan on Reset Zoom & zoom=1, and maps clicks via getBoundingClientRect (UI-020)", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/slice?")) {
        return new Response(
          JSON.stringify(makeSlicePayload("axial", "HU", [10, 100, 100], -1000, 1000)),
          { status: 200 },
        );
      }
      return new Response(
        JSON.stringify({
          case_id: "DICOM_CASE_01",
          s: 0,
          r: 0,
          c: 0,
          lps_mm: [0, 0, 0],
          intensity: 0,
          intensity_unit: "HU",
          in_reference_mask: false,
          in_prediction_mask: false,
          error_code: 0,
          overlays: {},
        }),
        { status: 200 },
      );
    });

    const overview100: OverviewPayload = {
      ...CT_OVERVIEW,
      cases: [
        {
          ...CT_OVERVIEW.cases[0]!,
          shape: [10, 100, 100],
          initial_crosshair: { s: 5, r: 50, c: 50 },
        },
      ],
    };

    render(
      <MprView
        overview={overview100}
        status={DICOM_STATUS}
        hasImaging={true}
        refreshToken={1}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("(5, 50, 50)")).toBeInTheDocument();
    });

    const panBtn = screen.getByTestId("mpr-tool-pan");
    const crosshairBtn = screen.getByTestId("mpr-tool-crosshair");
    expect(panBtn).toBeDisabled();

    // Zoom to 2.0x -> Pan button enables
    fireEvent.change(screen.getByLabelText("Zoom factor"), { target: { value: "2" } });
    expect(panBtn).toBeEnabled();

    await user.click(panBtn);
    expect(panBtn).toHaveAttribute("aria-pressed", "true");

    const axialCanvas = screen.getByLabelText("Axial slice canvas");
    fireEvent.mouseDown(axialCanvas, { clientX: 50, clientY: 60 });
    fireEvent.mouseMove(axialCanvas, { clientX: 90, clientY: 85 });
    fireEvent.mouseUp(axialCanvas);
    expect(axialCanvas).toHaveStyle({ transform: "translate(40px, 25px) scale(2)" });

    // Switch back to Crosshair mode and verify getBoundingClientRect click mapping on zoomed+panned canvas
    await user.click(crosshairBtn);
    vi.spyOn(axialCanvas, "getBoundingClientRect").mockReturnValue({
      left: 100,
      top: 50,
      width: 200,
      height: 200,
      right: 300,
      bottom: 250,
      x: 100,
      y: 50,
      toJSON: () => ({}),
    });
    // Click at 25% X (150), 75% Y (200) -> srcCol=25, srcRow=75 on 100x100 slice
    fireEvent.mouseDown(axialCanvas, { clientX: 150, clientY: 200 });
    fireEvent.mouseUp(axialCanvas);
    expect(screen.getByText("(5, 75, 25)")).toBeInTheDocument();

    // Reset Zoom clears pan back to (0, 0) and mode back to crosshair
    await user.click(screen.getByRole("button", { name: "Reset Zoom" }));
    expect(axialCanvas).toHaveStyle({ transform: "translate(0px, 0px) scale(1)" });
    expect(panBtn).toBeDisabled();

    // Zoom in, Shift+drag pan, then drag slider back to 1.0 -> pan resets to (0, 0)
    fireEvent.change(screen.getByLabelText("Zoom factor"), { target: { value: "1.8" } });
    fireEvent.mouseDown(axialCanvas, { clientX: 10, clientY: 10, shiftKey: true });
    fireEvent.mouseMove(axialCanvas, { clientX: 35, clientY: 40 });
    fireEvent.mouseUp(axialCanvas);
    expect(axialCanvas).toHaveStyle({ transform: "translate(25px, 30px) scale(1.8)" });
    fireEvent.change(screen.getByLabelText("Zoom factor"), { target: { value: "1" } });
    expect(axialCanvas).toHaveStyle({ transform: "translate(0px, 0px) scale(1)" });
  });
});

describe("NeuralExplorerView & ModelsProvenanceView Reload Sync (UC-019)", () => {
  it("NeuralExplorerView clears stale results and refetches /api/explorer/overview on datasetReloadToken bump", async () => {
    const user = userEvent.setup();
    let overviewCalls = 0;
    const makeExplorer = (modelName: string): ExplorerOverviewPayload => ({
      case_id: "DICOM_CASE_01",
      model_key: modelName,
      model_spec: { name: modelName, framework: "pytorch", task: "segmentation" },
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
      layers: [
        {
          node_id: "conv1#0",
          layer_name: "conv1",
          module_type: "Conv3d",
          call_index: 0,
          param_count: 16,
          output_shape: [1, 1, 4, 8, 8],
          n_channels: 1,
        },
      ],
    });

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith("/api/explorer/overview")) {
        overviewCalls += 1;
        return new Response(
          JSON.stringify(makeExplorer(overviewCalls === 1 ? "model_a" : "model_b")),
          { status: 200 },
        );
      }
      if (url.startsWith("/api/explorer/ablate")) {
        return new Response(
          JSON.stringify({
            case_id: "DICOM_CASE_01",
            layer_name: "conv1",
            channels: [0],
            mode: "zero",
            baseline_scalar: 0.7777,
            intervened_scalar: 0.3333,
            target_delta: -0.4444,
            delta_vs_control: -0.2222,
            baseline_prob_slice: [[0.5]],
            intervened_prob_slice: [[0.2]],
            diff_slice: [[-0.3]],
          }),
          { status: 200 },
        );
      }
      return new Response("{}", { status: 404 });
    });

    const { rerender } = render(
      <NeuralExplorerView
        overview={MR_OVERVIEW}
        status={DICOM_STATUS}
        hasImaging={true}
        datasetReloadToken={0}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(overviewCalls).toBe(1);
    });

    // Run ablation so stale result exists
    await user.click(screen.getByTestId("btn-run-ablation"));
    await waitFor(() => {
      expect(screen.getByText("0.7777")).toBeInTheDocument();
    });

    // Bump datasetReloadToken with SAME case_id="DICOM_CASE_01"
    rerender(
      <NeuralExplorerView
        overview={CT_OVERVIEW}
        status={DICOM_STATUS}
        hasImaging={true}
        datasetReloadToken={1}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(overviewCalls).toBe(2);
    });
    expect(screen.queryByText("0.7777")).not.toBeInTheDocument();
  });

  it("ModelsProvenanceView clears prior comparison with loading indicator and refetches on datasetReloadToken bump", async () => {
    let fetchCount = 0;
    let resolveSecond: ((res: Response) => void) | null = null;
    const cmp1: ComparisonPayload = {
      model_a_key: "model_a",
      model_b_key: "model_b",
      model_a_name: "model_a",
      model_b_name: "model_b",
      output_name: "seg",
      prediction_dice: 0.4321,
      prediction_max_abs_diff: 0.2,
      prediction_mean_abs_diff: 0.05,
      target_scalar_a: 0.5,
      target_scalar_b: 0.4,
      target_delta: 0.1,
      layer_cka: {},
      findings: [],
    };
    const cmp2: ComparisonPayload = {
      ...cmp1,
      prediction_dice: 0.9123,
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/comparison") {
        fetchCount += 1;
        if (fetchCount === 1) {
          return new Response(JSON.stringify(cmp1), { status: 200 });
        }
        return new Promise<Response>((resolve) => {
          resolveSecond = resolve;
        });
      }
      return new Response("{}", { status: 404 });
    });

    const { rerender } = render(
      <ModelsProvenanceView
        overview={MR_OVERVIEW}
        status={DICOM_STATUS}
        manifests={[]}
        hasImaging={true}
        datasetReloadToken={0}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("0.4321")).toBeInTheDocument();
    });

    // Bump datasetReloadToken while preset_key="dicom_study" stays identical
    rerender(
      <ModelsProvenanceView
        overview={CT_OVERVIEW}
        status={DICOM_STATUS}
        manifests={[]}
        hasImaging={true}
        datasetReloadToken={1}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    // Prior comparison must be cleared immediately and loading indicator shown
    expect(screen.queryByText("0.4321")).not.toBeInTheDocument();
    expect(screen.getByTestId("comparison-loading")).toBeInTheDocument();

    await waitFor(() => {
      expect(resolveSecond).not.toBeNull();
    });
    resolveSecond!(new Response(JSON.stringify(cmp2), { status: 200 }));

    await waitFor(() => {
      expect(screen.getByText("0.9123")).toBeInTheDocument();
    });
    expect(fetchCount).toBe(2);
  });
});

describe("Bundled U3 Cleanups (UC-013 tooltips & UC-020 break-all)", () => {
  it("renders plain-language tooltips on OverviewTab, MultiSiteTab, and DecisionCurvesTab source labels", () => {
    const analytics: AnalyticsPayload = {
      site_survival: {
        n_sites: 2,
        n_samples: 20,
        n_events: 8,
        event_rate: 0.4,
        horizon_time: 24,
        horizon_source: "explicit",
        predicted_survival_source: "lso_recalibrated_out_of_sample",
        pooled_c_index: 0.72,
        pooled_c_index_ci_low: 0.61,
        pooled_c_index_ci_high: 0.83,
        weighted_within_site_c_index: 0.71,
        pooled_vs_within_site_gap: 0.01,
        worst_site_c_index: 0.68,
        event_rate_spread: 0.1,
        pooled_ipcw_auroc: 0.74,
        pooled_ipcw_brier_score: 0.18,
        pooled_oe_ratio: 1.02,
        pooled_observed_event_probability: 0.4,
        pooled_mean_predicted_event_probability: 0.39,
        site_summaries: [],
        findings: [],
      },
      survival_dca: {
        horizon_time: 24,
        horizon_source: "explicit",
        risk_source: "lso_recalibrated_event_risk",
        observed_event_probability: 0.4,
        censoring_fraction_before_horizon: 0.1,
        positive_threshold_min: 0.1,
        positive_threshold_max: 0.6,
        n_samples: 20,
        n_events: 8,
        thresholds: [0.1, 0.5],
        net_benefit_model: [0.3, 0.1],
        net_benefit_all: [0.2, -0.1],
        net_benefit_none: [0, 0],
        net_interventions_avoided_per_100: [5, 10],
        findings: [],
      },
    };
    const tabular: TabularPayload = {
      n_samples: 20,
      n_features_total: 3,
      time_unit: "months",
      survival_horizon: 24,
      horizon_source: "explicit",
    };

    const { unmount } = render(
      <AnalyticsOverviewTab analytics={analytics} tabular={tabular} findings={[]} />,
    );
    expect(screen.getByText("explicit")).toHaveAttribute(
      "title",
      expect.stringMatching(/User-specified/i),
    );
    unmount();

    const { unmount: unmountMs } = render(
      <MultiSiteTab analytics={analytics} tabular={tabular} findings={[]} />,
    );
    expect(screen.getByText("explicit")).toHaveAttribute(
      "title",
      expect.stringMatching(/User-specified/i),
    );
    expect(screen.getByText("lso_recalibrated_out_of_sample")).toHaveAttribute(
      "title",
      expect.stringMatching(/leave-site-out recalibrated survival probability/i),
    );
    unmountMs();

    render(<DecisionCurvesTab analytics={analytics} tabular={tabular} findings={[]} />);
    const subtitle = screen.getByText(
      /t = 24\.00 months · risk_source: lso_recalibrated_event_risk/,
      { selector: "span" },
    );
    expect(subtitle).toHaveAttribute("title", expect.stringMatching(/leave-site-out/i));
  });

  it("CohortView replaces remaining break-all classes with [overflow-wrap:anywhere]", () => {
    const cohort: CohortPayload = {
      n_included_cases: 1,
      n_excluded_cases: 0,
      n_included_patients: 1,
      ci_level: 0.95,
      n_bootstrap: 100,
      seed: 0,
      overall: {},
      by_subgroup: {},
      excluded_reasons: {},
      findings: [],
    };
    const tabular: TabularPayload = {
      n_samples: 2,
      n_patients: 1,
      cohort_audit: {
        n_rows: 2,
        n_unique_cases: 2,
        n_unique_patients: 1,
        sites: ["SITE_A", "SITE_B"],
        duplicate_case_ids: [],
        duplicate_case_counts: {},
        repeat_patient_clusters: [
          {
            patient_id: "PAT_01",
            case_count: 2,
            case_ids: ["CASE_ALPHA_01", "CASE_BETA_02"],
            site_ids: ["SITE_A"],
            distinct_timepoint_count: 1,
            missing_timepoint_count: 0,
            cross_site: false,
            timepoint_counts: {},
          },
        ],
        cross_site_patient_ids: [],
        placeholder_patient_id_counts: {},
        placeholder_row_count: 0,
        patient_id_collapse_flagged: false,
        max_cases_per_patient: 2,
        max_patient_case_share: 1.0,
        metadata_columns: ["very_long_metadata_column_name"],
        overall_missingness: { very_long_metadata_column_name: 0.1 },
        site_missingness: { SITE_A: { very_long_metadata_column_name: 0.1 }, SITE_B: { very_long_metadata_column_name: 0.1 } },
        missingness_gap_by_field: { very_long_metadata_column_name: 0.0 },
        max_missingness_gap: 0.0,
        label_discordance: {},
        site_class_counts: {},
        site_label_prevalence: {},
        max_prevalence_spread: 0.0,
        prevalence_shift_flagged: false,
        numeric_covariate_shift: {
          very_long_covariate_name: {
            field_name: "very_long_covariate_name",
            max_abs_smd: 0.25,
            max_smd_site_pair: ["SITE_A", "SITE_B"],
            pairwise_smd: { "SITE_A vs SITE_B": 0.25 },
            site_stats: {},
          },
        },
        findings: [],
      },
    };

    const { container } = render(
      <CohortView
        overview={CT_OVERVIEW}
        cohort={cohort}
        tabular={tabular}
        activeModelCompatible={true}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    expect(container.innerHTML).not.toContain("break-all");
    expect(container.innerHTML).toContain("[overflow-wrap:anywhere]");
  });
});
