import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import type {
  AnalyticsPayload,
  CohortPayload,
  OverviewPayload,
  TabularPayload,
  WorkspaceStatusPayload,
} from "@/lib/types";
import { AnalyticsView } from "@/views/AnalyticsView";
import { CohortView } from "@/views/CohortView";
import { DiscoveryNlpView } from "@/views/DiscoveryNlpView";
import { ModelsProvenanceView } from "@/views/ModelsProvenanceView";
import { MprView } from "@/views/MprView";
import { NeuralExplorerView } from "@/views/NeuralExplorerView";

afterEach(() => {
  vi.restoreAllMocks();
});

// Silence jsdom unimplemented getContext noise while preserving canvas mount checks.
if (typeof HTMLCanvasElement !== "undefined") {
  Object.defineProperty(HTMLCanvasElement.prototype, "getContext", {
    configurable: true,
    value: () => null,
  });
}

const SAMPLE_OVERVIEW: OverviewPayload = {
  title: "RT Thoracic Phantom (Synthetic)",
  is_synthetic_demo: true,
  session_mode: "imaging",
  has_imaging: true,
  n_cases: 1,
  has_tabular: false,
  n_tabular_samples: 0,
  cases: [
    {
      case_id: "DEMO_01",
      subgroup: "scanner_a",
      shape: [4, 8, 8],
      spacing_mm: [3.0, 2.0, 2.0],
      coordinate_system: "LPS",
      intensity_unit: "HU",
      available_reference_masks: ["primary", "gtv"],
      default_reference_mask_key: "primary",
      has_prediction_mask: true,
      has_error_map: true,
      available_overlays: {
        dose: { label: "Predicted Dose (Gy)", colormap: "turbo", intensity_unit: "Gy" },
      },
      initial_crosshair: { s: 2, r: 4, c: 4 },
    },
  ],
  model_spec: { name: "studio_3d_segnet", framework: "pytorch", task: "segmentation" },
  has_cohort: true,
  has_graph: true,
  has_channels: true,
  has_comparison: true,
  has_analytics: true,
  has_interventions: true,
  has_discovery: true,
  has_nlp: true,
  n_manifests: 1,
  n_case_manifests: 2,
};

const SAMPLE_STATUS: WorkspaceStatusPayload = {
  preset_key: "rt_demo",
  session_mode: "imaging",
  has_imaging: true,
  available_presets: [],
  active_model_key: "pytorch_3d_cnn",
  active_model_compatible: true,
  available_models: [
    {
      key: "pytorch_3d_cnn",
      name: "studio_3d_segnet",
      framework: "pytorch",
      capabilities: ["predict", "activations", "gradients", "probabilities", "logits"],
      is_demo_adapter: true,
      weights_status: "synthetic_untrained",
      checkpoint_sha256: "abcdef0123456789abcdef0123456789",
      is_multimodal: false,
      compatible_with_session: true,
      output_names: ["seg"],
    },
    {
      key: "pytorch_3d_cnn_ckpt_05",
      name: "studio_3d_segnet_ckpt_05",
      framework: "pytorch",
      capabilities: ["predict", "activations", "probabilities"],
      is_demo_adapter: true,
      weights_status: "synthetic_untrained",
      checkpoint_sha256: null,
      is_multimodal: false,
      compatible_with_session: true,
      output_names: ["seg"],
    },
    {
      key: "hu_threshold_blackbox",
      name: "hu_threshold_blackbox",
      framework: "python",
      capabilities: ["predict"],
      is_demo_adapter: true,
      weights_status: "rule_based_demo",
      checkpoint_sha256: null,
      is_multimodal: false,
      compatible_with_session: true,
      output_names: ["seg"],
    },
  ],
  can_scan_dicom: true,
  can_export_slicer: true,
  can_load_tabular: true,
  has_torch: true,
  local_data_hints: [],
  local_tabular_hints: [],
};

describe("MprView (UC-001, UC-005)", () => {
  it("renders 3 synchronized canvas planes, LPS readout with 255 unevaluated code, and exports Slicer with overwrite=false", async () => {
    const user = userEvent.setup();
    let exportBody: Record<string, unknown> | null = null;
    const grid = Array.from({ length: 4 }, () => Array.from({ length: 4 }, () => 0));

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/slice?")) {
        const plane = url.includes("coronal")
          ? "coronal"
          : url.includes("sagittal")
            ? "sagittal"
            : "axial";
        return new Response(
          JSON.stringify({
            case_id: "DEMO_01",
            plane,
            index: 2,
            max_index: 3,
            stride: 1,
            stride_r: 1,
            stride_c: 1,
            shape_3d: [4, 4, 4],
            spacing_mm: [3, 2, 2],
            height: 4,
            width: 4,
            pixel_aspect: plane === "axial" ? 1 : 1.5,
            physical_height_mm: plane === "axial" ? 8 : 12,
            physical_width_mm: 8,
            flip_vertical: false,
            intensity_unit: "HU",
            volume_min: -1000,
            volume_max: 500,
            image: grid,
            reference_mask: grid,
            reference_mask_key: "primary",
            prediction_mask: grid,
            error_map: grid,
            overlay_key: null,
            overlay_meta: null,
            overlay_map: null,
            overlay_label: "",
            overlay_min: null,
            overlay_max: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/voxel?")) {
        return new Response(
          JSON.stringify({
            case_id: "DEMO_01",
            voxel_index: [2, 4, 4],
            lps_mm: [6.0, 8.0, 8.0],
            coordinate_system: "LPS",
            intensity: 42.5,
            intensity_unit: "HU",
            reference_mask_key: "primary",
            in_reference_mask: true,
            in_prediction_mask: false,
            error_code: 255,
            overlays: {},
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/workspace/export-slicer") {
        exportBody = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
        return new Response(JSON.stringify({ case_id: "DEMO_01", output_dir: "/tmp/out" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ error: "unexpected" }), { status: 500 });
    });

    render(
      <MprView
        overview={SAMPLE_OVERVIEW}
        status={SAMPLE_STATUS}
        hasImaging={true}
        onOpenLoadData={() => undefined}
      />,
    );

    expect(screen.getByTestId("mpr-plane-axial")).toBeInTheDocument();
    expect(screen.getByTestId("mpr-plane-coronal")).toBeInTheDocument();
    expect(screen.getByTestId("mpr-plane-sagittal")).toBeInTheDocument();

    // UC-016: overlay option does not duplicate unit already present in label
    expect(screen.getByRole("option", { name: "Predicted Dose (Gy)" })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /Predicted Dose \(Gy\) \(Gy\)/ })).not.toBeInTheDocument();

    // UI-018: orientation markers sit inside dark pill backings above crosshair canvas
    const axialTop = screen.getByTestId("mpr-marker-axial-top");
    expect(axialTop).toHaveTextContent("A");
    expect(axialTop.className).toContain("z-10");
    expect(axialTop.className).toContain("bg-[#0b0d12]/80");

    await waitFor(() => {
      expect(screen.getByText("(6.0, 8.0, 8.0)")).toBeInTheDocument();
      expect(screen.getByText(/255 \(UNEVALUATED\)/)).toBeInTheDocument();
    });

    await user.type(screen.getByLabelText("3D Slicer output directory"), "/tmp/slicer_out");
    await user.click(screen.getByTestId("btn-export-slicer"));
    await waitFor(() => {
      expect(exportBody).toEqual({
        case_id: "DEMO_01",
        output_dir: "/tmp/slicer_out",
        overwrite: false,
      });
      expect(screen.getByText(/overwrite=false/)).toBeInTheDocument();
    });
  });

  it("explains when 3D Slicer export is unavailable (CA-008 clean async settle)", async () => {
    const grid = Array.from({ length: 4 }, () => Array.from({ length: 4 }, () => 0));
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/slice?")) {
        return new Response(
          JSON.stringify({
            case_id: "DEMO_01",
            plane: "axial",
            index: 2,
            max_index: 3,
            stride: 1,
            stride_r: 1,
            stride_c: 1,
            shape_3d: [4, 4, 4],
            spacing_mm: [3, 2, 2],
            height: 4,
            width: 4,
            pixel_aspect: 1,
            physical_height_mm: 8,
            physical_width_mm: 8,
            flip_vertical: false,
            intensity_unit: "HU",
            volume_min: -1000,
            volume_max: 500,
            image: grid,
            reference_mask: grid,
            reference_mask_key: "primary",
            prediction_mask: null,
            error_map: null,
            overlay_key: null,
            overlay_meta: null,
            overlay_map: null,
            overlay_label: "",
            overlay_min: null,
            overlay_max: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(
        JSON.stringify({
          case_id: "DEMO_01",
          voxel_index: [2, 4, 4],
          lps_mm: [6.0, 8.0, 8.0],
          coordinate_system: "LPS",
          intensity: 0,
          intensity_unit: "HU",
          reference_mask_key: "primary",
          in_reference_mask: false,
          in_prediction_mask: null,
          error_code: null,
          overlays: {},
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });
    render(
      <MprView
        overview={SAMPLE_OVERVIEW}
        status={{ ...SAMPLE_STATUS, can_export_slicer: false }}
        hasImaging={true}
        onOpenLoadData={() => undefined}
      />,
    );
    await waitFor(() => {
      expect(screen.getByText("(6.0, 8.0, 8.0)")).toBeInTheDocument();
    });
    expect(screen.getByText(/3D Slicer export is disabled/i)).toBeInTheDocument();
    expect(screen.queryByTestId("btn-export-slicer")).not.toBeInTheDocument();
  });

  it("avoids stale params on case switch and loads each plane once per case (CA-003)", async () => {
    const user = userEvent.setup();
    const calls: string[] = [];
    const grid = Array.from({ length: 4 }, () => Array.from({ length: 4 }, () => 0));
    const multiCaseOverview: OverviewPayload = {
      ...SAMPLE_OVERVIEW,
      n_cases: 2,
      cases: [
        {
          case_id: "CASE_A",
          shape: [20, 8, 8],
          spacing_mm: [2, 2, 2],
          intensity_unit: "norm_t1c",
          available_reference_masks: ["gtv"],
          default_reference_mask_key: "gtv",
          available_overlays: { dose: { label: "Dose", colormap: "turbo", intensity_unit: "Gy" } },
          initial_crosshair: { s: 15, r: 4, c: 4 },
        },
        {
          case_id: "CASE_B",
          shape: [4, 4, 4],
          spacing_mm: [3, 2, 2],
          intensity_unit: "HU",
          available_reference_masks: ["primary"],
          default_reference_mask_key: "primary",
          available_overlays: {},
          initial_crosshair: { s: 2, r: 2, c: 2 },
        },
      ],
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      calls.push(url);
      if (url.includes("/slice?")) {
        const isCaseB = url.includes("/CASE_B/");
        return new Response(
          JSON.stringify({
            case_id: isCaseB ? "CASE_B" : "CASE_A",
            plane: "axial",
            index: isCaseB ? 2 : 15,
            max_index: isCaseB ? 3 : 19,
            stride: 1,
            stride_r: 1,
            stride_c: 1,
            shape_3d: isCaseB ? [4, 4, 4] : [20, 8, 8],
            spacing_mm: [2, 2, 2],
            height: 4,
            width: 4,
            pixel_aspect: 1,
            physical_height_mm: 8,
            physical_width_mm: 8,
            flip_vertical: false,
            intensity_unit: isCaseB ? "HU" : "norm_t1c",
            volume_min: -100,
            volume_max: 200,
            image: grid,
            reference_mask: grid,
            reference_mask_key: isCaseB ? "primary" : "gtv",
            prediction_mask: null,
            error_map: null,
            overlay_key: null,
            overlay_meta: null,
            overlay_map: null,
            overlay_label: "",
            overlay_min: null,
            overlay_max: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(
        JSON.stringify({
          case_id: url.includes("/CASE_B/") ? "CASE_B" : "CASE_A",
          voxel_index: [2, 2, 2],
          lps_mm: [4, 4, 4],
          coordinate_system: "LPS",
          intensity: 10,
          intensity_unit: "HU",
          reference_mask_key: "primary",
          in_reference_mask: false,
          in_prediction_mask: null,
          error_code: null,
          overlays: {},
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    render(
      <MprView
        overview={multiCaseOverview}
        status={SAMPLE_STATUS}
        hasImaging={true}
        onOpenLoadData={() => undefined}
      />,
    );

    await waitFor(() => {
      expect(calls.filter((u) => u.includes("/CASE_A/slice?")).length).toBe(3);
    });
    // Single initial load per plane (not doubled by window initialization)
    expect(calls.filter((u) => u.includes("/CASE_A/slice?plane=axial")).length).toBe(1);

    // Select an overlay on CASE_A before switching to CASE_B
    await user.selectOptions(screen.getByLabelText("Scalar overlay map"), "dose");
    await waitFor(() => {
      expect(calls.some((u) => u.includes("/CASE_A/slice?") && u.includes("overlay=dose"))).toBe(true);
    });

    calls.length = 0;
    await user.selectOptions(screen.getByLabelText("Select imaging case"), "CASE_B");
    await waitFor(() => {
      expect(calls.filter((u) => u.includes("/CASE_B/slice?")).length).toBe(3);
    });

    const caseBCalls = calls.filter((u) => u.includes("/CASE_B/"));
    expect(caseBCalls.length).toBeGreaterThanOrEqual(4);
    for (const u of caseBCalls) {
      expect(u).not.toContain("mask=gtv");
      expect(u).not.toContain("overlay=dose");
      expect(u).not.toContain("index=15");
      expect(u).not.toContain("s=15");
    }
    expect(calls.filter((u) => u.includes("/CASE_B/slice?plane=axial")).length).toBe(1);
  });
});

describe("NeuralExplorerView (UC-002)", () => {
  it("renders capabilities, executed graph reused/unexecuted badges, and handles incompatible multimodal case", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith("/api/explorer/overview")) {
        return new Response(
          JSON.stringify({
            case_id: "DEMO_01",
            model_key: "pytorch_3d_cnn",
            model_spec: null,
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
            executed_graph: {
              model_name: "studio_3d_segnet",
              trace_method: "runtime_hooks",
              fx_traceable: false,
              nodes: [
                {
                  node_id: "stem#0",
                  module_name: "stem",
                  module_type: "Conv3d",
                  call_index: 0,
                  execution_order: 0,
                  parent_path: null,
                  depth: 1,
                  is_leaf: true,
                  param_count: 16,
                  input_shapes: [[1, 1, 4, 8, 8]],
                  output_shapes: [[1, 4, 4, 8, 8]],
                  dtype: "float32",
                },
              ],
              edges: [],
              reused_modules: ["shared_refine"],
              unexecuted_modules: ["unused_aux"],
              findings: [],
              mermaid: "flowchart TD\n  A-->B",
            },
            layers: [
              {
                node_id: "relu#0",
                layer_name: "relu",
                module_type: "ReLU",
                call_index: 0,
                param_count: 0,
                output_shape: [1, 4, 4, 8, 8],
                n_channels: 4,
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.startsWith("/api/workspace/run-model")) {
        return new Response(
          JSON.stringify({
            case_id: "DEMO_01",
            model_key: "hu_threshold_blackbox",
            model_spec: null,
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
            baseline_prob_slice: null,
            baseline_mean_prob: null,
            executed_graph: null,
            layers: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ error: "unexpected" }), { status: 500 });
    });

    render(
      <NeuralExplorerView
        overview={SAMPLE_OVERVIEW}
        status={SAMPLE_STATUS}
        hasImaging={true}
        onOpenLoadData={() => undefined}
      />,
    );

    await waitFor(() => {
      const reusedBadge = screen.getByTestId("reused-modules-badge");
      expect(reusedBadge).toHaveTextContent("Reused: shared_refine");
      expect(reusedBadge.className).toContain("border-[var(--accent)]");
      expect(screen.getByText("Unexecuted: unused_aux")).toBeInTheDocument();
      expect(screen.getByTestId("neural-capabilities")).toHaveTextContent("activations");
      // Visible Slice label paired with sliceIndex
      expect(screen.getByLabelText("Explorer slice index").closest("label")).toHaveTextContent("Slice");
    });

    await user.selectOptions(screen.getByTestId("neural-model-select"), "hu_threshold_blackbox");
    await waitFor(() => {
      expect(screen.getByText(/Prediction-only adapter/i)).toBeInTheDocument();
      expect(screen.getByTestId("btn-run-ablation")).toBeDisabled();
    });
  });

  it("renders branching multimodal executed graph edges strictly from graph.edges (CA-001)", async () => {
    const branchingEdges = [
      { source: "input", target: "mod_a_enc#0", tensor_shape: [1, 1, 4, 4, 4], dtype: "float32" },
      { source: "input", target: "mod_b_enc#0", tensor_shape: [1, 1, 4, 4, 4], dtype: "float32" },
      { source: "mod_a_enc#0", target: "fusion_conv#0", tensor_shape: [1, 4, 4, 4, 4], dtype: "float32" },
      { source: "mod_b_enc#0", target: "fusion_conv#0", tensor_shape: [1, 4, 4, 4, 4], dtype: "float32" },
      { source: "fusion_conv#0", target: "fusion_relu#0", tensor_shape: [1, 4, 4, 4, 4], dtype: "float32" },
      { source: "fusion_relu#0", target: "cls_head#0", tensor_shape: [1, 2], dtype: "float32" },
      { source: "fusion_relu#0", target: "seg_head#0", tensor_shape: [1, 2, 4, 4, 4], dtype: "float32" },
      { source: "seg_head#0", target: "output", tensor_shape: [1, 2, 4, 4, 4], dtype: "float32" },
    ];
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          case_id: "DEMO_01",
          model_key: "pytorch_3d_cnn",
          model_spec: null,
          is_multimodal: false,
          modalities_present: { ct: true },
          branch_present: null,
          branch_provenance: null,
          branch_simulated: null,
          compatible_with_case: true,
          active_branches: null,
          branch_norms: null,
          cls_probs: null,
          crop_shape: [4, 4, 4],
          was_cropped: false,
          slice_index: 2,
          max_slice_index: 3,
          input_slice: [[0]],
          baseline_prob_slice: [[0.5]],
          baseline_mean_prob: 0.5,
          executed_graph: {
            model_name: "multimodal_fusion_net",
            trace_method: "runtime_hooks",
            fx_traceable: false,
            nodes: [
              { node_id: "mod_a_enc#0", module_name: "mod_a_enc", module_type: "Conv3d", call_index: 0, execution_order: 0, parent_path: null, depth: 1, is_leaf: true, param_count: 10, input_shapes: [[1, 1, 4, 4, 4]], output_shapes: [[1, 4, 4, 4, 4]], dtype: "float32" },
              { node_id: "mod_b_enc#0", module_name: "mod_b_enc", module_type: "Conv3d", call_index: 0, execution_order: 1, parent_path: null, depth: 1, is_leaf: true, param_count: 10, input_shapes: [[1, 1, 4, 4, 4]], output_shapes: [[1, 4, 4, 4, 4]], dtype: "float32" },
              { node_id: "fusion_conv#0", module_name: "fusion_conv", module_type: "Conv3d", call_index: 0, execution_order: 2, parent_path: null, depth: 1, is_leaf: true, param_count: 10, input_shapes: [[1, 8, 4, 4, 4]], output_shapes: [[1, 4, 4, 4, 4]], dtype: "float32" },
              { node_id: "fusion_relu#0", module_name: "fusion_relu", module_type: "ReLU", call_index: 0, execution_order: 3, parent_path: null, depth: 1, is_leaf: true, param_count: 0, input_shapes: [[1, 4, 4, 4, 4]], output_shapes: [[1, 4, 4, 4, 4]], dtype: "float32" },
              { node_id: "cls_head#0", module_name: "cls_head", module_type: "Linear", call_index: 0, execution_order: 4, parent_path: null, depth: 1, is_leaf: true, param_count: 10, input_shapes: [[1, 4]], output_shapes: [[1, 2]], dtype: "float32" },
              { node_id: "seg_head#0", module_name: "seg_head", module_type: "Conv3d", call_index: 0, execution_order: 5, parent_path: null, depth: 1, is_leaf: true, param_count: 10, input_shapes: [[1, 4, 4, 4, 4]], output_shapes: [[1, 2, 4, 4, 4]], dtype: "float32" },
            ],
            edges: branchingEdges,
            reused_modules: [],
            unexecuted_modules: [],
            findings: [],
          },
          layers: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    render(
      <NeuralExplorerView
        overview={SAMPLE_OVERVIEW}
        status={SAMPLE_STATUS}
        hasImaging={true}
        onOpenLoadData={() => undefined}
      />,
    );

    await waitFor(() => {
      const edgeEls = Array.from(document.querySelectorAll("path[data-edge-source][data-edge-target]"));
      expect(edgeEls.length).toBe(branchingEdges.length);
      const renderedPairs = edgeEls.map(
        (el) => `${el.getAttribute("data-edge-source")}->${el.getAttribute("data-edge-target")}`,
      );
      expect(renderedPairs).not.toContain("mod_a_enc#0->mod_b_enc#0");
      expect(renderedPairs).not.toContain("cls_head#0->seg_head#0");
      expect(renderedPairs).toContain("fusion_relu#0->cls_head#0");
      expect(renderedPairs).toContain("fusion_relu#0->seg_head#0");
      expect(renderedPairs).toContain("mod_a_enc#0->fusion_conv#0");
      expect(renderedPairs).toContain("mod_b_enc#0->fusion_conv#0");
    });
  });
});

describe("DiscoveryNlpView (UC-003)", () => {
  it("renders PCA scatter, ARI stability, heuristic ablation badge, and privacy-safe NLP audit", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/discovery") {
        return new Response(
          JSON.stringify({
            failure_discovery: {
              n_cases: 6,
              n_patients: 6,
              n_failure_cases: 2,
              failure_threshold: 0.44,
              n_clusters: 1,
              clusters: [
                {
                  cluster_id: 0,
                  n_cases: 2,
                  n_patients: 2,
                  mean_error: 0.57,
                  median_error: 0.57,
                  case_ids: ["DEMO_03", "DEMO_05"],
                  centroid: [1, 2],
                },
              ],
              mean_bootstrap_ari: 0.4,
              bootstrap_ari_std: 0.12,
              min_stability_ari: 0.5,
              stability_passed: false,
              enrichments: [],
              findings: [],
            },
            representation_points: [
              { case_id: "DEMO_01", subgroup: "scanner_a", x: -1.2, y: 0.1, dice: 0.91, error_score: 0.09 },
              { case_id: "DEMO_05", subgroup: "scanner_b", x: 3.4, y: -0.2, dice: 0.37, error_score: 0.63 },
            ],
            modality_columns: ["ct", "rtdose"],
            modality_matrix: [{ case_id: "DEMO_01", subgroup: "scanner_a", modalities: { ct: true, rtdose: false } }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/interventions") {
        return new Response(
          JSON.stringify({
            occlusion: null,
            attribution: null,
            modality_ablation: {
              baseline_score: 0.85,
              entries: [
                { modality: "rtdose", status: "ablated", ablated_score: 0.71, score_delta: -0.14 },
                { modality: "pet", status: "already_missing", ablated_score: 0.85, score_delta: 0.0 },
              ],
              findings: [
                {
                  code: "ood_ablation_caveat",
                  severity: "info",
                  message: "Modality ablation does not establish biological causality.",
                },
              ],
            },
            modality_ablation_meta: {
              scope: "single_case",
              case_id: "DEMO_01",
              target_name: "survival_score",
              is_heuristic: true,
              is_synthetic_demo: true,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/nlp") {
        return new Response(
          JSON.stringify({
            n_records: 2,
            n_claims_evaluated: 2,
            n_answered: 2,
            n_abstained: 0,
            n_verified_grounded: 1,
            n_spans_total: 2,
            n_spans_hallucinated: 1,
            exact_accuracy: 1.0,
            severity_weighted_accuracy: 1.0,
            selective_accuracy: 1.0,
            abstention_rate: 0.0,
            evidence_grounding_rate: 0.5,
            unsupported_claim_rate: 0.5,
            hallucinated_citation_rate: 0.5,
            field_metrics: {},
            claim_audits: [
              {
                case_id: "DEMO_01",
                doc_id: "DOC_01",
                field_name: "t_stage",
                exact_match: true,
                abstained: false,
                span_status: "exact_substring",
                start: 10,
                end: 13,
                doc_sha256: "218eb2d9e2e4d222",
              },
            ],
            findings: [
              {
                code: "reasoning_not_verified",
                severity: "info",
                message: "Evidence-span verification confirms character provenance only.",
              },
              {
                code: "hallucinated_citations_detected",
                severity: "warning",
                message: "1 of 2 cited evidence spans failed verification.",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify(null), { status: 200 });
    });

    render(<DiscoveryNlpView overview={SAMPLE_OVERVIEW} refreshToken={0} />);
    await waitFor(() => {
      expect(screen.getByText(/Mean ARI: 0\.400/)).toBeInTheDocument();
      expect(screen.getByText("SYNTHETIC DEMO · HEURISTIC FORMULA")).toBeInTheDocument();
      expect(screen.getByText("PRESENT")).toBeInTheDocument();
      expect(screen.getByText("MISSING")).toBeInTheDocument();
      expect(screen.getByText("exact_substring")).toBeInTheDocument();
      // CA-006: ablation Status badges
      expect(screen.getByText("ablated")).toBeInTheDocument();
      expect(screen.getByText("already_missing")).toBeInTheDocument();
      // CA-004: modAblation.findings and nlp.findings banners
      expect(screen.getByText(/Modality ablation does not establish biological causality/i)).toBeInTheDocument();
      expect(screen.getByText(/Evidence-span verification confirms character provenance only/i)).toBeInTheDocument();
      expect(screen.getByText(/1 of 2 cited evidence spans failed verification/i)).toBeInTheDocument();
    });
  });

  it("renders graceful empty state on tabular-only sessions without discovery/NLP payloads", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(null), { status: 200, headers: { "Content-Type": "application/json" } }),
    );
    render(
      <DiscoveryNlpView
        overview={{ ...SAMPLE_OVERVIEW, is_synthetic_demo: false, has_imaging: false, n_cases: 0, cases: [] }}
        refreshToken={0}
      />,
    );
    await waitFor(() => {
      expect(screen.getByText(/No discovery, representation PCA, or clinical NLP audit data/i)).toBeInTheDocument();
    });
  });
});

describe("ModelsProvenanceView (UC-004, UC-005, UI-001)", () => {
  it("pluralizes manifest counts, compares checkpoints live, and runs cohort evaluation", async () => {
    const user = userEvent.setup();
    const onUpdated = vi.fn().mockResolvedValue(undefined);
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/comparison") {
        return new Response(JSON.stringify(null), { status: 200 });
      }
      if (url === "/api/workspace/compare-models") {
        return new Response(
          JSON.stringify({
            model_a_name: "studio_3d_segnet",
            model_b_name: "studio_3d_segnet_ckpt_05",
            output_name: "seg",
            prediction_max_abs_diff: 0.012,
            prediction_mean_abs_diff: 0.0001,
            prediction_dice: 0.9987,
            target_scalar_a: 0.5,
            target_scalar_b: 0.49,
            target_delta: -0.01,
            layer_cka: { relu: 0.9942 },
            findings: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/workspace/evaluate") {
        return new Response(
          JSON.stringify({
            model_key: "pytorch_3d_cnn",
            evaluation_scope: "full_volume",
            n_requested: 1,
            n_evaluated_full: 1,
            n_evaluated_cropped: 0,
            n_missing_reference: 0,
            case_scopes: { DEMO_01: "full_volume" },
            cohort: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({}), { status: 200 });
    });

    render(
      <ModelsProvenanceView
        overview={SAMPLE_OVERVIEW}
        status={SAMPLE_STATUS}
        manifests={[
          {
            run_id: "run_001",
            workflow: "studio.demo",
            status: "completed",
            cache_key: "deadbeef12345678",
            model: { name: "studio_3d_segnet" },
            outputs: { evaluation_scope: "full_volume" },
            findings: [],
          },
        ]}
        hasImaging={true}
        onWorkspaceUpdated={onUpdated}
      />,
    );

    expect(screen.getByText("Run manifests: 1 item")).toBeInTheDocument();
    expect(screen.getByText("Case manifests: 2 items")).toBeInTheDocument();
    expect(screen.getByText("abcdef012345…")).toBeInTheDocument();

    await user.click(screen.getByTestId("btn-compare-models"));
    await waitFor(() => {
      expect(screen.getByText("0.9987")).toBeInTheDocument();
      expect(screen.getByText("0.9942")).toBeInTheDocument();
    });

    await user.click(screen.getByTestId("btn-models-evaluate"));
    await waitFor(() => {
      expect(screen.getByText("scope: full_volume")).toBeInTheDocument();
      expect(onUpdated).toHaveBeenCalled();
    });
  });

  it("displays basename only (never raw host path) after saving session (CA-005)", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/comparison") {
        return new Response(JSON.stringify(null), { status: 200 });
      }
      if (url === "/api/workspace/save-session") {
        return new Response(
          JSON.stringify({ saved_path: "/secret/host/path/saved_bundle" }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({}), { status: 200 });
    });

    render(
      <ModelsProvenanceView
        overview={SAMPLE_OVERVIEW}
        status={SAMPLE_STATUS}
        manifests={[]}
        hasImaging={true}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    await user.type(screen.getByLabelText("Session directory path"), "/secret/host/path/saved_bundle");
    await user.click(screen.getByRole("button", { name: /^Save$/i }));
    await waitFor(() => {
      expect(screen.getByText(/Saved session to folder "saved_bundle"\./)).toBeInTheDocument();
    });
    expect(screen.queryByText(/\/secret\/host\/path\//)).not.toBeInTheDocument();
  });
});

describe("AnalyticsView & CohortView remediation regressions (UC-007, UC-008, UC-011, UI-004, UI-008, UI-009)", () => {
  it("shows SYNTHETIC DEMO badge only when isSyntheticDemo is true and uses step-pre PR + clipped DCA", async () => {
    const user = userEvent.setup();
    const analytics: AnalyticsPayload = {
      classification: {
        n_samples: 10,
        n_positive: 2,
        n_negative: 8,
        prevalence: 0.2,
        threshold: 0.5,
        probabilities_calibrated: false,
        confusion_matrix: { tp: 1, fp: 1, tn: 7, fn: 1 },
        auroc: 0.8,
        auprc: 0.7,
        sensitivity: 0.5,
        specificity: 0.875,
        ppv: 0.5,
        npv: 0.875,
        f1: 0.5,
        balanced_accuracy: 0.688,
        findings: [],
      },
      classification_curves: {
        n_samples: 10,
        n_positive: 2,
        n_negative: 8,
        prevalence: 0.2,
        threshold: 0.5,
        auroc: 0.8,
        auprc: 0.7,
        fpr: [0, 0.2, 1],
        tpr: [0, 0.5, 1],
        roc_thresholds: [1, 0.5, 0],
        recall: [0, 0.5, 1],
        precision: [1, 0.5, 0.2],
        pr_thresholds: [0.9, 0.5, 0.1],
        operating_fpr: 0.2,
        operating_tpr: 0.5,
        operating_recall: 0.5,
        operating_precision: 0.5,
        findings: [],
      },
      decision_curve: {
        n_samples: 100,
        n_positive: 10,
        prevalence: 0.1,
        thresholds: [0.05, 0.5, 0.9],
        net_benefit_model: [0.06, 0.02, -0.02],
        net_benefit_all: [0.05, -0.8, -8.0],
        net_benefit_none: [0, 0, 0],
        net_interventions_avoided_per_100: [0, 10, 20],
        findings: [],
      },
    };

    const { rerender } = render(
      <AnalyticsView analytics={analytics} tabular={null} findings={[]} isSyntheticDemo={true} />,
    );
    expect(screen.getByTestId("analytics-synthetic-demo-badge")).toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "Classification & Dose" }));
    const prPath = document.querySelector('[data-step-mode="pre"]');
    expect(prPath).not.toBeNull();
    expect(screen.getByText("Chance (y = x)")).toBeInTheDocument();
    expect(screen.getAllByTestId("horizontal-ref-line").length).toBeGreaterThanOrEqual(1);

    await user.click(screen.getByRole("tab", { name: /Decision Curves/i }));
    expect(screen.getAllByText(/Y-axis clipped at/i).length).toBeGreaterThanOrEqual(1);
    // CA-002: clipped DCA curve uses SVG clipPath and keeps unclipped off-plot Y coordinate
    const binAllGroup = document.querySelector('[data-clip-group="bin-all"]');
    expect(binAllGroup).not.toBeNull();
    const clipAttr = binAllGroup?.getAttribute("clip-path") ?? "";
    expect(clipAttr).toMatch(/^url\(#line-clip-/);
    const clipId = clipAttr.slice("url(#".length, -1);
    expect(document.getElementById(clipId)).not.toBeNull();
    const binAllPath = binAllGroup?.querySelector("path");
    const dAttr = binAllPath?.getAttribute("d") ?? "";
    const yCoords = Array.from(dAttr.matchAll(/[ML]\s*[-\d.]+\s+([-\d.]+)/g)).map((m) =>
      Number(m[1]),
    );
    // height=250, pad.bottom=42 -> bottom axis edge is y=208; unclipped tail (-8.0) must exceed 208
    expect(Math.max(...yCoords)).toBeGreaterThan(208);

    rerender(
      <AnalyticsView analytics={analytics} tabular={null} findings={[]} isSyntheticDemo={false} />,
    );
    expect(screen.queryByTestId("analytics-synthetic-demo-badge")).not.toBeInTheDocument();
  });

  it("sorts Cohort Sample Table with aria-sort and keeps nulls last", async () => {
    const user = userEvent.setup();
    const tabular: TabularPayload = {
      format: "csv",
      n_samples: 3,
      time_unit: "months",
      rows: [
        {
          case_id: "C1",
          patient_id: "P1",
          subgroup: "B",
          event_time: 20,
          event_observed: 1,
          label: 1,
          score: 0.7,
          n_missing_features: 0,
          n_total_features: 4,
          missing_fraction: 0,
          modality_missing: {},
        },
        {
          case_id: "C2",
          patient_id: "P2",
          subgroup: "A",
          event_time: null,
          event_observed: 0,
          label: 0,
          score: null,
          n_missing_features: 2,
          n_total_features: 4,
          missing_fraction: 0.5,
          modality_missing: {},
        },
        {
          case_id: "C3",
          patient_id: "P3",
          subgroup: "C",
          event_time: 5,
          event_observed: 1,
          label: 0,
          score: 0.2,
          n_missing_features: 1,
          n_total_features: 4,
          missing_fraction: 0.25,
          modality_missing: {},
        },
      ],
    };
    const cohort: CohortPayload | null = null;
    render(<CohortView overview={{ ...SAMPLE_OVERVIEW, n_cases: 0, cases: [] }} cohort={cohort} tabular={tabular} />);

    const timeHeaderBtn = screen.getByRole("button", { name: /Time \(months\)/i });
    await user.click(timeHeaderBtn);
    expect(timeHeaderBtn.closest("th")).toHaveAttribute("aria-sort", "ascending");

    const rowsAsc = screen.getAllByRole("row").slice(1);
    expect(rowsAsc[0]).toHaveTextContent("C3");
    expect(rowsAsc[1]).toHaveTextContent("C1");
    expect(rowsAsc[2]).toHaveTextContent("C2"); // null always last

    await user.click(timeHeaderBtn);
    expect(timeHeaderBtn.closest("th")).toHaveAttribute("aria-sort", "descending");
    const rowsDesc = screen.getAllByRole("row").slice(1);
    expect(rowsDesc[0]).toHaveTextContent("C1");
    expect(rowsDesc[1]).toHaveTextContent("C3");
    expect(rowsDesc[2]).toHaveTextContent("C2"); // null still last
  });
});
