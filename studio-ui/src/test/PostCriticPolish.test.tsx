import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LineCurveChart } from "@/components/charts";
import { buildLinearTicksWithZero } from "@/components/charts/chartUtils";
import { FindingsBannerList } from "@/components/FindingsBannerList";
import { FindingsDrawer } from "@/components/FindingsDrawer";
import { Sidebar } from "@/components/Sidebar";
import { TopBar } from "@/components/TopBar";
import { Select } from "@/components/ui/input";
import type { OverviewPayload, WorkspaceStatusPayload } from "@/lib/types";
import { ModelsProvenanceView } from "@/views/ModelsProvenanceView";
import { NeuralExplorerView } from "@/views/NeuralExplorerView";
import { OverviewView } from "@/views/OverviewView";

afterEach(() => {
  vi.restoreAllMocks();
});

if (typeof HTMLCanvasElement !== "undefined") {
  Object.defineProperty(HTMLCanvasElement.prototype, "getContext", {
    configurable: true,
    value: () => null,
  });
}

const OVERVIEW: OverviewPayload = {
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
      shape: [8, 16, 16],
      spacing_mm: [2.0, 1.5, 1.5],
      coordinate_system: "LPS",
      intensity_unit: "HU",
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
  n_case_manifests: 1,
};

const STATUS_MIXED_ADAPTERS: WorkspaceStatusPayload = {
  preset_key: "rt_demo",
  session_mode: "imaging",
  has_imaging: true,
  available_presets: [],
  active_model_key: "pytorch_3d_cnn",
  active_model_compatible: true,
  available_models: [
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
    {
      key: "multimodal_fusion",
      name: "multimodal_fusion",
      framework: "pytorch",
      capabilities: ["predict", "activations", "gradients", "logits", "probabilities"],
      is_demo_adapter: true,
      weights_status: "synthetic_untrained",
      checkpoint_sha256: null,
      is_multimodal: true,
      compatible_with_session: true,
      output_names: ["seg", "cls"],
    },
    {
      key: "pytorch_3d_cnn",
      name: "studio_3d_segnet",
      framework: "pytorch",
      capabilities: ["predict", "activations", "gradients", "probabilities"],
      is_demo_adapter: true,
      weights_status: "synthetic_untrained",
      checkpoint_sha256: "abcdef1234567890",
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
  ],
  can_scan_dicom: true,
  can_export_slicer: false,
  can_load_tabular: true,
  has_torch: true,
  local_data_hints: [],
  local_tabular_hints: [],
};

describe("Post-critic polish regressions (UC-013..UC-017, UI-011..UI-018)", () => {
  it("ModelsProvenanceView defaults to compatible PyTorch adapters, warns on cached comparison mismatch, collapses cka_spatial_subsampled, and spaces Model / Scope text", async () => {
    const user = userEvent.setup();
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/comparison") {
        return new Response(
          JSON.stringify({
            model_a_name: "demo_segnet_ckpt_25",
            model_b_name: "demo_segnet_ckpt_05",
            output_name: "seg",
            prediction_max_abs_diff: 0.25,
            prediction_mean_abs_diff: 0.05,
            prediction_dice: 0.91,
            target_scalar_a: 0.6,
            target_scalar_b: 0.5,
            target_delta: -0.1,
            layer_cka: { stem: 0.95, relu: 0.92 },
            findings: [
              { code: "cka_spatial_subsampled", severity: "info", message: "Subsampled stem#0 to 512 spatial positions for CKA." },
              { code: "cka_spatial_subsampled", severity: "info", message: "Subsampled relu#0 to 512 spatial positions for CKA." },
              { code: "cka_spatial_subsampled", severity: "info", message: "Subsampled shared_refine#0 to 512 spatial positions for CKA." },
              { code: "cka_spatial_subsampled", severity: "info", message: "Subsampled shared_refine#1 to 512 spatial positions for CKA." },
              { code: "cka_spatial_subsampled", severity: "info", message: "Subsampled head#0 to 512 spatial positions for CKA." },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/workspace/compare-models") {
        return new Response(
          JSON.stringify({
            model_a_name: "studio_3d_segnet",
            model_b_name: "studio_3d_segnet_ckpt_05",
            output_name: "seg",
            prediction_max_abs_diff: 0.05,
            prediction_mean_abs_diff: 0.01,
            prediction_dice: 0.98,
            target_scalar_a: 0.55,
            target_scalar_b: 0.52,
            target_delta: -0.03,
            layer_cka: { relu: 0.99 },
            findings: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({}), { status: 200 });
    });

    const { rerender } = render(
      <ModelsProvenanceView
        overview={OVERVIEW}
        status={STATUS_MIXED_ADAPTERS}
        manifests={[
          {
            run_id: "run_1",
            workflow: "studio.demo",
            status: "completed",
            cache_key: "abc123def456",
            model: { name: "studio_3d_segnet" },
            outputs: { evaluation_scope: "full_volume" },
            findings: [],
          },
        ]}
        hasImaging={true}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    // Defaults to first two compatible PyTorch/activation adapters, not hu_threshold_blackbox
    expect(screen.getByLabelText("Compare model A")).toHaveValue("pytorch_3d_cnn");
    expect(screen.getByLabelText("Compare model B")).toHaveValue("pytorch_3d_cnn_ckpt_05");

    // Amber mismatch banner appears while cached demo_segnet_ckpt_25 vs demo_segnet_ckpt_05 is shown
    await waitFor(() => {
      expect(screen.getByTestId("comparison-mismatch-banner")).toHaveTextContent(
        "Displayed comparison: demo_segnet_ckpt_25 vs demo_segnet_ckpt_05 — click Compare Checkpoints to refresh",
      );
    });

    // 5 repeated cka_spatial_subsampled findings collapse into 1 summary banner
    const subsampledEntries = screen.getAllByText(/cka_spatial_subsampled/i);
    expect(subsampledEntries).toHaveLength(1);
    expect(
      screen.getByText(/Spatial CKA subsampling applied across 5 layers \(stem#0, relu#0, shared_refine#0, shared_refine#1, head#0\)\./),
    ).toBeInTheDocument();

    // Comparison / Live Evaluation grid uses items-start
    const evalCard = screen.getByText("Live Cohort Evaluation").closest("div.grid");
    expect(evalCard).toHaveClass("items-start");

    // Model / Scope cell has whitespace separation in DOM textContent
    const manifestTable = screen.getByRole("table", { name: "Run manifests" });
    expect(within(manifestTable).getByText("studio_3d_segnet").closest("td")?.textContent).toBe(
      "studio_3d_segnet full_volume",
    );

    // Clicking Compare Checkpoints refreshes comparison and clears mismatch banner
    await user.click(screen.getByTestId("btn-compare-models"));
    await waitFor(() => {
      expect(screen.queryByTestId("comparison-mismatch-banner")).not.toBeInTheDocument();
      expect(screen.getByText("0.9800")).toBeInTheDocument();
    });

    // CA-002: Rerendering with a new available_models reference (same preset_key)
    // must NOT refetch /api/comparison or overwrite the live comparison result.
    const comparisonFetchesBefore = fetchSpy.mock.calls.filter(([input]) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      return url === "/api/comparison";
    }).length;
    rerender(
      <ModelsProvenanceView
        overview={OVERVIEW}
        status={{
          ...STATUS_MIXED_ADAPTERS,
          available_models: [...STATUS_MIXED_ADAPTERS.available_models],
        }}
        manifests={[
          {
            run_id: "run_1",
            workflow: "studio.demo",
            status: "completed",
            cache_key: "abc123def456",
            model: { name: "studio_3d_segnet" },
            outputs: { evaluation_scope: "full_volume" },
            findings: [],
          },
        ]}
        hasImaging={true}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    const comparisonFetchesAfter = fetchSpy.mock.calls.filter(([input]) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      return url === "/api/comparison";
    }).length;
    expect(comparisonFetchesAfter).toBe(comparisonFetchesBefore);
    expect(screen.queryByTestId("comparison-mismatch-banner")).not.toBeInTheDocument();
    expect(screen.getByText("0.9800")).toBeInTheDocument();
  });

  it("ModelsProvenanceView does not refetch /api/comparison repeatedly when status is null (CA-002)", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(null), { status: 200 }),
    );
    const { rerender } = render(
      <ModelsProvenanceView
        overview={OVERVIEW}
        status={null}
        manifests={[]}
        hasImaging={true}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    rerender(
      <ModelsProvenanceView
        overview={{ ...OVERVIEW, n_manifests: 2 }}
        status={null}
        manifests={[]}
        hasImaging={true}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    await waitFor(() => {
      const comparisonCalls = fetchSpy.mock.calls.filter(([input]) => {
        const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
        return url === "/api/comparison";
      });
      expect(comparisonCalls).toHaveLength(1);
    });
  });

  it("NeuralExplorerView tightens 5-node graph width, uses accent stroke on reused nodes, flex-wrap occlusion controls, block ablation labels, and stacked μ/σ stats", async () => {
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
            crop_shape: [8, 16, 16],
            was_cropped: false,
            slice_index: 4,
            max_slice_index: 7,
            input_slice: [[0]],
            baseline_prob_slice: [[0.5]],
            baseline_mean_prob: 0.5,
            executed_graph: {
              model_name: "studio_3d_segnet",
              trace_method: "runtime_hooks",
              fx_traceable: false,
              nodes: [
                { node_id: "stem#0", module_name: "stem", module_type: "Conv3d", call_index: 0, execution_order: 0, parent_path: null, depth: 1, is_leaf: true, param_count: 10, input_shapes: [[1, 1, 8, 16, 16]], output_shapes: [[1, 4, 8, 16, 16]], dtype: "float32" },
                { node_id: "relu#0", module_name: "relu", module_type: "ReLU", call_index: 0, execution_order: 1, parent_path: null, depth: 1, is_leaf: true, param_count: 0, input_shapes: [[1, 4, 8, 16, 16]], output_shapes: [[1, 4, 8, 16, 16]], dtype: "float32" },
                { node_id: "shared_refine#0", module_name: "shared_refine", module_type: "Conv3d", call_index: 0, execution_order: 2, parent_path: null, depth: 1, is_leaf: true, param_count: 10, input_shapes: [[1, 4, 8, 16, 16]], output_shapes: [[1, 4, 8, 16, 16]], dtype: "float32" },
                { node_id: "shared_refine#1", module_name: "shared_refine", module_type: "Conv3d", call_index: 1, execution_order: 3, parent_path: null, depth: 1, is_leaf: true, param_count: 10, input_shapes: [[1, 4, 8, 16, 16]], output_shapes: [[1, 4, 8, 16, 16]], dtype: "float32" },
                { node_id: "head#0", module_name: "head", module_type: "Conv3d", call_index: 0, execution_order: 4, parent_path: null, depth: 1, is_leaf: true, param_count: 10, input_shapes: [[1, 4, 8, 16, 16]], output_shapes: [[1, 2, 8, 16, 16]], dtype: "float32" },
              ],
              edges: [
                { source: "input", target: "stem#0", tensor_shape: [1, 1, 8, 16, 16], dtype: "float32" },
                { source: "stem#0", target: "relu#0", tensor_shape: [1, 4, 8, 16, 16], dtype: "float32" },
                { source: "relu#0", target: "shared_refine#0", tensor_shape: [1, 4, 8, 16, 16], dtype: "float32" },
                { source: "shared_refine#0", target: "shared_refine#1", tensor_shape: [1, 4, 8, 16, 16], dtype: "float32" },
                { source: "shared_refine#1", target: "head#0", tensor_shape: [1, 4, 8, 16, 16], dtype: "float32" },
                { source: "head#0", target: "output", tensor_shape: [1, 2, 8, 16, 16], dtype: "float32" },
              ],
              reused_modules: ["shared_refine"],
              unexecuted_modules: [],
              findings: [],
            },
            layers: [
              { node_id: "relu#0", layer_name: "relu", module_type: "ReLU", call_index: 0, param_count: 0, output_shape: [1, 4, 8, 16, 16], n_channels: 2 },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.startsWith("/api/explorer/layer")) {
        return new Response(
          JSON.stringify({
            case_id: "DEMO_01",
            layer_name: "relu",
            slice_index: 4,
            global_min: 0,
            global_max: 1,
            channels: [
              { channel_index: 0, mean: 0.12, std: 0.34, zero_fraction: 0.1, is_dead: false, is_saturated: false, slice_map: [[0.1]] },
              { channel_index: 1, mean: 0.0, std: 0.0, zero_fraction: 1.0, is_dead: true, is_saturated: false, slice_map: [[0.0]] },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({}), { status: 200 });
    });

    render(
      <NeuralExplorerView
        overview={OVERVIEW}
        status={STATUS_MIXED_ADAPTERS}
        hasImaging={true}
        onOpenLoadData={() => undefined}
      />,
    );

    await waitFor(() => {
      const svg = screen.getByRole("img", { name: /Executed computation graph/i });
      expect(Number(svg.getAttribute("width"))).toBeLessThanOrEqual(900);
      const reusedRects = Array.from(svg.querySelectorAll('rect[data-reused="true"]'));
      expect(reusedRects).toHaveLength(2);
      for (const rect of reusedRects) {
        expect(rect.getAttribute("stroke")).toBe("var(--accent)");
      }
    });

    // Spherical Occlusion Probe flex-wrap layout and wide Fill input
    const occBtn = screen.getByTestId("btn-run-occlusion");
    expect(occBtn).toHaveClass("shrink-0");
    expect(occBtn.parentElement).toHaveClass("flex", "flex-wrap");
    expect(screen.getByLabelText("Fill")).toHaveClass("w-24");

    // Controlled Channel Ablation block label wrappers
    expect(screen.getByText("Channel Index")).toHaveClass("block");
    expect(screen.getByText("Mode")).toHaveClass("block");

    // Layer Feature Maps stacked μ= and σ= lines
    await user.click(screen.getByTestId("btn-load-layer-maps"));
    await waitFor(() => {
      const muText = screen.getByText("μ=0.12");
      expect(muText.parentElement).toHaveClass("flex-col");
      expect(screen.getByText("σ=0.34")).toBeInTheDocument();
    });
  });

  it("Sidebar widens to w-64 with untruncated tabular-mode labels; TopBar theme toggle matches Export JSON chrome; Select renders custom ChevronDown", () => {
    const { container } = render(
      <div>
        <Sidebar
          activeSection="overview"
          onSelectSection={() => undefined}
          collapsed={false}
          onToggleCollapsed={() => undefined}
          hasImaging={false}
        />
        <TopBar
          activeSection="overview"
          hasImaging={false}
          status={STATUS_MIXED_ADAPTERS}
          findings={[]}
          theme="dark"
          onToggleTheme={() => undefined}
          onOpenFindings={() => undefined}
          onOpenLoadData={() => undefined}
        />
        <Select aria-label="Sample select" defaultValue="a">
          <option value="a">Alpha</option>
        </Select>
      </div>,
    );

    const aside = screen.getByRole("complementary", { name: "Primary navigation" });
    expect(aside).toHaveClass("w-64");
    const neuralLabel = screen.getByText("Neural Explorer");
    expect(neuralLabel).toHaveClass("whitespace-nowrap");
    expect(neuralLabel).not.toHaveClass("truncate");

    const themeBtn = screen.getByRole("button", { name: "Switch to light theme" });
    expect(themeBtn.className).toContain("bg-[var(--bg-elevated)]");
    expect(themeBtn.className).toContain("border-[var(--border-subtle)]");

    const selectEl = screen.getByLabelText("Sample select");
    expect(selectEl).toHaveClass("appearance-none", "pr-7");
    expect(container.querySelector("svg.pointer-events-none")).not.toBeNull();
  });

  it("OverviewView, FindingsBannerList, and FindingsDrawer avoid break-all and align Overview uneven grid with items-start", () => {
    const findings = [
      {
        code: "long_machine_readable_finding_code_example",
        severity: "warning" as const,
        message: "Sample diagnostic warning.",
        source: "Test",
      },
    ];
    const { container } = render(
      <div>
        <OverviewView
          overview={OVERVIEW}
          status={STATUS_MIXED_ADAPTERS}
          tabular={null}
          findings={findings}
          onOpenFindings={() => undefined}
          onOpenLoadData={() => undefined}
        />
        <FindingsBannerList findings={findings} />
        <FindingsDrawer open={true} onClose={() => undefined} findings={findings} />
      </div>,
    );

    expect(container.innerHTML).not.toContain("break-all");
    const metaCard = screen.getByText("Cohort Metadata").closest("div.grid");
    expect(metaCard).toHaveClass("items-start");
  });

  it("LineCurveChart guarantees explicit 0 tick on zero-crossing Y-axes and paintOrder stroke halo on marker labels", () => {
    expect(buildLinearTicksWithZero(-0.08, 0.14, 5)).toContain(0);

    const { container } = render(
      <LineCurveChart
        title="DCA Check"
        xLabel="Threshold"
        yLabel="Net benefit"
        horizontalZero
        yDomain={[-0.08, 0.14]}
        series={[{ id: "m", label: "Model", x: [0.1, 0.5, 0.9], y: [0.08, 0.02, -0.05] }]}
        markers={[{ x: 0.5, y: 0.02, label: "t=0.50" }]}
      />,
    );

    const zeroTicks = Array.from(container.querySelectorAll("svg text")).filter(
      (t) => t.textContent?.trim() === "0",
    );
    expect(zeroTicks.length).toBeGreaterThanOrEqual(1);

    const markerLabel = screen.getByText("t=0.50");
    expect(markerLabel).toHaveAttribute("paint-order", "stroke");
    expect(markerLabel).toHaveAttribute("stroke", "var(--bg-surface)");
  });
});
