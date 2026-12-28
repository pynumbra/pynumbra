import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import type {
  ExplorerOverviewPayload,
  OverviewPayload,
  SlicePayload,
  VoxelPayload,
  WorkspaceStatusPayload,
} from "@/lib/types";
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

function hexLuminance(hex: string): number {
  const clean = hex.replace("#", "");
  const r = Number.parseInt(clean.slice(0, 2), 16) / 255;
  const g = Number.parseInt(clean.slice(2, 4), 16) / 255;
  const b = Number.parseInt(clean.slice(4, 6), 16) / 255;
  const linear = (c: number) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b);
}

function contrastRatio(hexA: string, hexB: string): number {
  const l1 = hexLuminance(hexA);
  const l2 = hexLuminance(hexB);
  const [hi, lo] = l1 >= l2 ? [l1, l2] : [l2, l1];
  return (hi + 0.05) / (lo + 0.05);
}

const BRAIN_OVERVIEW: OverviewPayload = {
  title: "Brain SRS Multimodal (Synthetic)",
  is_synthetic_demo: true,
  session_mode: "imaging",
  has_imaging: true,
  n_cases: 1,
  has_tabular: false,
  n_tabular_samples: 0,
  cases: [
    {
      case_id: "BRAIN_01",
      shape: [8, 16, 16],
      spacing_mm: [1.5, 1.0, 1.0],
      coordinate_system: "LPS",
      intensity_unit: "norm_t1c",
      available_reference_masks: ["gtv"],
      default_reference_mask_key: "gtv",
      has_prediction_mask: true,
      has_error_map: true,
      available_overlays: {},
    },
  ],
  model_spec: { name: "brain_multimodal_fusion", framework: "pytorch", task: "multitask" },
  has_cohort: true,
  has_graph: true,
  has_channels: true,
  has_comparison: true,
  has_analytics: true,
  has_interventions: true,
  has_discovery: false,
  has_nlp: false,
  n_manifests: 1,
  n_case_manifests: 1,
};

const DICOM_OVERVIEW: OverviewPayload = {
  ...BRAIN_OVERVIEW,
  title: "External DICOM Study",
  is_synthetic_demo: false,
  cases: [
    {
      case_id: "DICOM_CASE_01",
      shape: [12, 32, 32],
      spacing_mm: [2.0, 1.0, 1.0],
      coordinate_system: "LPS",
      intensity_unit: "HU",
      available_reference_masks: ["primary"],
      default_reference_mask_key: "primary",
      has_prediction_mask: true,
      has_error_map: true,
      available_overlays: {},
    },
  ],
};

const STATUS: WorkspaceStatusPayload = {
  preset_key: "brain_rn_multimodal",
  session_mode: "imaging",
  has_imaging: true,
  available_presets: [],
  active_model_key: "multimodal_fusion",
  active_model_compatible: true,
  available_models: [
    {
      key: "multimodal_fusion",
      name: "brain_multimodal_fusion",
      framework: "pytorch",
      capabilities: ["predict", "activations", "probabilities"],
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
  can_export_slicer: true,
  can_load_tabular: true,
  has_torch: true,
  local_data_hints: [],
  local_tabular_hints: [],
};

function makeExplorerPayload(caseId: string, modelKey: string): ExplorerOverviewPayload {
  const isMultimodal = modelKey === "multimodal_fusion";
  return {
    case_id: caseId,
    model_key: modelKey,
    model_spec: { name: modelKey, framework: "pytorch", task: "segmentation" },
    is_multimodal: isMultimodal,
    modalities_present: isMultimodal
      ? { t1c_mri: true, flair_mri: true, rcbv_perfusion: false, clinical_history: true }
      : { ct: true },
    branch_present: isMultimodal
      ? { t1c_mri: true, flair_mri: true, rcbv_perfusion: false, clinical_history: true }
      : null,
    branch_provenance: isMultimodal
      ? {
          t1c_mri: "primary_image",
          flair_mri: "overlay",
          rcbv_perfusion: "missing",
          clinical_history: "synthetic_broadcast_tensor",
        }
      : null,
    branch_simulated: isMultimodal
      ? { t1c_mri: false, flair_mri: false, rcbv_perfusion: false, clinical_history: true }
      : null,
    compatible_with_case: true,
    active_branches: isMultimodal
      ? { t1c_mri: true, flair_mri: true, rcbv_perfusion: false, clinical_history: true }
      : null,
    branch_norms: isMultimodal
      ? { t1c_mri: 2.5, flair_mri: 1.8, rcbv_perfusion: 0.0, clinical_history: 0.5 }
      : null,
    cls_probs: isMultimodal ? [0.62, 0.38] : null,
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
        output_shape: [1, 2, 4, 8, 8],
        n_channels: 2,
      },
    ],
  };
}

describe("m04 pre-merge polish regressions", () => {
  it("computes effectiveCaseId synchronously so replacing BRAIN_01 with DICOM_CASE_01 emits zero requests for stale BRAIN_01 (UC-021 / UI-022)", async () => {
    const requestedUrls: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      requestedUrls.push(url);
      if (url.includes("case_id=BRAIN_01")) {
        return new Response(JSON.stringify(makeExplorerPayload("BRAIN_01", "multimodal_fusion")), {
          status: 200,
        });
      }
      if (url.includes("case_id=DICOM_CASE_01")) {
        return new Response(
          JSON.stringify(makeExplorerPayload("DICOM_CASE_01", "pytorch_3d_cnn")),
          { status: 200 },
        );
      }
      return new Response(JSON.stringify({ error: "unexpected" }), { status: 400 });
    });

    const { rerender } = render(
      <NeuralExplorerView
        overview={BRAIN_OVERVIEW}
        status={STATUS}
        hasImaging={true}
        datasetReloadToken={0}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(requestedUrls).toContain("/api/explorer/overview?case_id=BRAIN_01");
    });

    // Clear recorded URLs and switch dataset to DICOM_CASE_01 while NeuralExplorerView stays mounted
    requestedUrls.length = 0;
    rerender(
      <NeuralExplorerView
        overview={DICOM_OVERVIEW}
        status={{ ...STATUS, preset_key: "dicom_study", active_model_key: "pytorch_3d_cnn" }}
        hasImaging={true}
        datasetReloadToken={1}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(requestedUrls).toContain("/api/explorer/overview?case_id=DICOM_CASE_01");
    });

    expect(requestedUrls.filter((u) => u.includes("BRAIN_01"))).toHaveLength(0);
    expect(screen.getByLabelText("Select imaging case")).toHaveValue("DICOM_CASE_01");
  });

  it("displays muted GATED OFF badge when a present multimodal branch is unchecked (UC-022 / UI-024)", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith("/api/explorer/overview")) {
        return new Response(JSON.stringify(makeExplorerPayload("BRAIN_01", "multimodal_fusion")), {
          status: 200,
        });
      }
      if (url === "/api/explorer/multimodal-probe") {
        return new Response(
          JSON.stringify({
            case_id: "BRAIN_01",
            active_branches: {
              t1c_mri: true,
              flair_mri: false,
              rcbv_perfusion: false,
              clinical_history: true,
            },
            branch_norms: {
              t1c_mri: 2.5,
              flair_mri: 0.0,
              rcbv_perfusion: 0.0,
              clinical_history: 0.5,
            },
            fusion_l2_shift: 1.8,
            recurrence_prob_delta: -0.05,
            seg_prob_delta: -0.02,
          }),
          { status: 200 },
        );
      }
      return new Response("{}", { status: 404 });
    });

    render(
      <NeuralExplorerView
        overview={BRAIN_OVERVIEW}
        status={STATUS}
        hasImaging={true}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("branch-status-badge-flair_mri")).toHaveTextContent("PRESENT");
      expect(screen.getByTestId("branch-status-badge-rcbv_perfusion")).toHaveTextContent(
        "MISSING/UNAVAILABLE",
      );
    });

    const flairCheckbox = screen.getByRole("checkbox", { name: /flair_mri/i });
    expect(flairCheckbox).toBeChecked();
    await user.click(flairCheckbox);

    await waitFor(() => {
      const flairBadge = screen.getByTestId("branch-status-badge-flair_mri");
      expect(flairBadge).toHaveTextContent("GATED OFF");
      expect(flairBadge.className).toContain("border-dashed");
      expect(flairBadge.closest("div")).toHaveTextContent("L2 norm: 0.000");
      // Other checked branch remains PRESENT; absent branch remains MISSING/UNAVAILABLE
      expect(screen.getByTestId("branch-status-badge-t1c_mri")).toHaveTextContent("PRESENT");
      expect(screen.getByTestId("branch-status-badge-rcbv_perfusion")).toHaveTextContent(
        "MISSING/UNAVAILABLE",
      );
    });
  });

  it("wraps MPR plane-header dots, overlay legend swatches, and crosshair swatches in high-contrast dark backing chips (UC-023 / UI-023)", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/slice?")) {
        const plane = url.includes("coronal")
          ? "coronal"
          : url.includes("sagittal")
            ? "sagittal"
            : "axial";
        const payload: SlicePayload = {
          case_id: "DICOM_CASE_01",
          plane,
          index: 0,
          max_index: 11,
          stride: 1,
          stride_r: 1,
          stride_c: 1,
          shape_3d: [12, 32, 32],
          spacing_mm: [2, 1, 1],
          height: 4,
          width: 4,
          pixel_aspect: 1,
          physical_height_mm: 4,
          physical_width_mm: 4,
          flip_vertical: false,
          intensity_unit: "HU",
          volume_min: -1000,
          volume_max: 500,
          image: [[0]],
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
        return new Response(JSON.stringify(payload), { status: 200 });
      }
      const voxel: VoxelPayload = {
        case_id: "DICOM_CASE_01",
        voxel_index: [0, 0, 0],
        lps_mm: [0, 0, 0],
        coordinate_system: "LPS",
        intensity: 0,
        intensity_unit: "HU",
        reference_mask_key: "primary",
        in_reference_mask: false,
        in_prediction_mask: false,
        error_code: 0,
        overlays: {},
      };
      return new Response(JSON.stringify(voxel), { status: 200 });
    });

    render(
      <MprView
        overview={DICOM_OVERVIEW}
        status={{ ...STATUS, preset_key: "dicom_study", active_model_key: "pytorch_3d_cnn" }}
        hasImaging={true}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("0.00 HU")).toBeInTheDocument();
    });

    const chipIds = [
      "mpr-header-dot-chip-axial",
      "mpr-header-dot-chip-coronal",
      "mpr-header-dot-chip-sagittal",
      "legend-swatch-chip-ref",
      "legend-swatch-chip-pred",
      "legend-swatch-chip-tp",
      "legend-swatch-chip-fp",
      "legend-swatch-chip-fn",
      "legend-swatch-chip-unevaluated",
      "crosshair-legend-chip-axial",
      "crosshair-legend-chip-coronal",
      "crosshair-legend-chip-sagittal",
    ];
    for (const id of chipIds) {
      const chip = screen.getByTestId(id);
      expect(chip.className).toContain("bg-[#0b0d12]");
    }

    // Verify WCAG 1.4.11 non-text contrast (>= 3.0:1) against light surfaces and sagittal yellow inside chip
    expect(contrastRatio("#0b0d12", "#ffffff")).toBeGreaterThanOrEqual(3.0);
    expect(contrastRatio("#0b0d12", "#eef1f7")).toBeGreaterThanOrEqual(3.0);
    expect(contrastRatio("#f0e442", "#0b0d12")).toBeGreaterThanOrEqual(3.0);
    expect(contrastRatio("#56b4e9", "#0b0d12")).toBeGreaterThanOrEqual(3.0);
    expect(contrastRatio("#e69f00", "#0b0d12")).toBeGreaterThanOrEqual(3.0);
  });

  it("truncates/clips overflowing ExecutedGraphSvg node labels with full title tooltip and displays ScalarCanvas vmin/vmax colorbars (UI-026)", async () => {
    const user = userEvent.setup();
    const longModuleName = "rcbv_perfusion_residual_encoder_block";
    const longShape = [1, 32, 128, 128, 128];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith("/api/explorer/overview")) {
        const payload = makeExplorerPayload("DICOM_CASE_01", "pytorch_3d_cnn");
        payload.executed_graph = {
          model_name: "long_name_net",
          trace_method: "runtime_hooks",
          fx_traceable: false,
          nodes: [
            {
              node_id: `${longModuleName}#0`,
              module_name: longModuleName,
              module_type: "ConvTranspose3d",
              call_index: 0,
              execution_order: 0,
              parent_path: null,
              depth: 1,
              is_leaf: true,
              param_count: 100,
              input_shapes: [longShape],
              output_shapes: [longShape],
              dtype: "float32",
            },
          ],
          edges: [
            { source: "input", target: `${longModuleName}#0`, tensor_shape: longShape, dtype: "float32" },
            { source: `${longModuleName}#0`, target: "output", tensor_shape: longShape, dtype: "float32" },
          ],
          reused_modules: [],
          unexecuted_modules: [],
          findings: [],
        };
        return new Response(JSON.stringify(payload), { status: 200 });
      }
      if (url.startsWith("/api/explorer/layer")) {
        return new Response(
          JSON.stringify({
            case_id: "DICOM_CASE_01",
            layer_name: "conv1",
            slice_index: 2,
            global_min: -0.25,
            global_max: 3.5,
            channels: [
              {
                channel_index: 0,
                mean: 0.4,
                std: 0.6,
                zero_fraction: 0.05,
                is_dead: false,
                is_saturated: false,
                slice_map: [
                  [-0.25, 1.0],
                  [2.0, 3.5],
                ],
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (url === "/api/explorer/ablate-channels") {
        return new Response(
          JSON.stringify({
            case_id: "DICOM_CASE_01",
            layer_name: "conv1",
            channels: [0],
            mode: "zero",
            baseline_scalar: 0.5,
            intervened_scalar: 0.495,
            target_delta: -0.005,
            delta_vs_control: -0.002,
            baseline_prob_slice: [[0.5]],
            intervened_prob_slice: [[0.495]],
            diff_slice: [[-0.005]],
          }),
          { status: 200 },
        );
      }
      return new Response("{}", { status: 404 });
    });

    render(
      <NeuralExplorerView
        overview={DICOM_OVERVIEW}
        status={{ ...STATUS, preset_key: "dicom_study", active_model_key: "pytorch_3d_cnn" }}
        hasImaging={true}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      const labelEl = screen.getByTestId(`graph-node-label-${longModuleName}#0`);
      expect(labelEl.textContent).toContain("…");
      expect(labelEl.textContent!.length).toBeLessThanOrEqual(18);
      expect(labelEl.parentElement?.getAttribute("clip-path")).toMatch(/^url\(#graph-node-clip-/);

      const nodeGroup = labelEl.closest("g[data-node-id]");
      const titleEl = nodeGroup?.querySelector("title");
      expect(titleEl?.textContent).toContain(longModuleName);
      expect(titleEl?.textContent).toContain("1×32×128×128×128");
    });

    await user.click(screen.getByTestId("btn-load-layer-maps"));
    await waitFor(() => {
      const colorbars = screen.getAllByTestId("scalar-colorbar");
      expect(colorbars.length).toBeGreaterThanOrEqual(1);
      expect(screen.getByTestId("scalar-colorbar-vmin")).toHaveTextContent("-0.250");
      expect(screen.getByTestId("scalar-colorbar-vmax")).toHaveTextContent("3.50");
    });

    await user.click(screen.getByTestId("btn-run-ablation"));
    await waitFor(() => {
      const vmins = screen.getAllByTestId("scalar-colorbar-vmin").map((el) => el.textContent);
      const vmaxs = screen.getAllByTestId("scalar-colorbar-vmax").map((el) => el.textContent);
      expect(vmins).toContain("-5.0e-3");
      expect(vmaxs).toContain("5.0e-3");
    });
  });
});
