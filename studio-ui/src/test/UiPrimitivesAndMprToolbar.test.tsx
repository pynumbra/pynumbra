import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Button } from "@/components/ui/button";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { Select } from "@/components/ui/select";
import type { OverviewPayload, WorkspaceStatusPayload } from "@/lib/types";
import { MprView } from "@/views/MprView";

afterEach(() => {
  vi.restoreAllMocks();
});

function mockCanvas2dContext() {
  Object.defineProperty(HTMLCanvasElement.prototype, "getContext", {
    configurable: true,
    value: () => ({
      clearRect: vi.fn(),
      fillRect: vi.fn(),
      createImageData: (w: number, h: number) => ({
        width: w,
        height: h,
        data: new Uint8ClampedArray(w * h * 4),
      }),
      putImageData: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
    }),
  });
}

const OVERVIEW: OverviewPayload = {
  title: "UI Polish Test Study",
  is_synthetic_demo: false,
  session_mode: "imaging",
  has_imaging: true,
  n_cases: 1,
  has_tabular: false,
  n_tabular_samples: 0,
  cases: [
    {
      case_id: "CASE_POLISH_01",
      subgroup: null,
      shape: [8, 20, 30],
      spacing_mm: [2.5, 1.0, 1.0],
      coordinate_system: "LPS",
      intensity_unit: "HU",
      modalities_present: { ct: true },
      available_reference_masks: ["GTV"],
      default_reference_mask_key: "GTV",
      available_overlays: { dose: { label: "Dose", intensity_unit: "Gy", colormap: "turbo" } },
      has_prediction_mask: false,
      has_error_map: false,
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

const STATUS: WorkspaceStatusPayload = {
  preset_key: "rt_demo",
  session_mode: "imaging",
  has_imaging: true,
  available_presets: [],
  active_model_key: null,
  active_model_compatible: true,
  available_models: [],
  can_scan_dicom: true,
  can_export_slicer: false,
  can_load_tabular: true,
  has_torch: false,
  local_data_hints: [],
  local_tabular_hints: [],
};

function makeSlice(plane: "axial" | "coronal" | "sagittal", idx: number) {
  const h = plane === "axial" ? 20 : 8;
  const w = plane === "sagittal" ? 20 : 30;
  return {
    case_id: "CASE_POLISH_01",
    plane,
    index: idx,
    max_index: plane === "axial" ? 7 : plane === "coronal" ? 19 : 29,
    shape_3d: [8, 20, 30],
    spacing_mm: [2.5, 1.0, 1.0],
    height: h,
    width: w,
    stride_r: 1,
    stride_c: 1,
    flip_vertical: plane !== "axial",
    physical_width_mm: plane === "sagittal" ? 20 : 30,
    physical_height_mm: plane === "axial" ? 20 : 40,
    coordinate_system: "LPS",
    intensity_unit: "HU",
    volume_min: -1000,
    volume_max: 500,
    image: Array.from({ length: h }, () => Array.from({ length: w }, () => 40)),
    reference_mask: null,
    prediction_mask: null,
    error_map: null,
    overlay_map: null,
    overlay_min: 0,
    overlay_max: 1,
    overlay_meta: null,
  };
}

describe("Shared UI control primitives", () => {
  it("Select preserves native keyboard/option behavior, custom chevron, size variants, and color-scheme inheritance", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    const { container } = render(
      <div className="space-y-2">
        <Select
          aria-label="Primary select"
          size="default"
          defaultValue="a"
          onChange={onChange}
          selectClassName="font-mono"
        >
          <option value="a">Alpha</option>
          <option value="b">Beta</option>
        </Select>
        <Select aria-label="Compact select" size="sm" disabled defaultValue="a">
          <option value="a">Alpha</option>
        </Select>
      </div>,
    );

    const primary = screen.getByLabelText("Primary select");
    expect(primary).toHaveClass("h-8", "appearance-none", "pr-7", "font-mono", "[color-scheme:inherit]");
    await user.selectOptions(primary, "b");
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(primary).toHaveValue("b");

    const compact = screen.getByLabelText("Compact select");
    expect(compact).toHaveClass("h-7", "pr-6");
    expect(compact).toBeDisabled();

    expect(container.querySelectorAll("svg.pointer-events-none")).toHaveLength(2);
  });

  it("SegmentedControl enforces group aria-pressed semantics and skips disabled options", async () => {
    const user = userEvent.setup();
    function Harness() {
      const [val, setVal] = useState<"grid" | "stacked" | "single">("grid");
      return (
        <SegmentedControl
          ariaLabel="Layout mode"
          value={val}
          onValueChange={setVal}
          options={[
            { value: "grid", label: "3-Up Grid" },
            { value: "stacked", label: "Stacked", disabled: true },
            { value: "single", label: "Single" },
          ]}
        />
      );
    }

    render(<Harness />);
    const group = screen.getByRole("group", { name: "Layout mode" });
    const gridBtn = within(group).getByRole("button", { name: "3-Up Grid" });
    const stackedBtn = within(group).getByRole("button", { name: "Stacked" });
    const singleBtn = within(group).getByRole("button", { name: "Single" });

    expect(gridBtn).toHaveAttribute("aria-pressed", "true");
    expect(stackedBtn).toBeDisabled();
    expect(singleBtn).toHaveAttribute("aria-pressed", "false");

    await user.click(stackedBtn);
    expect(gridBtn).toHaveAttribute("aria-pressed", "true");

    await user.click(singleBtn);
    expect(singleBtn).toHaveAttribute("aria-pressed", "true");
    expect(gridBtn).toHaveAttribute("aria-pressed", "false");
  });

  it("SegmentedControl tablist mode supports roving tabIndex and keyboard navigation skipping disabled tabs", async () => {
    const user = userEvent.setup();
    function TabHarness() {
      const [val, setVal] = useState<"one" | "two" | "three">("one");
      return (
        <SegmentedControl
          mode="tablist"
          ariaLabel="Demo tabs"
          value={val}
          onValueChange={setVal}
          options={[
            { value: "one", label: "One", id: "t-one", ariaControls: "p-one" },
            { value: "two", label: "Two", disabled: true, id: "t-two", ariaControls: "p-two" },
            { value: "three", label: "Three", id: "t-three", ariaControls: "p-three" },
          ]}
        />
      );
    }

    render(<TabHarness />);
    const tablist = screen.getByRole("tablist", { name: "Demo tabs" });
    const tabOne = within(tablist).getByRole("tab", { name: "One" });
    const tabThree = within(tablist).getByRole("tab", { name: "Three" });

    expect(tabOne).toHaveAttribute("aria-selected", "true");
    expect(tabOne).toHaveAttribute("tabindex", "0");
    expect(tabThree).toHaveAttribute("aria-selected", "false");
    expect(tabThree).toHaveAttribute("tabindex", "-1");

    tabOne.focus();
    await user.keyboard("{ArrowRight}");
    expect(tabThree).toHaveFocus();
    expect(tabThree).toHaveAttribute("aria-selected", "true");
    expect(tabOne).toHaveAttribute("tabindex", "-1");

    await user.keyboard("{Home}");
    expect(tabOne).toHaveFocus();
    expect(tabOne).toHaveAttribute("aria-selected", "true");

    await user.keyboard("{End}");
    expect(tabThree).toHaveFocus();
    expect(tabThree).toHaveAttribute("aria-selected", "true");
  });

  it("Button exposes xs/sm/default/icon size hierarchy and distinct primary vs secondary variants", () => {
    render(
      <div>
        <Button size="xs" variant="ghost">XS</Button>
        <Button size="sm" variant="outline">SM</Button>
        <Button size="default" variant="default">Primary</Button>
        <Button size="default" variant="secondary">Secondary</Button>
        <Button size="icon" aria-label="Icon btn">X</Button>
      </div>,
    );

    expect(screen.getByRole("button", { name: "XS" })).toHaveClass("h-6", "text-[10px]");
    expect(screen.getByRole("button", { name: "SM" })).toHaveClass("h-7", "text-[11px]");
    expect(screen.getByRole("button", { name: "Primary" })).toHaveClass(
      "h-8",
      "bg-[var(--accent)]",
    );
    expect(screen.getByRole("button", { name: "Secondary" })).toHaveClass(
      "h-8",
      "bg-[var(--bg-elevated)]",
    );
    expect(screen.getByRole("button", { name: "Icon btn" })).toHaveClass("h-8", "w-8");
  });
});

describe("MprView compact full-width toolbar", () => {
  it("folds layout switcher, single plane picker, and pointer tools into one compact toolbar with no size selector", async () => {
    const user = userEvent.setup();
    mockCanvas2dContext();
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
        return new Response(
          JSON.stringify({
            case_id: "CASE_POLISH_01",
            index_src: [4, 10, 15],
            lps_mm: [10.0, 10.0, 15.0],
            intensity: 40,
            intensity_unit: "HU",
            in_reference_mask: false,
            in_prediction_mask: false,
            error_code: 0,
            overlays: {},
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    render(
      <MprView
        overview={OVERVIEW}
        status={STATUS}
        hasImaging={true}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("mpr-plane-axial")).toBeInTheDocument();
    });

    // No size controls anywhere
    expect(screen.queryByRole("group", { name: /viewport size/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Standard" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Wide" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Full" })).not.toBeInTheDocument();

    // All primary controls live inline inside mpr-toolbar
    const toolbar = screen.getByTestId("mpr-toolbar");
    expect(within(toolbar).getByLabelText("Select imaging case")).toBeInTheDocument();
    expect(within(toolbar).getByLabelText("Scalar overlay map")).toBeInTheDocument();
    expect(within(toolbar).getByRole("group", { name: "MPR layout mode" })).toBeInTheDocument();
    expect(within(toolbar).getByRole("group", { name: "MPR pointer tool" })).toBeInTheDocument();
    expect(within(toolbar).getByTestId("mpr-toggle-crosshairs")).toBeInTheDocument();
    expect(within(toolbar).getByLabelText("Zoom factor")).toBeInTheDocument();
    expect(within(toolbar).getByRole("button", { name: /reset zoom/i })).toBeInTheDocument();

    // Switching to Single renders plane picker inline inside the SAME toolbar
    await user.click(within(toolbar).getByTestId("mpr-layout-single"));
    expect(within(toolbar).getByRole("group", { name: "Active single plane" })).toBeInTheDocument();

    // Zoom > 1 enables Pan tool; Reset returns to 1.0x and Crosshair mode
    fireEvent.change(within(toolbar).getByLabelText("Zoom factor"), { target: { value: "1.8" } });
    const panBtn = within(toolbar).getByTestId("mpr-tool-pan");
    expect(panBtn).not.toBeDisabled();
    await user.click(panBtn);
    expect(panBtn).toHaveAttribute("aria-pressed", "true");

    await user.click(within(toolbar).getByRole("button", { name: /reset zoom/i }));
    expect(within(toolbar).getByTestId("mpr-tool-crosshair")).toHaveAttribute("aria-pressed", "true");
    expect(within(toolbar).getByTestId("mpr-tool-pan")).toBeDisabled();

    // Full-width container across all modes
    const planesContainer = screen.getByTestId("mpr-planes-container");
    expect(planesContainer).toHaveClass("w-full");
    expect(planesContainer).not.toHaveClass("max-w-5xl", "max-w-[1440px]");
  });

  it("maintains chevron right-padding clearance on MPR toolbar Selects (CA-001) and suppresses dangling Group 2 divider in Single mode (CA-002)", async () => {
    const user = userEvent.setup();
    mockCanvas2dContext();
    const multiCaseOverview: OverviewPayload = {
      ...OVERVIEW,
      n_cases: 2,
      cases: [
        {
          ...OVERVIEW.cases[0]!,
          case_id: "PORTRAIT_TEST_01",
          available_overlays: {
            dose: { label: "Predicted Dose", intensity_unit: "Gy", colormap: "turbo" },
            ig: { label: "IG Attribution", intensity_unit: "ig_unit", colormap: "rdbu" },
          },
        },
        {
          ...OVERVIEW.cases[0]!,
          case_id: "DICOM_CASE_02",
        },
      ],
    };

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
        return new Response(
          JSON.stringify({
            case_id: "PORTRAIT_TEST_01",
            index_src: [4, 10, 15],
            lps_mm: [10.0, 10.0, 15.0],
            intensity: 40,
            intensity_unit: "HU",
            in_reference_mask: false,
            in_prediction_mask: false,
            error_code: 0,
            overlays: {},
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    const { unmount } = render(
      <MprView
        overview={multiCaseOverview}
        status={STATUS}
        hasImaging={true}
        onOpenLoadData={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("mpr-plane-axial")).toBeInTheDocument();
    });

    // CA-001: Multi-case Select & Overlay Select must keep pr-7 clearance (not pr-5)
    const multiCaseSelect = screen.getByLabelText("Select imaging case");
    const overlaySelect = screen.getByLabelText("Scalar overlay map");
    expect(multiCaseSelect).toHaveClass("pr-7");
    expect(multiCaseSelect).not.toHaveClass("pr-5");
    expect(overlaySelect).toHaveClass("pr-7");
    expect(overlaySelect).not.toHaveClass("pr-5");
    expect(multiCaseSelect.parentElement).toHaveClass("w-[9.5rem]");
    expect(overlaySelect.parentElement).toHaveClass("w-40");

    // CA-002: Dynamic same-row wrapping divider detection (no hardcoded viewport breakpoints)
    const groupCase = screen.getByTestId("mpr-toolbar-group-case");
    const groupLayout = screen.getByTestId("mpr-toolbar-group-layout");
    const groupTools = screen.getByTestId("mpr-toolbar-group-tools");

    let tops: [number, number, number] = [7, 7, 7];
    for (const [idx, el] of [groupCase, groupLayout, groupTools].entries()) {
      Object.defineProperty(el, "offsetTop", {
        configurable: true,
        get: () => tops[idx],
      });
    }

    // 1. All three groups on one row -> both Group 1 and Group 2 show right divider
    act(() => {
      window.dispatchEvent(new Event("resize"));
    });
    expect(groupCase).toHaveAttribute("data-divider-right", "true");
    expect(groupCase).toHaveClass("border-r", "pr-2");
    expect(groupLayout).toHaveAttribute("data-divider-right", "true");
    expect(groupLayout).toHaveClass("border-r", "pr-2");

    // 2. Group 3 wraps to row 2 (e.g., Single mode or 1400px-1420px Grid/Stacked) -> Group 2 hides trailing divider
    await user.click(screen.getByTestId("mpr-layout-single"));
    expect(within(screen.getByTestId("mpr-toolbar")).getByRole("group", { name: "Active single plane" })).toBeInTheDocument();
    tops = [7, 7, 45];
    act(() => {
      window.dispatchEvent(new Event("resize"));
    });
    expect(groupCase).toHaveAttribute("data-divider-right", "true");
    expect(groupCase).toHaveClass("border-r");
    expect(groupLayout).toHaveAttribute("data-divider-right", "false");
    expect(groupLayout).not.toHaveClass("border-r");
    expect(groupLayout).toHaveClass("pr-[9px]");

    // 3. All three groups wrap onto separate rows -> neither Group 1 nor Group 2 shows a dangling divider
    tops = [7, 45, 83];
    act(() => {
      window.dispatchEvent(new Event("resize"));
    });
    expect(groupCase).toHaveAttribute("data-divider-right", "false");
    expect(groupCase).not.toHaveClass("border-r");
    expect(groupLayout).toHaveAttribute("data-divider-right", "false");
    expect(groupLayout).not.toHaveClass("border-r");

    // 4. Stacked restores single row -> both dividers return cleanly
    await user.click(screen.getByTestId("mpr-layout-stacked"));
    tops = [7, 7, 7];
    act(() => {
      window.dispatchEvent(new Event("resize"));
    });
    expect(groupCase).toHaveAttribute("data-divider-right", "true");
    expect(groupLayout).toHaveAttribute("data-divider-right", "true");

    // 5. Fallback to getBoundingClientRect().top when offsetTop === 0
    tops = [0, 0, 0];
    vi.spyOn(groupCase, "getBoundingClientRect").mockReturnValue({ top: 100 } as DOMRect);
    vi.spyOn(groupLayout, "getBoundingClientRect").mockReturnValue({ top: 100 } as DOMRect);
    vi.spyOn(groupTools, "getBoundingClientRect").mockReturnValue({ top: 140 } as DOMRect);
    act(() => {
      window.dispatchEvent(new Event("resize"));
    });
    expect(groupCase).toHaveAttribute("data-divider-right", "true");
    expect(groupLayout).toHaveAttribute("data-divider-right", "false");

    unmount();

    // Also verify single-case Select keeps pr-7 clearance (not pr-5)
    render(
      <MprView
        overview={OVERVIEW}
        status={STATUS}
        hasImaging={true}
        onOpenLoadData={vi.fn()}
      />,
    );
    await waitFor(() => {
      expect(screen.getByTestId("mpr-plane-axial")).toBeInTheDocument();
    });
    const singleCaseSelect = screen.getByLabelText("Select imaging case");
    expect(singleCaseSelect).toHaveClass("pr-7");
    expect(singleCaseSelect).not.toHaveClass("pr-5");
    expect(singleCaseSelect.parentElement).toHaveClass("w-[9.5rem]");
  });
});
