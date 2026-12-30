import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LoadDataModal } from "@/components/LoadDataModal";
import type { InspectCsvResponse, WorkspaceStatusPayload } from "@/lib/types";

const BASE_STATUS: WorkspaceStatusPayload = {
  preset_key: "rt_demo",
  session_mode: "imaging",
  has_imaging: true,
  available_presets: [
    { key: "rt_demo", label: "RT Thoracic Phantom", description: "Synthetic CT" },
    { key: "multimodal_demo", label: "Multimodal Phantom", description: "Synthetic multimodal" },
  ],
  active_model_key: "pytorch_3d_cnn",
  active_model_compatible: true,
  available_models: [],
  can_scan_dicom: true,
  can_export_slicer: true,
  can_load_tabular: true,
  can_inspect_csv: true,
  has_torch: true,
  local_data_hints: [],
  local_tabular_hints: [],
};

const INSPECT_RESPONSE: InspectCsvResponse = {
  headers: ["patient_id", "os_months", "os_event", "site_id", "age"],
  preview_rows: [
    ["P01", "12.5", "1", "SITE_A", "64"],
    ["P02", "24.0", "0", "SITE_B", "58"],
  ],
  row_count_capped: true,
  suggested_mapping: {
    patient_col: "patient_id",
    time_col: "os_months",
    event_col: "os_event",
    label_col: null,
    score_col: null,
    subgroup_col: null,
    site_col: "site_id",
  },
};

afterEach(() => {
  vi.restoreAllMocks();
});

describe("LoadDataModal", () => {
  it("inspects CSV headers, populates dropdowns, previews rows, validates horizon, and sends null for blank fields", async () => {
    const user = userEvent.setup();
    const onUpdated = vi.fn().mockResolvedValue(undefined);
    const onClose = vi.fn();

    let capturedLoadBody: Record<string, unknown> | null = null;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/workspace/inspect-csv") {
        return new Response(JSON.stringify(INSPECT_RESPONSE), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/workspace/load-tabular") {
        capturedLoadBody = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
        return new Response(
          JSON.stringify({
            title: "CSV Cohort",
            is_synthetic_demo: false,
            n_cases: 0,
            has_tabular: true,
            n_tabular_samples: 2,
            cases: [],
            model_spec: null,
            has_cohort: false,
            has_graph: false,
            has_channels: false,
            has_comparison: false,
            has_analytics: false,
            has_interventions: false,
            has_discovery: false,
            has_nlp: false,
            n_manifests: 1,
            n_case_manifests: 0,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ error: "unexpected" }), { status: 500 });
    });

    render(
      <LoadDataModal
        open={true}
        onClose={onClose}
        status={BASE_STATUS}
        onWorkspaceUpdated={onUpdated}
        initialTab="csv"
      />,
    );

    await user.type(screen.getByLabelText(/Local CSV \/ cBioPortal JSON Path/i), "/tmp/cohort.csv");
    await user.click(screen.getByTestId("btn-inspect-csv"));

    await waitFor(() => {
      expect(screen.getByText("Preview capped (first 5 rows)")).toBeInTheDocument();
    });

    // Suggested mappings pre-selected in dropdowns
    expect(screen.getByLabelText("Patient ID")).toHaveValue("patient_id");
    expect(screen.getByLabelText("Survival Time")).toHaveValue("os_months");
    expect(screen.getByLabelText("Event Indicator")).toHaveValue("os_event");
    expect(screen.getByLabelText("Site / Institution")).toHaveValue("site_id");
    expect(screen.getByLabelText("Binary Label")).toHaveValue("");

    // Preview table rows rendered
    expect(screen.getByText("P01")).toBeInTheDocument();
    expect(screen.getByText("SITE_B")).toBeInTheDocument();

    // Invalid non-numeric survival horizon blocks submission
    await user.type(screen.getByLabelText(/Survival Horizon/i), "abc");
    await user.click(screen.getByTestId("btn-load-csv"));
    expect(screen.getByRole("alert")).toHaveTextContent(
      /Survival horizon must be a finite positive number/i,
    );
    expect(capturedLoadBody).toBeNull();

    // Negative horizon also blocked
    await user.clear(screen.getByLabelText(/Survival Horizon/i));
    await user.type(screen.getByLabelText(/Survival Horizon/i), "-5");
    await user.click(screen.getByTestId("btn-load-csv"));
    expect(screen.getByRole("alert")).toHaveTextContent(
      /Survival horizon must be a finite positive number/i,
    );
    expect(capturedLoadBody).toBeNull();

    // Clear optional horizon -> sends null, blank mapping columns send null
    await user.clear(screen.getByLabelText(/Survival Horizon/i));
    await user.click(screen.getByTestId("btn-load-csv"));

    await waitFor(() => {
      expect(onUpdated).toHaveBeenCalledTimes(1);
    });
    expect(capturedLoadBody).toMatchObject({
      path: "/tmp/cohort.csv",
      patient_col: "patient_id",
      time_col: "os_months",
      event_col: "os_event",
      label_col: null,
      score_col: null,
      subgroup_col: null,
      site_col: "site_id",
      survival_horizon: null,
    });
  });

  it("handles DICOM scan with null dimensions and saves session showing basename only", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/workspace/scan-dicom") {
        return new Response(
          JSON.stringify({
            directory: "/secret/host/path/patient_ct_dir",
            ct_series: [{ series_key: "S1", modality: "CT", num_instances: 42, rows: null, columns: null }],
            rtstruct_series: [],
            rtdose_series: [],
            seg_series: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/workspace/save-session") {
        return new Response(
          JSON.stringify({ saved_path: "/secret/host/path/saved_bundle" }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ error: "unexpected" }), { status: 500 });
    });

    render(
      <LoadDataModal
        open={true}
        onClose={() => undefined}
        status={BASE_STATUS}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
        initialTab="dicom"
      />,
    );

    await user.type(screen.getByLabelText("DICOM Folder Path"), "/secret/host/path/patient_ct_dir");
    await user.click(screen.getByRole("button", { name: "Scan" }));

    await waitFor(() => {
      expect(screen.getByText(/patient_ct_dir/)).toBeInTheDocument();
    });
    expect(screen.queryByText(/\/secret\/host\/path\//)).not.toBeInTheDocument();
    expect(screen.getByRole("option", { name: "CT · S1 · 42 instances" })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /· — ·/ })).not.toBeInTheDocument();
    expect(screen.getByTestId("dicom-scan-counts")).toHaveTextContent("1 MR/CT/PT");
    expect(screen.getByTestId("dicom-scan-counts")).toHaveTextContent("0 SEG");

    // Switch to Session tab and save
    await user.click(screen.getByRole("tab", { name: /Session Save\/Load/i }));
    await user.type(screen.getByLabelText(/Session Directory/i), "/secret/host/path/saved_bundle");
    await user.click(screen.getByRole("button", { name: /Save Session/i }));

    await waitFor(() => {
      expect(screen.getByText(/Session saved to folder "saved_bundle"\./)).toBeInTheDocument();
    });
    expect(screen.queryByText(/\/secret\/host\/path\/saved_bundle/)).not.toBeInTheDocument();
  });

  it("clears stale CSV inspection/mapping when csvPath changes and handles duplicate/blank headers", async () => {
    const user = userEvent.setup();
    const consoleErrorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined);
    let capturedLoadBody: Record<string, unknown> | null = null;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/workspace/inspect-csv") {
        return new Response(
          JSON.stringify({
            headers: ["patient_id", "dup", "dup", ""],
            preview_rows: [["P1", "1", "2", "3"]],
            row_count_capped: false,
            suggested_mapping: {
              patient_col: "patient_id",
              time_col: null,
              event_col: null,
              label_col: null,
              score_col: null,
              subgroup_col: null,
              site_col: null,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/workspace/load-tabular") {
        capturedLoadBody = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
        return new Response(
          JSON.stringify({
            title: "CSV B",
            is_synthetic_demo: false,
            n_cases: 0,
            has_tabular: true,
            n_tabular_samples: 1,
            cases: [],
            model_spec: null,
            has_cohort: false,
            has_graph: false,
            has_channels: false,
            has_comparison: false,
            has_analytics: false,
            has_interventions: false,
            has_discovery: false,
            has_nlp: false,
            n_manifests: 1,
            n_case_manifests: 0,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ error: "unexpected" }), { status: 500 });
    });

    render(
      <LoadDataModal
        open={true}
        onClose={vi.fn()}
        status={BASE_STATUS}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
        initialTab="csv"
      />,
    );

    const pathInput = screen.getByLabelText(/Local CSV \/ cBioPortal JSON Path/i);
    await user.type(pathInput, "/tmp/a.csv");
    await user.click(screen.getByTestId("btn-inspect-csv"));

    await waitFor(() => {
      expect(screen.getByLabelText("Patient ID")).toHaveValue("patient_id");
    });
    // CA-005: no duplicate React key error from duplicate/blank headers
    expect(consoleErrorSpy).not.toHaveBeenCalled();

    // CA-003: changing path clears stale preview and mapping before submitting CSV B
    await user.clear(pathInput);
    await user.type(pathInput, "/tmp/b.csv");
    expect(screen.queryByText("Column Mapping")).not.toBeInTheDocument();

    await user.click(screen.getByTestId("btn-load-csv"));
    await waitFor(() => {
      expect(capturedLoadBody).not.toBeNull();
    });
    expect(capturedLoadBody).toMatchObject({
      path: "/tmp/b.csv",
      patient_col: null,
      time_col: null,
      event_col: null,
      label_col: null,
      score_col: null,
      subgroup_col: null,
      site_col: null,
    });
  });

  it("clears stale DICOM series selections when dicomPath changes", async () => {
    const user = userEvent.setup();
    let capturedDicomBody: Record<string, unknown> | null = null;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/workspace/scan-dicom") {
        return new Response(
          JSON.stringify({
            directory: "/tmp/study_a",
            ct_series: [{ series_key: "CT_A", modality: "CT", num_instances: 10, rows: 64, columns: 64 }],
            rtstruct_series: [{ series_key: "RT_A", modality: "RTSTRUCT", num_instances: 1 }],
            rtdose_series: [],
            seg_series: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/workspace/load-dicom") {
        capturedDicomBody = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
        return new Response(
          JSON.stringify({
            title: "Study B",
            is_synthetic_demo: false,
            n_cases: 1,
            has_tabular: false,
            n_tabular_samples: 0,
            cases: [],
            model_spec: null,
            has_cohort: false,
            has_graph: false,
            has_channels: false,
            has_comparison: false,
            has_analytics: false,
            has_interventions: false,
            has_discovery: false,
            has_nlp: false,
            n_manifests: 1,
            n_case_manifests: 1,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ error: "unexpected" }), { status: 500 });
    });

    render(
      <LoadDataModal
        open={true}
        onClose={vi.fn()}
        status={{ ...BASE_STATUS, local_data_hints: ["/tmp/study_b"] }}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
        initialTab="dicom"
      />,
    );

    await user.type(screen.getByLabelText("DICOM Folder Path"), "/tmp/study_a");
    await user.click(screen.getByRole("button", { name: "Scan" }));
    await waitFor(() => {
      expect(screen.getByLabelText(/Primary Volume/i)).toHaveValue("CT_A");
    });

    // Clicking hint chip for study_b clears stale CT_A / RT_A selections
    await user.click(screen.getByRole("button", { name: "study_b" }));
    expect(screen.queryByLabelText(/Primary Volume/i)).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Load DICOM Study" }));
    await waitFor(() => {
      expect(capturedDicomBody).not.toBeNull();
    });
    expect(capturedDicomBody).toMatchObject({
      path: "/tmp/study_b",
      ct_series: null,
      rtstruct_series: null,
      rtdose_series: null,
      seg_series: null,
    });
  });

  it("disables Inspect CSV on .json paths or cbioportal format without calling inspect-csv (UI-002, UC-009)", async () => {
    const user = userEvent.setup();
    const inspectSpy = vi.fn();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/workspace/inspect-csv") {
        inspectSpy();
        return new Response(JSON.stringify({ error: "unexpected 400" }), { status: 400 });
      }
      if (url.startsWith("/api/workspace/browse")) {
        return new Response(
          JSON.stringify({
            current_path: "/data/public_validation",
            parent_path: "/data",
            bookmarks: [],
            entries: [],
            files: [{ name: "cohort.csv", path: "/data/public_validation/cohort.csv", ext: "csv" }],
            n_files_here: 1,
            has_session_json: false,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ error: "unexpected" }), { status: 500 });
    });

    render(
      <LoadDataModal
        open={true}
        onClose={() => undefined}
        status={{
          ...BASE_STATUS,
          local_tabular_hints: ["/data/hnsc_tcga_sample.json", "/data/cohort.csv"],
        }}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
        initialTab="csv"
      />,
    );

    // Hint chips show JSON/CSV type indicators
    expect(screen.getByRole("button", { name: /hnsc_tcga_sample\.json.*JSON/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /cohort\.csv.*CSV/i })).toBeInTheDocument();

    // Selecting .json hint disables Inspect CSV and shows helper text; Load Cohort stays enabled
    await user.click(screen.getByRole("button", { name: /hnsc_tcga_sample\.json/i }));
    expect(screen.getByTestId("btn-inspect-csv")).toBeDisabled();
    expect(screen.getByTestId("csv-json-hint")).toBeInTheDocument();
    expect(screen.getByTestId("btn-load-csv")).not.toBeDisabled();
    expect(inspectSpy).not.toHaveBeenCalled();

    // Switching back to CSV hint re-enables Inspect CSV
    await user.click(screen.getByRole("button", { name: /cohort\.csv/i }));
    expect(screen.getByTestId("btn-inspect-csv")).not.toBeDisabled();

    // Selecting cbioportal format disables Inspect CSV again
    await user.selectOptions(screen.getByLabelText("Format"), "cbioportal");
    expect(screen.getByTestId("btn-inspect-csv")).toBeDisabled();
    expect(inspectSpy).not.toHaveBeenCalled();

    // Browse button queries include_files=1
    await user.click(screen.getByTestId("btn-browse-csv"));
    await waitFor(() => {
      expect(screen.getAllByText("cohort.csv").length).toBeGreaterThanOrEqual(2);
    });
  });

  it("reports RTSTRUCT, RTDOSE, RTPLAN, and SEG counts in DICOM scan summary (UC-010)", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/workspace/scan-dicom") {
        return new Response(
          JSON.stringify({
            directory: "/data/tcia_vestibular_mr_rt",
            series: [
              { series_key: "mr1", modality: "MR", n_instances: 20, rows: 384, columns: 384 },
              { series_key: "rs1", modality: "RTSTRUCT", n_instances: 1, rows: null, columns: null },
              { series_key: "rd1", modality: "RTDOSE", n_instances: 1, rows: 196, columns: 152 },
              { series_key: "rp1", modality: "RTPLAN", n_instances: 1, rows: null, columns: null },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ error: "unexpected" }), { status: 500 });
    });

    render(
      <LoadDataModal
        open={true}
        onClose={() => undefined}
        status={BASE_STATUS}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
        initialTab="dicom"
      />,
    );

    await user.type(screen.getByLabelText("DICOM Folder Path"), "/data/tcia_vestibular_mr_rt");
    await user.click(screen.getByTestId("btn-scan-dicom"));

    await waitFor(() => {
      const counts = screen.getByTestId("dicom-scan-counts");
      expect(counts).toHaveTextContent("1 MR/CT/PT");
      expect(counts).toHaveTextContent("1 RTSTRUCT");
      expect(counts).toHaveTextContent("1 RTDOSE");
      expect(counts).toHaveTextContent("1 RTPLAN detected (read-only)");
      expect(counts).toHaveTextContent("0 SEG");
      expect(screen.getByRole("option", { name: "RTSTRUCT · rs1 · 1 instance" })).toBeInTheDocument();
      expect(screen.queryByRole("option", { name: /· — ·/ })).not.toBeInTheDocument();
    });
  });

  it("supports WAI-ARIA tablist keyboard navigation, tabpanel wiring, and focuses the active tab on open (UI-021)", async () => {
    const user = userEvent.setup();
    render(
      <LoadDataModal
        open={true}
        onClose={() => undefined}
        status={BASE_STATUS}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
        initialTab="presets"
      />,
    );

    const presetsTab = screen.getByRole("tab", { name: "Presets" });
    const csvTab = screen.getByRole("tab", { name: "CSV Cohort" });
    const dicomTab = screen.getByRole("tab", { name: "DICOM Scanner" });
    const sessionTab = screen.getByRole("tab", { name: "Session Save/Load" });

    // Opening modal focuses the active tab, NOT the Close button
    expect(presetsTab).toHaveFocus();
    expect(presetsTab).toHaveAttribute("tabindex", "0");
    expect(csvTab).toHaveAttribute("tabindex", "-1");
    expect(presetsTab).toHaveAttribute("id", "load-data-tab-presets");
    expect(presetsTab).toHaveAttribute("aria-controls", "load-data-panel-presets");
    expect(screen.getByRole("tabpanel")).toHaveAttribute("aria-labelledby", "load-data-tab-presets");

    // ArrowRight moves focus and selects CSV Cohort
    await user.keyboard("{ArrowRight}");
    expect(csvTab).toHaveFocus();
    expect(csvTab).toHaveAttribute("aria-selected", "true");
    expect(csvTab).toHaveAttribute("tabindex", "0");
    expect(presetsTab).toHaveAttribute("tabindex", "-1");
    expect(screen.getByRole("tabpanel")).toHaveAttribute("aria-labelledby", "load-data-tab-csv");

    // End jumps to Session Save/Load
    await user.keyboard("{End}");
    expect(sessionTab).toHaveFocus();
    expect(sessionTab).toHaveAttribute("aria-selected", "true");

    // ArrowRight wraps to Presets
    await user.keyboard("{ArrowRight}");
    expect(presetsTab).toHaveFocus();
    expect(presetsTab).toHaveAttribute("aria-selected", "true");

    // ArrowLeft wraps to Session Save/Load
    await user.keyboard("{ArrowLeft}");
    expect(sessionTab).toHaveFocus();

    // Home jumps to Presets
    await user.keyboard("{Home}");
    expect(presetsTab).toHaveFocus();

    // ArrowLeft from Session -> DICOM after End
    await user.keyboard("{End}");
    await user.keyboard("{ArrowLeft}");
    expect(dicomTab).toHaveFocus();
    expect(dicomTab).toHaveAttribute("aria-selected", "true");
  });

  it("resets focus to initialTab when closed from a non-default tab and reopened (UI-021)", async () => {
    const user = userEvent.setup();
    const { rerender } = render(
      <LoadDataModal
        open={true}
        onClose={() => undefined}
        status={BASE_STATUS}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
        initialTab="presets"
      />,
    );

    await user.click(screen.getByRole("tab", { name: "DICOM Scanner" }));
    expect(screen.getByRole("tab", { name: "DICOM Scanner" })).toHaveAttribute(
      "aria-selected",
      "true",
    );

    rerender(
      <LoadDataModal
        open={false}
        onClose={() => undefined}
        status={BASE_STATUS}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
        initialTab="presets"
      />,
    );
    rerender(
      <LoadDataModal
        open={true}
        onClose={() => undefined}
        status={BASE_STATUS}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
        initialTab="presets"
      />,
    );

    const presetsTab = screen.getByRole("tab", { name: "Presets" });
    expect(presetsTab).toHaveAttribute("aria-selected", "true");
    expect(presetsTab).toHaveFocus();
  });

  it("shows replace-mode warning hint when dicomAppend is false and hides it when checked (UC-018)", async () => {
    const user = userEvent.setup();
    render(
      <LoadDataModal
        open={true}
        onClose={() => undefined}
        status={BASE_STATUS}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
        initialTab="dicom"
      />,
    );

    const hint = screen.getByTestId("dicom-replace-hint");
    expect(hint).toHaveTextContent(/Replace mode is active/i);
    expect(hint).toHaveTextContent("DICOM_CASE_01");

    await user.click(screen.getByLabelText("Append to active cohort"));
    expect(screen.queryByTestId("dicom-replace-hint")).not.toBeInTheDocument();
  });
});
