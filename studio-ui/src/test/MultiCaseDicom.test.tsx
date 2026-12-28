import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "@/App";
import { LoadDataModal } from "@/components/LoadDataModal";
import type {
  CohortAuditPayload,
  DicomCaseGroup,
  OverviewPayload,
  WorkspaceStatusPayload,
} from "@/lib/types";
import { CohortView } from "@/views/CohortView";
import { MprView } from "@/views/MprView";
import { NeuralExplorerView } from "@/views/NeuralExplorerView";

const STATUS_MULTI: WorkspaceStatusPayload = {
  preset_key: "dicom_study",
  session_mode: "imaging",
  has_imaging: true,
  available_presets: [],
  active_model_key: "hu_threshold_blackbox",
  active_model_compatible: true,
  available_models: [
    {
      key: "hu_threshold_blackbox",
      name: "hu_threshold_blackbox",
      framework: "callable",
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
  can_export_slicer: false,
  can_load_tabular: true,
  can_inspect_csv: true,
  has_torch: false,
  max_batch_cases: 20,
  memory_note: "Batch cap: 20 cases in memory.",
  local_data_hints: [],
  local_tabular_hints: [],
};

const SCANNED_CASES: DicomCaseGroup[] = [
  {
    case_id: "CASE_001",
    patient_id: "PAT_001",
    modalities: ["CT", "RTSTRUCT"],
    modality_counts: { CT: 1, RTSTRUCT: 1 },
    primary_series_count: 1,
    total_instances: 25,
    primary_slices: 24,
    recommended_series: {
      ct_series: "ct1111111111",
      rtstruct_series: "rt1111111111",
      rtdose_series: null,
      seg_series: null,
    },
    pairing_hints: ["CT + RTSTRUCT (FoR matched)"],
    loadable: true,
    unloaded_reason: null,
    series: [
      { series_key: "ct1111111111", modality: "CT", n_instances: 24, rows: 64, columns: 64 },
      { series_key: "rt1111111111", modality: "RTSTRUCT", n_instances: 1, rows: null, columns: null },
    ],
  },
  {
    case_id: "CASE_002",
    patient_id: "PAT_002",
    modalities: ["MR"],
    modality_counts: { MR: 1 },
    primary_series_count: 1,
    total_instances: 18,
    primary_slices: 18,
    recommended_series: {
      ct_series: "mr2222222222",
      rtstruct_series: null,
      rtdose_series: null,
      seg_series: null,
    },
    pairing_hints: ["MR only (no RTSTRUCT/RTDOSE/SEG)"],
    loadable: true,
    unloaded_reason: null,
    series: [
      { series_key: "mr2222222222", modality: "MR", n_instances: 18, rows: 128, columns: 128 },
    ],
  },
  {
    case_id: "CASE_003",
    patient_id: "PAT_003",
    modalities: ["RTSTRUCT"],
    modality_counts: { RTSTRUCT: 1 },
    primary_series_count: 0,
    total_instances: 1,
    primary_slices: null,
    recommended_series: {
      ct_series: null,
      rtstruct_series: "rt3333333333",
      rtdose_series: null,
      seg_series: null,
    },
    pairing_hints: ["No CT/MR/PT primary volume in study (found: RTSTRUCT)."],
    loadable: false,
    unloaded_reason: "No CT/MR/PT primary volume in study (found: RTSTRUCT).",
    series: [
      { series_key: "rt3333333333", modality: "RTSTRUCT", n_instances: 1, rows: null, columns: null },
    ],
  },
];

const MULTI_CASE_OVERVIEW: OverviewPayload = {
  title: "PyNumbra Studio — DICOM Cohort (2 cases)",
  is_synthetic_demo: false,
  session_mode: "imaging",
  has_imaging: true,
  n_cases: 2,
  has_tabular: false,
  n_tabular_samples: 0,
  cases: [
    {
      case_id: "CASE_001",
      subgroup: "dicom_import",
      shape: [24, 64, 64],
      spacing_mm: [2.5, 1.0, 1.0],
      coordinate_system: "LPS",
      intensity_unit: "HU",
      modalities_present: { ct: true, rtstruct: true },
      available_overlays: {},
      available_reference_masks: ["PTV"],
      default_reference_mask_key: "PTV",
      has_reference_mask: true,
      has_prediction_mask: false,
      has_error_map: false,
      initial_crosshair: { s: 12, r: 32, c: 32 },
    },
    {
      case_id: "CASE_002",
      subgroup: "dicom_import",
      shape: [18, 128, 128],
      spacing_mm: [1.5, 0.8, 0.8],
      coordinate_system: "LPS",
      intensity_unit: "signal",
      modalities_present: { mr: true },
      available_overlays: {},
      available_reference_masks: [],
      default_reference_mask_key: null,
      has_reference_mask: false,
      has_prediction_mask: false,
      has_error_map: false,
      initial_crosshair: { s: 9, r: 64, c: 64 },
    },
  ],
  model_spec: null,
  has_cohort: false,
  has_graph: false,
  has_channels: false,
  has_comparison: false,
  has_analytics: false,
  has_interventions: false,
  has_discovery: true,
  has_nlp: false,
  n_manifests: 2,
  n_case_manifests: 2,
};

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Multi-case DICOM discovery, picker, and batch loading", () => {
  it("groups cases, selects CASE_002 with custom label, and toggles Replace vs Append", async () => {
    const user = userEvent.setup();
    let capturedLoadBody: Record<string, unknown> | null = null;
    const onUpdated = vi.fn().mockResolvedValue(undefined);
    const onClose = vi.fn();

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/workspace/scan-dicom") {
        return new Response(
          JSON.stringify({
            directory_name: "multi_patient_study",
            series: SCANNED_CASES.flatMap((c) => c.series),
            cases: SCANNED_CASES,
            n_cases: 3,
            n_loadable_cases: 2,
            max_batch_cases: 20,
            memory_note: "Batch cap: 20 cases in memory.",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/workspace/load-dicom") {
        capturedLoadBody = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
        return new Response(JSON.stringify(MULTI_CASE_OVERVIEW), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ error: "unexpected" }), { status: 500 });
    });

    render(
      <LoadDataModal
        open={true}
        onClose={onClose}
        status={STATUS_MULTI}
        onWorkspaceUpdated={onUpdated}
        initialTab="dicom"
      />,
    );

    await user.type(screen.getByLabelText("DICOM Folder Path"), "/data/multi_patient_study");
    await user.click(screen.getByTestId("btn-scan-dicom"));

    await waitFor(() => {
      expect(screen.getByTestId("dicom-case-list")).toBeInTheDocument();
    });
    expect(screen.getByTestId("dicom-case-row-CASE_001")).toHaveTextContent("PAT_001");
    expect(screen.getByTestId("dicom-case-row-CASE_002")).toHaveTextContent("MR only");
    expect(screen.getByTestId("dicom-case-row-CASE_003")).toHaveTextContent("Not loadable");
    expect(screen.getByLabelText("Select case CASE_003")).toBeDisabled();
    expect(screen.getByTestId("dicom-memory-note")).toHaveTextContent("20 cases");

    // Pick CASE_002 (single case) -> updates Case ID, Patient ID, and series dropdowns
    await user.click(within(screen.getByTestId("dicom-case-row-CASE_002")).getByRole("button"));
    expect(screen.getByLabelText(/Case ID/i)).toHaveValue("CASE_002");
    expect(screen.getByLabelText(/Patient ID/i)).toHaveValue("PAT_002");
    expect(screen.getByLabelText(/Primary Volume/i)).toHaveValue("mr2222222222");

    // Reject invalid non-PHI case label client-side
    const caseIdInput = screen.getByLabelText(/Case ID/i);
    await user.clear(caseIdInput);
    await user.type(caseIdInput, "bad id!");
    await user.click(screen.getByTestId("btn-load-dicom"));
    expect(screen.getByRole("alert")).toHaveTextContent(/pseudonymous/i);
    expect(capturedLoadBody).toBeNull();

    // Valid custom non-PHI label + Append mode
    await user.clear(caseIdInput);
    await user.type(caseIdInput, "COHORT_MR_02");
    await user.click(screen.getByLabelText("Append to active cohort"));
    expect(screen.queryByTestId("dicom-replace-hint")).not.toBeInTheDocument();

    await user.click(screen.getByTestId("btn-load-dicom"));
    await waitFor(() => {
      expect(onUpdated).toHaveBeenCalledTimes(1);
      expect(onClose).toHaveBeenCalledTimes(1);
    });
    expect(capturedLoadBody).toMatchObject({
      path: "/data/multi_patient_study",
      ct_series: "mr2222222222",
      rtstruct_series: "none",
      rtdose_series: "none",
      seg_series: "none",
      case_id: "COHORT_MR_02",
      patient_id: "PAT_002",
      append: true,
    });
  });

  it("loads all cases in batch mode and keeps modal open with skipped reasons on partial failure", async () => {
    const user = userEvent.setup();
    const onUpdated = vi.fn().mockResolvedValue(undefined);
    const onClose = vi.fn();
    let capturedBatchBody: Record<string, unknown> | null = null;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/workspace/scan-dicom") {
        return new Response(
          JSON.stringify({
            directory_name: "batch_dir",
            series: SCANNED_CASES.flatMap((c) => c.series),
            cases: SCANNED_CASES,
            n_cases: 3,
            n_loadable_cases: 2,
            max_batch_cases: 20,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/workspace/load-dicom-batch") {
        capturedBatchBody = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
        return new Response(
          JSON.stringify({
            n_requested: 2,
            n_loaded: 1,
            n_skipped: 1,
            loaded_case_ids: ["CASE_001"],
            skipped: [
              {
                case_id: "CASE_002",
                error_code: "GeometryError",
                reason: "Inconsistent slice spacing.",
              },
            ],
            append: false,
            max_batch_cases: 20,
            batch_cap_applied: false,
            memory_note: "Batch cap: 20 cases in memory.",
            overview: MULTI_CASE_OVERVIEW,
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
        status={STATUS_MULTI}
        onWorkspaceUpdated={onUpdated}
        initialTab="dicom"
      />,
    );

    await user.type(screen.getByLabelText("DICOM Folder Path"), "/data/batch_dir");
    await user.click(screen.getByTestId("btn-scan-dicom"));
    await waitFor(() => {
      expect(screen.getByTestId("btn-load-all-dicom")).toBeInTheDocument();
    });

    await user.click(screen.getByTestId("btn-load-all-dicom"));
    await waitFor(() => {
      expect(screen.getByTestId("dicom-batch-summary")).toBeInTheDocument();
    });
    expect(capturedBatchBody).toMatchObject({
      path: "/data/batch_dir",
      append: false,
      recursive: true,
    });
    expect(capturedBatchBody).not.toBeNull();
    expect((capturedBatchBody as unknown as { cases: unknown[] }).cases).toHaveLength(2);
    expect(screen.getByTestId("dicom-batch-summary")).toHaveTextContent("Loaded 1 / 2 cases");
    expect(screen.getByTestId("dicom-batch-summary")).toHaveTextContent("Skipped: 1");
    expect(screen.getByTestId("dicom-batch-summary")).toHaveTextContent("CASE_002");
    expect(screen.getByTestId("dicom-batch-summary")).toHaveTextContent("Inconsistent slice spacing.");
    expect(onUpdated).toHaveBeenCalledTimes(1);
    expect(onClose).not.toHaveBeenCalled();
  });
});

describe("Per-case active switcher vs full-cohort Studio views", () => {
  it("renders prominent active-case switchers in MprView and NeuralExplorerView when >= 2 cases", async () => {
    const user = userEvent.setup();
    const fetchedSliceCases: string[] = [];
    const fetchedExplorerCases: string[] = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/slice?")) {
        const match = url.match(/\/api\/cases\/([^/]+)\/slice/);
        if (match?.[1]) fetchedSliceCases.push(match[1]);
        const cid = match?.[1] ?? "CASE_001";
        return new Response(
          JSON.stringify({
            case_id: cid,
            plane: "axial",
            index: 2,
            max_index: 5,
            stride: 1,
            stride_r: 1,
            stride_c: 1,
            shape_3d: cid === "CASE_001" ? [24, 64, 64] : [18, 128, 128],
            spacing_mm: [2.0, 1.0, 1.0],
            height: 2,
            width: 2,
            pixel_aspect: 1.0,
            physical_height_mm: 2.0,
            physical_width_mm: 2.0,
            flip_vertical: false,
            intensity_unit: cid === "CASE_001" ? "HU" : "signal",
            volume_min: cid === "CASE_001" ? -1000 : 0,
            volume_max: cid === "CASE_001" ? 1000 : 250,
            image: [
              [0, 10],
              [20, 30],
            ],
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
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/voxel?")) {
        return new Response(
          JSON.stringify({
            case_id: "CASE_001",
            voxel_index: [12, 32, 32],
            lps_mm: [0, 0, 0],
            coordinate_system: "LPS",
            intensity: 40,
            intensity_unit: "HU",
            overlays: {},
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.startsWith("/api/explorer/overview")) {
        const params = new URL(url, "http://localhost").searchParams;
        const cid = params.get("case_id") ?? "CASE_001";
        fetchedExplorerCases.push(cid);
        return new Response(
          JSON.stringify({
            case_id: cid,
            model_key: "hu_threshold_blackbox",
            model_spec: { name: "hu_threshold_blackbox", framework: "callable" },
            is_multimodal: false,
            modalities_present: {},
            compatible_with_case: true,
            crop_shape: [16, 32, 32],
            was_cropped: false,
            slice_index: 8,
            max_slice_index: 15,
            input_slice: [[0]],
            baseline_prob_slice: [[0]],
            baseline_mean_prob: 0.1,
            executed_graph: null,
            layers: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify(null), { status: 200 });
    });

    const { unmount } = render(
      <MprView
        overview={MULTI_CASE_OVERVIEW}
        status={STATUS_MULTI}
        hasImaging={true}
        refreshToken={1}
        onOpenLoadData={vi.fn()}
      />,
    );

    const mprSwitcher = screen.getByTestId("mpr-active-case-switcher");
    expect(mprSwitcher).toHaveTextContent("1 / 2");
    await user.click(within(mprSwitcher).getByRole("button", { name: "Next imaging case" }));
    await waitFor(() => {
      expect(screen.getByTestId("mpr-active-case-switcher")).toHaveTextContent("2 / 2");
      expect(fetchedSliceCases).toContain("CASE_002");
    });
    unmount();

    render(
      <NeuralExplorerView
        overview={MULTI_CASE_OVERVIEW}
        status={STATUS_MULTI}
        hasImaging={true}
        datasetReloadToken={0}
        onOpenLoadData={vi.fn()}
      />,
    );

    const neuralSwitcher = screen.getByTestId("neural-active-case-switcher");
    expect(neuralSwitcher).toHaveTextContent("1 / 2");
    await user.click(within(neuralSwitcher).getByRole("button", { name: "Next imaging case" }));
    await waitFor(() => {
      expect(screen.getByTestId("neural-active-case-switcher")).toHaveTextContent("2 / 2");
      expect(fetchedExplorerCases).toContain("CASE_002");
    });
  });

  it("aligns Overview Discovery pill (CA-004) with sidebar availability and displays imaging cohort audit", async () => {
    const imagingAudit: CohortAuditPayload = {
      n_rows: 2,
      n_unique_cases: 2,
      n_unique_patients: 2,
      sites: ["dicom_import"],
      duplicate_case_ids: [],
      duplicate_case_counts: {},
      repeat_patient_clusters: [],
      cross_site_patient_ids: [],
      placeholder_patient_id_counts: {},
      placeholder_row_count: 0,
      patient_id_collapse_flagged: false,
      max_cases_per_patient: 1,
      max_patient_case_share: 0.5,
      metadata_columns: ["has_rtstruct", "n_slices"],
      overall_missingness: { has_rtstruct: 0.5, n_slices: 0.0 },
      site_missingness: {},
      missingness_gap_by_field: {},
      max_missingness_gap: 0,
      label_discordance: {},
      site_class_counts: {},
      site_label_prevalence: {},
      max_prevalence_spread: 0,
      prevalence_shift_flagged: false,
      numeric_covariate_shift: {},
      findings: [],
    };

    const routes: Record<string, unknown> = {
      "/api/overview": MULTI_CASE_OVERVIEW,
      "/api/workspace/status": STATUS_MULTI,
      "/api/tabular": null,
      "/api/cohort": null,
      "/api/imaging-audit": imagingAudit,
      "/api/analytics": { dvh_curves: {}, kaplan_meier: null },
      "/api/manifests": [],
      "/api/discovery": {
        failure_discovery: null,
        representation_points: [],
        modality_columns: ["ct", "mr", "rtstruct"],
        modality_matrix: [],
      },
      "/api/interventions": { occlusion: null, attribution: null, modality_ablation: null },
      "/api/nlp": null,
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      return new Response(JSON.stringify(routes[url] ?? null), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const { unmount } = render(<App />);
    await waitFor(() => {
      expect(
        screen.getByRole("heading", { name: "PyNumbra Studio — DICOM Cohort (2 cases)" }),
      ).toBeInTheDocument();
    });

    // CA-004: sidebar Discovery & NLP is dimmed AND Overview's Available Sections omits "Discovery" pill
    expect(screen.getByRole("button", { name: /Discovery & NLP/i })).toHaveAttribute(
      "data-unavailable",
      "true",
    );
    const availableLabel = screen.getByText("Available Sections");
    const availableDd = availableLabel.parentElement?.querySelector("dd");
    expect(availableDd).not.toBeNull();
    expect(within(availableDd as HTMLElement).queryByText("Discovery")).not.toBeInTheDocument();
    expect(screen.getByTestId("overview-imaging-scope-note")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Cohort & Integrity/i })).toHaveAttribute(
      "data-unavailable",
      "false",
    );
    unmount();

    render(
      <CohortView
        overview={MULTI_CASE_OVERVIEW}
        cohort={null}
        tabular={null}
        imagingAudit={imagingAudit}
      />,
    );
    expect(screen.getByTestId("imaging-cohort-audit-card")).toHaveTextContent("2 cases · 2 patients");
    expect(screen.getByTestId("cohort-imaging-scope-note")).toBeInTheDocument();
    expect(screen.getByText("has_rtstruct")).toBeInTheDocument();
    expect(screen.getByText("50.0%")).toBeInTheDocument();
  });

  it("synchronizes LoadDataModal checkbox switching, Clear, and non-loadable row clicks (CA-001)", async () => {
    const user = userEvent.setup();
    let capturedLoadBody: Record<string, unknown> | null = null;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "/api/workspace/scan-dicom") {
        return new Response(
          JSON.stringify({
            directory_name: "sync_dir",
            series: SCANNED_CASES.flatMap((c) => c.series),
            cases: SCANNED_CASES,
            n_cases: 3,
            n_loadable_cases: 2,
            max_batch_cases: 20,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/workspace/load-dicom") {
        capturedLoadBody = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
        return new Response(JSON.stringify(MULTI_CASE_OVERVIEW), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ error: "unexpected" }), { status: 500 });
    });

    render(
      <LoadDataModal
        open={true}
        onClose={vi.fn()}
        status={STATUS_MULTI}
        onWorkspaceUpdated={vi.fn().mockResolvedValue(undefined)}
        initialTab="dicom"
      />,
    );

    await user.type(screen.getByLabelText("DICOM Folder Path"), "/data/sync_dir");
    await user.click(screen.getByTestId("btn-scan-dicom"));
    await waitFor(() => {
      expect(screen.getByTestId("dicom-case-list")).toBeInTheDocument();
    });

    // (a) With CASE_001 initially checked, click non-loadable CASE_003 row -> MUST NOT mutate CASE_001 inputs
    await user.click(within(screen.getByTestId("dicom-case-row-CASE_003")).getByRole("button"));
    expect(screen.getByLabelText(/Case ID/i)).toHaveValue("CASE_001");
    expect(screen.getByLabelText(/Patient ID/i)).toHaveValue("PAT_001");
    expect(screen.getByLabelText(/Primary Volume/i)).toHaveValue("ct1111111111");
    expect(screen.getByLabelText(/RTSTRUCT/i)).toHaveValue("rt1111111111");

    // (b) Checkbox-only switching: check CASE_002, then uncheck CASE_001 -> syncs inputs strictly to CASE_002
    await user.click(screen.getByLabelText("Select case CASE_002"));
    await user.click(screen.getByLabelText("Select case CASE_001"));
    expect(screen.getByLabelText(/Case ID/i)).toHaveValue("CASE_002");
    expect(screen.getByLabelText(/Patient ID/i)).toHaveValue("PAT_002");
    expect(screen.getByLabelText(/Primary Volume/i)).toHaveValue("mr2222222222");

    // (c) Clear disables Load DICOM Study unambiguously
    await user.click(screen.getByTestId("btn-clear-selected-cases"));
    expect(screen.getByTestId("btn-load-dicom")).toBeDisabled();

    // (d) Checking CASE_002 from 0 focuses it and loads CASE_002 cleanly
    await user.click(screen.getByLabelText("Select case CASE_002"));
    expect(screen.getByTestId("btn-load-dicom")).not.toBeDisabled();
    await user.click(screen.getByTestId("btn-load-dicom"));
    await waitFor(() => {
      expect(capturedLoadBody).not.toBeNull();
    });
    expect(capturedLoadBody).toMatchObject({
      ct_series: "mr2222222222",
      rtstruct_series: "none",
      rtdose_series: "none",
      seg_series: "none",
      case_id: "CASE_002",
      patient_id: "PAT_002",
    });
  });

  it("surfaces imagingAudit.findings in CohortView and FindingsDrawer (CA-002) and aligns Cohort pill (CA-008)", async () => {
    const user = userEvent.setup();
    const collapseMsg =
      "One patient_id accounts for 2 case(s) (share 1.000), exceeding configured collapse thresholds.";
    const imagingAuditWithFinding: CohortAuditPayload = {
      n_rows: 2,
      n_unique_cases: 2,
      n_unique_patients: 1,
      sites: ["dicom_import"],
      duplicate_case_ids: [],
      duplicate_case_counts: {},
      repeat_patient_clusters: [
        {
          patient_id: "PAT_001",
          case_ids: ["CASE_001", "CASE_002"],
          site_ids: ["dicom_import"],
          case_count: 2,
          timepoint_counts: { tp0: 2 },
          distinct_timepoint_count: 1,
          missing_timepoint_count: 0,
          cross_site: false,
        },
      ],
      cross_site_patient_ids: [],
      placeholder_patient_id_counts: {},
      placeholder_row_count: 0,
      patient_id_collapse_flagged: true,
      max_cases_per_patient: 2,
      max_patient_case_share: 1.0,
      metadata_columns: ["has_rtstruct"],
      overall_missingness: { has_rtstruct: 0.5 },
      site_missingness: {},
      missingness_gap_by_field: {},
      max_missingness_gap: 0,
      label_discordance: {},
      site_class_counts: {},
      site_label_prevalence: {},
      max_prevalence_spread: 0,
      prevalence_shift_flagged: false,
      numeric_covariate_shift: {},
      findings: [
        {
          code: "patient_id_collapse",
          severity: "warning",
          message: collapseMsg,
        },
      ],
    };

    const routes: Record<string, unknown> = {
      "/api/overview": MULTI_CASE_OVERVIEW,
      "/api/workspace/status": STATUS_MULTI,
      "/api/tabular": null,
      "/api/cohort": null,
      "/api/imaging-audit": imagingAuditWithFinding,
      "/api/analytics": { dvh_curves: {}, kaplan_meier: null },
      "/api/manifests": [],
      "/api/discovery": {
        failure_discovery: null,
        representation_points: [],
        modality_columns: ["ct", "mr"],
        modality_matrix: [],
      },
      "/api/interventions": { occlusion: null, attribution: null, modality_ablation: null },
      "/api/nlp": null,
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      return new Response(JSON.stringify(routes[url] ?? null), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    render(<App />);
    await waitFor(() => {
      expect(
        screen.getByRole("heading", { name: "PyNumbra Studio — DICOM Cohort (2 cases)" }),
      ).toBeInTheDocument();
    });

    // CA-008: Overview's Available Sections includes Cohort pill matching sidebar availability
    const availableLabel = screen.getByText("Available Sections");
    const availableDd = availableLabel.parentElement?.querySelector("dd");
    expect(availableDd).not.toBeNull();
    expect(within(availableDd as HTMLElement).getByText("Cohort")).toBeInTheDocument();

    // CA-002: FindingsDrawer surfaces patient_id_collapse warning from imagingAudit
    await user.click(screen.getByRole("button", { name: /Findings/i }));
    await waitFor(() => {
      expect(screen.getByRole("dialog")).toHaveTextContent(collapseMsg);
    });
    await user.click(screen.getByRole("button", { name: /Close/i }));

    // CA-002: CohortView Integrity & Cohort Findings card surfaces the same warning
    await user.click(screen.getByRole("button", { name: /Cohort & Integrity/i }));
    await waitFor(() => {
      expect(screen.getByText("Integrity & Cohort Findings")).toBeInTheDocument();
      expect(screen.getByText(collapseMsg)).toBeInTheDocument();
    });
  });
});
