import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "@/App";
import type { OverviewPayload, TabularPayload, WorkspaceStatusPayload } from "@/lib/types";

function mockFetchMap(routes: Record<string, unknown>) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    if (url in routes) {
      return new Response(JSON.stringify(routes[url]), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    return new Response(JSON.stringify({ error: `Not found: ${url}` }), {
      status: 404,
      headers: { "Content-Type": "application/json" },
    });
  });
}

const IMAGING_OVERVIEW: OverviewPayload = {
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
      subgroup: "Group A",
      shape: [20, 64, 64],
      spacing_mm: [3.0, 1.0, 1.0],
      modalities_present: { ct: true, rtstruct: true, rtdose: true },
    },
  ],
  model_spec: { name: "studio_3d_segnet", framework: "pytorch" },
  has_cohort: true,
  has_graph: true,
  has_channels: true,
  has_comparison: false,
  has_analytics: true,
  has_interventions: false,
  has_discovery: false,
  has_nlp: false,
  n_manifests: 2,
  n_case_manifests: 1,
};

const IMAGING_STATUS: WorkspaceStatusPayload = {
  preset_key: "rt_demo",
  session_mode: "imaging",
  has_imaging: true,
  available_presets: [
    { key: "rt_demo", label: "RT Thoracic Phantom", description: "Synthetic CT phantom" },
  ],
  active_model_key: "pytorch_3d_cnn",
  active_model_compatible: true,
  available_models: [],
  can_scan_dicom: true,
  can_export_slicer: true,
  can_load_tabular: true,
  has_torch: true,
  local_data_hints: [],
  local_tabular_hints: [],
};

const TABULAR_OVERVIEW: OverviewPayload = {
  title: "HNSC Tabular Cohort",
  is_synthetic_demo: false,
  session_mode: "tabular",
  has_imaging: false,
  n_cases: 0,
  has_tabular: true,
  n_tabular_samples: 120,
  cases: [],
  model_spec: null,
  has_cohort: false,
  has_graph: false,
  has_channels: false,
  has_comparison: false,
  has_analytics: true,
  has_interventions: false,
  has_discovery: false,
  has_nlp: false,
  n_manifests: 1,
  n_case_manifests: 0,
};

const TABULAR_STATUS: WorkspaceStatusPayload = {
  preset_key: "tabular_cohort",
  session_mode: "tabular",
  has_imaging: false,
  available_presets: [
    { key: "rt_demo", label: "RT Thoracic Phantom", description: "Synthetic CT phantom" },
  ],
  active_model_key: null,
  active_model_compatible: false,
  available_models: [],
  can_scan_dicom: true,
  can_export_slicer: false,
  can_load_tabular: true,
  has_torch: true,
  local_data_hints: [],
  local_tabular_hints: [],
};

const TABULAR_DATA: TabularPayload = {
  format: "csv",
  cohort_name: "hnsc_demo",
  n_samples: 120,
  n_patients: 118,
  n_features_total: 12,
  time_unit: "months",
  modalities: [{ name: "clinical", n_features: 12, n_samples: 120, missing_fraction: 0.05 }],
  findings: [{ code: "missing_values", severity: "warning", message: "5% missing values detected." }],
};

afterEach(() => {
  vi.restoreAllMocks();
  try {
    window.localStorage?.clear();
  } catch {
    // Node 26 experimental localStorage may be absent in jsdom
  }
  document.documentElement.classList.remove("dark", "light");
  document.documentElement.removeAttribute("data-theme");
});

describe("App shell and navigation", () => {
  it("renders all 7 sidebar sections, active model in imaging mode, and toggles theme", async () => {
    const user = userEvent.setup();
    mockFetchMap({
      "/api/overview": IMAGING_OVERVIEW,
      "/api/workspace/status": IMAGING_STATUS,
      "/api/tabular": null,
      "/api/cohort": null,
      "/api/analytics": {},
      "/api/manifests": [],
      "/api/discovery": { failure_discovery: null, representation_points: [], modality_columns: [] },
      "/api/nlp": null,
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "RT Thoracic Phantom (Synthetic)" })).toBeInTheDocument();
    });

    for (const label of [
      "Overview",
      "3-View MPR",
      "Neural Explorer",
      "Cohort & Integrity",
      "Survival & Analytics",
      "Discovery & NLP",
      "Models & Provenance",
    ]) {
      expect(screen.getByRole("button", { name: new RegExp(label) })).toBeInTheDocument();
    }
    expect(screen.getByRole("button", { name: /Discovery & NLP/i })).toHaveAttribute(
      "data-availability-badge",
      "No discovery",
    );

    expect(screen.getByTestId("header-active-model")).toHaveTextContent("pytorch_3d_cnn");
    expect(screen.getByTestId("btn-open-load-data")).toHaveClass("text-[var(--accent-fg)]");
    expect(screen.getByTestId("btn-open-load-data")).not.toHaveClass("text-white");
    expect(screen.getByText("Research Use Only")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Export JSON/i })).toHaveAttribute(
      "href",
      "/api/export/session.json",
    );

    // Toggle theme
    expect(document.documentElement).toHaveAttribute("data-theme", "dark");
    await user.click(screen.getByRole("button", { name: /Switch to light theme/i }));
    expect(document.documentElement).toHaveAttribute("data-theme", "light");
    expect(document.documentElement.classList.contains("light")).toBe(true);

    // Collapse sidebar
    await user.click(screen.getByRole("button", { name: /Collapse sidebar/i }));
    expect(screen.getByRole("button", { name: /Expand sidebar/i })).toBeInTheDocument();

    // Cohort and Analytics now render dedicated M2 views instead of SectionFallbackView
    await user.click(screen.getByRole("button", { name: "Cohort & Integrity" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Cohort & Integrity" })).toBeInTheDocument();
      expect(screen.queryByText("Milestone 2 Preview")).not.toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: "Survival & Analytics" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Survival & Analytics" })).toBeInTheDocument();
      expect(screen.getByRole("tablist", { name: "Analytics sections" })).toBeInTheDocument();
      expect(screen.queryByText("Milestone 2 Preview")).not.toBeInTheDocument();
    });

    // Milestone 3 Discovery & NLP now renders dedicated interactive view (no fallback preview)
    await user.click(screen.getByRole("button", { name: "Discovery & NLP" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Discovery & NLP" })).toBeInTheDocument();
      expect(screen.queryByText("Milestone 3 Preview")).not.toBeInTheDocument();
    });

    // Models & Provenance renders dedicated interactive view with proper pluralization
    await user.click(screen.getByRole("button", { name: "Models & Provenance" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Models & Provenance" })).toBeInTheDocument();
      expect(screen.queryByText("Milestone 3 Preview")).not.toBeInTheDocument();
      expect(screen.getByText(/Run manifests: 0 items/i)).toBeInTheDocument();
    });
  });

  it("renders Retry button on initial workspace error and recovers cleanly (UI-010)", async () => {
    const user = userEvent.setup();
    let shouldFail = true;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (shouldFail) {
        return new Response(JSON.stringify({ error: "Backend unreachable" }), { status: 500 });
      }
      const map: Record<string, unknown> = {
        "/api/overview": IMAGING_OVERVIEW,
        "/api/workspace/status": IMAGING_STATUS,
        "/api/tabular": null,
        "/api/cohort": null,
        "/api/analytics": {},
        "/api/manifests": [],
      };
      return new Response(JSON.stringify(map[url] ?? null), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("Backend unreachable");
    });

    shouldFail = false;
    await user.click(screen.getByTestId("btn-retry-workspace"));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "RT Thoracic Phantom (Synthetic)" })).toBeInTheDocument();
    });
  });

  it("dims imaging sections and hides incompatible imaging model in tabular-only mode", async () => {
    const user = userEvent.setup();
    mockFetchMap({
      "/api/overview": TABULAR_OVERVIEW,
      "/api/workspace/status": {
        ...TABULAR_STATUS,
        // Even if backend mistakenly sent a stale key, UI must never display it in tabular mode
        active_model_key: "pytorch_3d_cnn",
        active_model_compatible: false,
      },
      "/api/tabular": TABULAR_DATA,
      "/api/cohort": null,
      "/api/analytics": {},
      "/api/manifests": [],
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "HNSC Tabular Cohort" })).toBeInTheDocument();
    });

    expect(screen.queryByTestId("header-active-model")).not.toBeInTheDocument();
    expect(screen.getByTestId("header-session-badge")).toHaveTextContent("Tabular mode");
    expect(screen.queryByText("pytorch_3d_cnn")).not.toBeInTheDocument();

    const mprBtn = screen.getByRole("button", { name: /3-View MPR/i });
    const neuralBtn = screen.getByRole("button", { name: /Neural Explorer/i });
    expect(mprBtn).toHaveAttribute("data-unavailable", "true");
    expect(neuralBtn).toHaveAttribute("data-unavailable", "true");
    // UI-003: no opacity-60 dimming or sub-10px badge text
    expect(mprBtn).not.toHaveClass("opacity-60");
    expect(mprBtn.innerHTML).not.toContain("text-[9px]");

    await user.click(mprBtn);
    await waitFor(() => {
      expect(screen.getByText("No spatial imaging volumes in active session")).toBeInTheDocument();
    });
  });
});
