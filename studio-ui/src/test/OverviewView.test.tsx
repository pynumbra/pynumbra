import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { OverviewView } from "@/views/OverviewView";
import type { OverviewPayload, TabularPayload } from "@/lib/types";

describe("OverviewView (UI-M1-01 & UI-M1-02)", () => {
  it("renders overall_missing_fraction and per-feature descriptive stats with honest null handling", () => {
    const overview: OverviewPayload = {
      title: "TCGA HNSC Long Study Title Without Awkward Clipping",
      is_synthetic_demo: false,
      session_mode: "tabular",
      has_imaging: false,
      n_cases: 0,
      has_tabular: true,
      n_tabular_samples: 250,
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
    const tabular: TabularPayload = {
      format: "cbioportal",
      cohort_name: "hnsc_tcga",
      n_samples: 250,
      n_patients: 245,
      n_features_total: 40,
      time_unit: "months",
      modalities: [
        {
          modality: "clinical",
          n_features: 2,
          n_samples: 250,
          overall_missing_fraction: 0.125,
          features: [
            {
              name: "AGE",
              n_observed: 240,
              n_missing: 10,
              missing_fraction: 0.04,
              min: 22.0,
              median: 61.5,
              mean: 60.25,
              std: 10.5,
              unit: "years",
            },
            {
              name: "ALL_MISSING",
              n_observed: 0,
              n_missing: 250,
              missing_fraction: 1.0,
              min: null,
              median: null,
              mean: null,
              std: null,
              unit: null,
            },
          ],
        },
        {
          name: "rnaseq",
          n_features: 38,
          n_samples: 250,
          missing_fraction: 0.0,
        },
      ],
    };

    render(
      <OverviewView
        overview={overview}
        status={null}
        tabular={tabular}
        findings={[
          { code: "horizon_default", severity: "info", message: "Using median follow-up." },
        ]}
        onOpenFindings={vi.fn()}
        onOpenLoadData={vi.fn()}
      />,
    );

    // Non-truncating heading carries accessible title
    const heading = screen.getByRole("heading", {
      name: "TCGA HNSC Long Study Title Without Awkward Clipping",
    });
    expect(heading).toHaveAttribute(
      "title",
      "TCGA HNSC Long Study Title Without Awkward Clipping",
    );
    expect(heading).not.toHaveClass("truncate");

    // overall_missing_fraction rendered (never "—") and legacy fallback works too
    expect(screen.getByText("12.5%")).toBeInTheDocument();
    expect(screen.getByText("0.0%")).toBeInTheDocument();

    // Per-feature descriptive statistics table
    const statsTable = screen.getByRole("table", { name: "clinical feature statistics" });
    expect(within(statsTable).getByText("AGE")).toBeInTheDocument();
    expect(within(statsTable).getByText("years")).toBeInTheDocument();
    expect(within(statsTable).getByText("22.000")).toBeInTheDocument();
    expect(within(statsTable).getByText("61.500")).toBeInTheDocument();
    expect(within(statsTable).getByText("60.250")).toBeInTheDocument();
    expect(within(statsTable).getByText("10.500")).toBeInTheDocument();

    // Null stats render honestly as "—"
    const allMissRow = within(statsTable).getByText("ALL_MISSING").closest("tr");
    expect(allMissRow).not.toBeNull();
    expect(within(allMissRow as HTMLElement).getAllByText("—").length).toBeGreaterThanOrEqual(4);
  });

  it("renders imaging modality keys as neutral pill badges without truncation", () => {
    const overview: OverviewPayload = {
      title: "RT Multi-Modality Demo",
      is_synthetic_demo: true,
      session_mode: "imaging",
      has_imaging: true,
      n_cases: 1,
      has_tabular: false,
      n_tabular_samples: 0,
      cases: [
        {
          case_id: "C01",
          subgroup: "Cohort A",
          shape: [16, 64, 64],
          spacing_mm: [2, 1, 1],
          modalities_present: { ct: true, rtstruct: true, rtdose: true, mr: true },
        },
      ],
      model_spec: null,
      has_cohort: true,
      has_graph: true,
      has_channels: true,
      has_comparison: false,
      has_analytics: true,
      has_interventions: false,
      has_discovery: false,
      has_nlp: false,
      n_manifests: 1,
      n_case_manifests: 1,
    };

    render(
      <OverviewView
        overview={overview}
        status={null}
        tabular={null}
        findings={[]}
        onOpenFindings={vi.fn()}
        onOpenLoadData={vi.fn()}
      />,
    );

    const kpiSection = screen.getByRole("region", { name: "Workspace KPIs" });
    expect(within(kpiSection).getByText("CT")).toBeInTheDocument();
    expect(within(kpiSection).getByText("MR")).toBeInTheDocument();
    expect(within(kpiSection).getByText("RTDOSE")).toBeInTheDocument();
    expect(within(kpiSection).getByText("RTSTRUCT")).toBeInTheDocument();
  });
});
