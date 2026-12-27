import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { OverviewView } from "@/views/OverviewView";
import type { OverviewPayload, TabularPayload } from "@/lib/types";

describe("OverviewView", () => {
  it("renders tabular KPI strip, cohort metadata, feature table, and findings summary cleanly", () => {
    const overview: OverviewPayload = {
      title: "TCGA HNSC Cohort",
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
        { name: "clinical", n_features: 10, n_samples: 250, missing_fraction: 0.04 },
        { name: "rnaseq", n_features: 30, n_samples: 250, missing_fraction: 0.0 },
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

    expect(screen.getByRole("heading", { name: "TCGA HNSC Cohort" })).toBeInTheDocument();
    expect(screen.getByText("No compatible imaging model")).toBeInTheDocument();
    expect(screen.getByText("245")).toBeInTheDocument();
    expect(screen.getByText("40")).toBeInTheDocument();
    expect(screen.getByText("clinical")).toBeInTheDocument();
    expect(screen.getByText("rnaseq")).toBeInTheDocument();
    expect(screen.getByText("4.0%")).toBeInTheDocument();
    expect(screen.getByText("Using median follow-up.")).toBeInTheDocument();
  });
});
