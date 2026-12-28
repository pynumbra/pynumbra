import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { CohortView } from "@/views/CohortView";
import type { CohortPayload, OverviewPayload, TabularPayload } from "@/lib/types";

const BASE_OVERVIEW: OverviewPayload = {
  title: "Multi-Site Cohort",
  is_synthetic_demo: false,
  session_mode: "imaging_tabular",
  has_imaging: true,
  n_cases: 1,
  has_tabular: true,
  n_tabular_samples: 4,
  cases: [
    {
      case_id: "IMG_01",
      subgroup: "Stage III",
      shape: [12, 32, 32],
      spacing_mm: [2.0, 1.0, 1.0],
      modalities_present: { ct: true },
    },
  ],
  model_spec: null,
  has_cohort: true,
  has_graph: false,
  has_channels: false,
  has_comparison: false,
  has_analytics: true,
  has_interventions: false,
  has_discovery: false,
  has_nlp: false,
  n_manifests: 1,
  n_case_manifests: 1,
};

const FULL_TABULAR: TabularPayload = {
  format: "csv",
  cohort_name: "audit_demo",
  n_samples: 4,
  n_patients: 2,
  n_features_total: 10,
  time_unit: "months",
  subgroup_column: "stage",
  subgroup_distributions: { stage: { "Stage I": 2, MISSING: 2 } },
  rows_truncated: true,
  n_rows_shown: 3,
  rows: [
    {
      case_id: "C_01",
      patient_id: "P_01",
      subgroup: "Stage I",
      event_time: 12.0,
      event_observed: 1,
      label: 1,
      score: 0.82,
      n_missing_features: 0,
      n_total_features: 10,
      missing_fraction: 0.0,
      modality_missing: { clinical: 0 },
    },
    {
      case_id: "C_02",
      patient_id: "P_01",
      subgroup: "Stage I",
      event_time: 18.0,
      event_observed: 0,
      label: 0,
      score: 0.25,
      n_missing_features: 2,
      n_total_features: 10,
      missing_fraction: 0.2,
      modality_missing: { clinical: 2 },
    },
    {
      case_id: "C_03",
      patient_id: "P_02",
      subgroup: "MISSING",
      event_time: 6.0,
      event_observed: 1,
      label: 1,
      score: 0.65,
      n_missing_features: 1,
      n_total_features: 10,
      missing_fraction: 0.1,
      modality_missing: { clinical: 1 },
    },
  ],
  cohort_audit_meta: {
    n_metadata_columns_total: 40,
    n_metadata_columns_included: 20,
    metadata_columns: ["age", "bmi"],
    metadata_columns_truncated: true,
  },
  cohort_audit: {
    n_rows: 4,
    n_unique_cases: 3,
    n_unique_patients: 2,
    sites: ["SITE_A", "__unspecified__"],
    duplicate_case_ids: ["C_01"],
    duplicate_case_counts: { C_01: 2 },
    repeat_patient_clusters: [
      {
        patient_id: "P_01",
        case_ids: ["C_01", "C_02"],
        site_ids: ["SITE_A", "__unspecified__"],
        case_count: 2,
        timepoint_counts: { "0": 1, "1": 1 },
        distinct_timepoint_count: 2,
        missing_timepoint_count: 1,
        cross_site: true,
      },
    ],
    cross_site_patient_ids: ["P_01"],
    placeholder_patient_id_counts: { unknown: 1 },
    placeholder_row_count: 1,
    patient_id_collapse_flagged: true,
    max_cases_per_patient: 2,
    max_patient_case_share: 0.5,
    metadata_columns: ["age", "bmi"],
    overall_missingness: { age: 0.25, bmi: 0.5 },
    site_missingness: {
      SITE_A: { age: 0.0, bmi: 0.5 },
      __unspecified__: { age: 0.5, bmi: 0.5 },
    },
    missingness_gap_by_field: { age: 0.5, bmi: 0.0 },
    max_missingness_gap: 0.5,
    label_discordance: {
      rad_review: {
        secondary_label: "rad_review",
        n_compared: 4,
        discordant_count: 1,
        agreement_rate: 0.75,
        discordance_rate: 0.25,
        cohen_kappa: 0.5,
        confusion: { "0": { "0": 1, "1": 1 }, "1": { "0": 0, "1": 2 } },
        per_site_discordance: { SITE_A: 1 },
        per_site_compared: { SITE_A: 4 },
        per_site_discordance_rate: { SITE_A: 0.25 },
      },
    },
    site_class_counts: { SITE_A: { "0": 1, "1": 2 }, __unspecified__: { "0": 1, "1": 0 } },
    site_label_prevalence: {
      SITE_A: { "0": 0.333, "1": 0.667 },
      __unspecified__: { "0": 1.0, "1": 0.0 },
    },
    max_prevalence_spread: 0.667,
    prevalence_shift_flagged: true,
    numeric_covariate_shift: {
      age: {
        field_name: "age",
        site_stats: {
          SITE_A: { n_finite: 2, median: 60, iqr: 8, mean: 60, std: 4 },
          __unspecified__: { n_finite: 1, median: 50, iqr: 0, mean: 50, std: 0 },
        },
        pairwise_smd: { "SITE_A|__unspecified__": 0.85 },
        max_abs_smd: 0.85,
        max_smd_site_pair: ["SITE_A", "__unspecified__"],
      },
      bmi: {
        field_name: "bmi",
        site_stats: {
          SITE_A: { n_finite: 2, median: 24, iqr: 0, mean: 24, std: 0 },
          __unspecified__: { n_finite: 1, median: 28, iqr: 0, mean: 28, std: 0 },
        },
        pairwise_smd: { "SITE_A|__unspecified__": null },
        max_abs_smd: null,
        max_smd_site_pair: ["SITE_A", "__unspecified__"],
      },
    },
    findings: [
      {
        code: "cross_site_patient_overlap",
        severity: "error",
        message: "Patient P_01 spans multiple sites.",
      },
    ],
  },
};

const FULL_COHORT: CohortPayload = {
  n_included_cases: 1,
  n_excluded_cases: 1,
  n_included_patients: 1,
  ci_level: 0.95,
  n_bootstrap: 500,
  seed: 42,
  overall: {
    dice: {
      metric_name: "dice",
      n_cases: 1,
      n_patients: 1,
      n_finite: 1,
      n_missing_or_nonfinite: 0,
      mean: 0.88,
      std: 0.0,
      median: 0.88,
      iqr: 0.0,
      ci_low: 0.85,
      ci_high: 0.91,
      ci_level: 0.95,
    },
  },
  by_subgroup: {
    "Stage III": {
      dice: {
        metric_name: "dice",
        n_cases: 1,
        n_patients: 1,
        n_finite: 1,
        n_missing_or_nonfinite: 0,
        mean: 0.88,
        std: 0.0,
        median: 0.88,
        iqr: 0.0,
        ci_low: 0.85,
        ci_high: 0.91,
        ci_level: 0.95,
      },
    },
  },
  excluded_reasons: { BAD_CASE: "Missing RTSTRUCT contour" },
  findings: [],
};

describe("CohortView", () => {
  it("renders Track A KPIs, truncation notice, clusters, missingness, prevalence, discordance, SMD nulls, and filters rows", async () => {
    const user = userEvent.setup();
    render(<CohortView overview={BASE_OVERVIEW} cohort={FULL_COHORT} tabular={FULL_TABULAR} />);

    expect(screen.getByRole("heading", { name: /Cohort & Integrity/i })).toBeInTheDocument();
    expect(screen.getByText(/Metadata truncated: 20 of 40 columns/i)).toBeInTheDocument();
    expect(screen.getByText("Patient P_01 spans multiple sites.")).toBeInTheDocument();
    expect(screen.getByText("cross_site")).toBeInTheDocument();

    // Displays human-readable Unspecified while preserving __unspecified__ sentinel in title
    const missTable = screen.getByRole("table", { name: "Site-stratified missingness" });
    const unspecHeader = within(missTable).getByText("Unspecified");
    expect(unspecHeader).toBeInTheDocument();
    expect(unspecHeader).toHaveAttribute("title", "__unspecified__");

    // Label discordance
    expect(screen.getByText("rad_review")).toBeInTheDocument();
    expect(screen.getByText(/Cohen's κ: 0.500/i)).toBeInTheDocument();

    // Top Covariate |SMD| KPI surfaces non-finite bmi pair ahead of finite age (0.850) (CA-001)
    const kpiSection = screen.getByRole("region", { name: "Cohort Integrity Audit KPIs" });
    expect(within(kpiSection).getByText(/bmi \(SITE_A vs Unspecified\): non-finite shift/i)).toBeInTheDocument();
    expect(within(kpiSection).queryByText("0.850")).not.toBeInTheDocument();
    expect(within(kpiSection).queryByText("No finite pairwise SMD")).not.toBeInTheDocument();

    // Patient ID collapse uses warning tone (not error) (CA-004)
    const collapseBadge = screen.getByText("Patient ID Collapse Flagged");
    expect(collapseBadge.className).toContain("--sem-warning-text");
    expect(collapseBadge.className).not.toContain("--sem-error-text");

    // Covariate shift renders null SMD honestly as "—" and marks non-finite pair
    const smdTable = screen.getByRole("table", { name: "Numeric covariate shift" });
    const bmiRow = within(smdTable).getByText("bmi").closest("tr");
    expect(within(bmiRow as HTMLElement).getAllByText("—").length).toBeGreaterThanOrEqual(1);
    expect(within(bmiRow as HTMLElement).getByText("non-finite")).toBeInTheDocument();
    expect(within(smdTable).getByText("0.850")).toBeInTheDocument();

    // Subgroup distribution preserves MISSING and uses md:grid-cols-3
    const missingBadge = screen.getByText("MISSING: 2");
    expect(missingBadge).toBeInTheDocument();
    expect(missingBadge.closest("div.grid")).toHaveClass("md:grid-cols-3");

    // Imaging cohort excluded reason
    expect(screen.getByText("BAD_CASE")).toBeInTheDocument();
    expect(screen.getByText("Missing RTSTRUCT contour")).toBeInTheDocument();

    // Search & filter tabular rows
    const rowsTable = screen.getByRole("table", { name: "Tabular cohort rows" });
    expect(within(rowsTable).getByText("C_01")).toBeInTheDocument();
    expect(within(rowsTable).getByText("C_02")).toBeInTheDocument();
    await user.type(screen.getByLabelText("Search cohort rows"), "C_03");
    expect(within(rowsTable).queryByText("C_01")).not.toBeInTheDocument();
    expect(within(rowsTable).getByText("C_03")).toBeInTheDocument();
  });

  it("shows honest empty state when neither cohort nor tabular data is loaded", () => {
    render(
      <CohortView
        overview={{
          ...BASE_OVERVIEW,
          cases: [],
          n_cases: 0,
          has_imaging: false,
          has_tabular: false,
        }}
        cohort={null}
        tabular={null}
      />,
    );
    expect(
      screen.getByText(/No cohort evaluation or tabular integrity audit data is loaded/i),
    ).toBeInTheDocument();
  });
});
