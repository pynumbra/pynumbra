import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { AnalyticsView } from "@/views/AnalyticsView";
import type { AnalyticsPayload, FindingItem, TabularPayload } from "@/lib/types";

const SAMPLE_TABULAR: TabularPayload = {
  format: "csv",
  cohort_name: "survival_demo",
  time_unit: "months",
  survival_horizon: 24.0,
  horizon_source: "explicit",
};

const SAMPLE_ANALYTICS: AnalyticsPayload = {
  kaplan_meier: {
    n_samples: 100,
    n_events: 40,
    n_censored: 60,
    time_unit: "months",
    ci_level: 0.95,
    times: [0, 12, 24],
    survival: [1.0, 0.75, 0.55],
    ci_low: [1.0, 0.65, 0.44],
    ci_high: [1.0, 0.85, 0.66],
    censored_times: [18],
    censored_survival: [0.65],
    at_risk_table: [
      { time: 0, n_at_risk: 100, n_events: 0, n_censored: 0 },
      { time: 12, n_at_risk: 80, n_events: 20, n_censored: 30 },
      { time: 24, n_at_risk: 40, n_events: 20, n_censored: 30 },
    ],
    median_survival: 26.5,
    findings: [],
  },
  kaplan_meier_at_risk_summary: [
    { time: 0, time_end: 12, n_at_risk: 100, n_events: 20, n_censored: 30, is_binned: true },
    { time: 12, time_end: 24, n_at_risk: 50, n_events: 20, n_censored: 30, is_binned: true },
  ],
  survival_endpoints: {
    OS: {
      label: "Overall Survival (OS)",
      time_unit: "months",
      n_samples: 100,
      n_events: 40,
      n_censored: 60,
      kaplan_meier: {
        n_samples: 100,
        n_events: 40,
        n_censored: 60,
        time_unit: "months",
        ci_level: 0.95,
        times: [0, 12, 24],
        survival: [1.0, 0.75, 0.55],
        ci_low: [1.0, 0.65, 0.44],
        ci_high: [1.0, 0.85, 0.66],
        censored_times: [18],
        censored_survival: [0.65],
        at_risk_table: [],
        median_survival: 26.5,
        findings: [],
      },
      kaplan_meier_at_risk_summary: [
        { time: 0, time_end: 12, n_at_risk: 100, n_events: 20, n_censored: 30, is_binned: true },
        { time: 12, time_end: 24, n_at_risk: 50, n_events: 20, n_censored: 30, is_binned: true },
      ],
      stratified_km: {
        STAGE: {
          time_unit: "months",
          n_groups: 2,
          n_missing_excluded: 3,
          missing_note: "3 patient(s) with missing subgroup excluded from stratified curves.",
          groups: [
            {
              label: "Stage I",
              n: 50,
              n_events: 15,
              median_survival: null,
              curve: {
                n_samples: 50,
                n_events: 15,
                n_censored: 35,
                time_unit: "months",
                ci_level: 0.95,
                times: [0, 12, 24],
                survival: [1, 0.85, 0.7],
                ci_low: [1, 0.75, 0.58],
                ci_high: [1, 0.95, 0.82],
                censored_times: [],
                censored_survival: [],
                at_risk_table: [],
                median_survival: null,
                findings: [],
              },
            },
            {
              label: "Stage III",
              n: 47,
              n_events: 25,
              median_survival: 18.0,
              curve: {
                n_samples: 47,
                n_events: 25,
                n_censored: 22,
                time_unit: "months",
                ci_level: 0.95,
                times: [0, 12, 24],
                survival: [1, 0.65, 0.4],
                ci_low: [1, 0.5, 0.25],
                ci_high: [1, 0.8, 0.55],
                censored_times: [],
                censored_survival: [],
                at_risk_table: [],
                median_survival: 18.0,
                findings: [],
              },
            },
          ],
        },
      },
    },
    DFS: {
      label: "Disease-Free Survival (DFS)",
      time_unit: "months",
      n_samples: 90,
      n_events: 45,
      n_censored: 45,
      kaplan_meier: {
        n_samples: 90,
        n_events: 45,
        n_censored: 45,
        time_unit: "months",
        ci_level: 0.95,
        times: [0, 12, 24],
        survival: [1.0, 0.6, 0.42],
        ci_low: [1.0, 0.5, 0.3],
        ci_high: [1.0, 0.7, 0.54],
        censored_times: [],
        censored_survival: [],
        at_risk_table: [],
        median_survival: 16.0,
        findings: [],
      },
      kaplan_meier_at_risk_summary: [
        { time: 0, time_end: 24, n_at_risk: 90, n_events: 45, n_censored: 45, is_binned: true },
      ],
    },
  },
  survival: {
    n_samples: 100,
    n_events: 40,
    censoring_fraction: 0.6,
    n_comparable_pairs: 1500,
    c_index: 0.742,
    ipcw_brier_by_horizon: { "24.0": 0.175 },
    findings: [],
  },
  competing_risks: {
    n_samples: 100,
    target_event: 1,
    n_target_events: 28,
    n_competing_events: 12,
    n_censored: 60,
    event_times: [0, 12, 24],
    aalen_johansen_cif: [0.0, 0.15, 0.29],
    naive_one_minus_km: [0.0, 0.18, 0.35],
    cif_by_horizon: { "24.0": 0.29 },
    cause_specific_c_index: 0.71,
    findings: [],
  },
  site_survival: {
    n_samples: 100,
    n_events: 40,
    event_rate: 0.4,
    n_sites: 2,
    horizon_time: 24.0,
    horizon_source: "explicit",
    predicted_survival_source: "lso_recalibrated_out_of_sample",
    pooled_c_index: 0.76,
    pooled_c_index_ci_low: 0.68,
    pooled_c_index_ci_high: 0.84,
    weighted_within_site_c_index: 0.71,
    pooled_vs_within_site_gap: 0.05,
    worst_site_c_index: 0.68,
    event_rate_spread: 0.2,
    pooled_ipcw_auroc: 0.78,
    pooled_ipcw_brier_score: 0.165,
    pooled_oe_ratio: 1.02,
    pooled_observed_event_probability: 0.42,
    pooled_mean_predicted_event_probability: 0.41,
    site_summaries: [
      {
        site_id: "SITE_A",
        n_samples: 55,
        n_events: 16,
        event_rate: 0.291,
        c_index: 0.74,
        c_index_ci_low: 0.62,
        c_index_ci_high: 0.85,
        ipcw_auroc: 0.75,
        ipcw_brier_score: 0.15,
        oe_ratio: 0.98,
        observed_event_probability: 0.32,
        mean_predicted_event_probability: 0.33,
      },
      {
        site_id: "SITE_B",
        n_samples: 45,
        n_events: 24,
        event_rate: 0.533,
        c_index: 0.68,
        c_index_ci_low: 0.55,
        c_index_ci_high: 0.79,
        ipcw_auroc: 0.7,
        ipcw_brier_score: 0.19,
        oe_ratio: 1.07,
        observed_event_probability: 0.54,
        mean_predicted_event_probability: 0.5,
      },
    ],
    findings: [],
  },
  survival_recalibration: {
    evaluation_mode: "leave_site_out_oof",
    method: "slope_intercept",
    horizon_time: 24.0,
    horizon_source: "explicit",
    n_sites: 2,
    n_samples: 100,
    n_events: 40,
    folds: [
      {
        fold_id: "lso_SITE_A",
        held_out_site: "SITE_A",
        n_train: 45,
        n_test: 55,
        train_sites: ["SITE_B"],
        recalibrator: {
          method: "slope_intercept",
          horizon_time: 24.0,
          intercept: -0.2,
          baseline_log_cumulative_hazard: -0.2,
          slope: 0.95,
          clip_eps: 1e-6,
          n_fit_samples: 45,
          n_fit_events: 24,
          n_fit_events_by_horizon: 18,
          n_fit_censored_before_horizon: 6,
          observed_event_probability: 0.52,
          converged: true,
          l2_penalty: 0.0,
          input_source: "risk_scores",
        },
        calibration: {
          n_samples: 55,
          n_events: 16,
          n_events_by_horizon: 12,
          n_censored_before_horizon: 5,
          censoring_fraction_before_horizon: 0.09,
          horizon_time: 24.0,
          observed_event_probability: 0.32,
          mean_predicted_event_probability: 0.33,
          oe_ratio: 0.97,
          calibration_in_the_large: -0.02,
          calibration_intercept: -0.05,
          calibration_slope: 0.99,
          ipcw_brier_score: 0.15,
          n_bins: 2,
          bins: [],
          findings: [],
        },
        raw_calibration: null,
      },
    ],
    recalibrated_calibration: {
      n_samples: 100,
      n_events: 40,
      n_events_by_horizon: 30,
      n_censored_before_horizon: 10,
      censoring_fraction_before_horizon: 0.1,
      horizon_time: 24.0,
      observed_event_probability: 0.42,
      mean_predicted_event_probability: 0.41,
      oe_ratio: 1.02,
      calibration_in_the_large: 0.01,
      calibration_intercept: 0.0,
      calibration_slope: 1.01,
      ipcw_brier_score: 0.165,
      n_bins: 2,
      bins: [
        { bin_index: 0, n_samples: 50, n_events_by_horizon: 10, mean_predicted_event_probability: 0.25, km_observed_event_probability: 0.24 },
        { bin_index: 1, n_samples: 50, n_events_by_horizon: 20, mean_predicted_event_probability: 0.6, km_observed_event_probability: 0.62 },
      ],
      findings: [],
    },
    raw_calibration: null,
    findings: [],
  },
  decision_curve: {
    n_samples: 100,
    n_positive: 35,
    prevalence: 0.35,
    thresholds: [0.1, 0.3, 0.5],
    net_benefit_model: [0.28, 0.2, 0.08],
    net_benefit_all: [0.27, 0.07, -0.3],
    net_benefit_none: [0, 0, 0],
    net_interventions_avoided_per_100: [5, 18, 25],
    findings: [],
  },
  survival_dca: {
    n_samples: 100,
    n_events: 40,
    horizon_time: 24.0,
    horizon_source: "explicit",
    risk_source: "lso_recalibrated_event_risk",
    observed_event_probability: 0.42,
    censoring_fraction_before_horizon: 0.15,
    thresholds: [0.1, 0.3, 0.5],
    net_benefit_model: [0.35, 0.25, 0.11],
    net_benefit_all: [0.33, 0.17, -0.16],
    net_benefit_none: [0, 0, 0],
    net_interventions_avoided_per_100: [8, 20, 28],
    positive_threshold_min: 0.1,
    positive_threshold_max: 0.5,
    findings: [],
  },
  classification: {
    n_samples: 100,
    n_positive: 35,
    n_negative: 65,
    prevalence: 0.35,
    threshold: 0.5,
    probabilities_calibrated: false,
    confusion_matrix: { tp: 28, fp: 10, tn: 55, fn: 7 },
    auroc: 0.85,
    auprc: 0.78,
    sensitivity: 0.8,
    specificity: 0.846,
    ppv: 0.737,
    npv: 0.887,
    f1: 0.767,
    balanced_accuracy: 0.823,
    findings: [],
  },
  classification_ci: {
    n_samples: 100,
    n_positive: 35,
    n_negative: 65,
    n_bootstrap: 500,
    ci_level: 0.95,
    seed: 0,
    auroc: 0.85,
    auroc_ci_low: 0.78,
    auroc_ci_high: 0.92,
    auprc: 0.78,
    auprc_ci_low: 0.68,
    auprc_ci_high: 0.88,
    findings: [],
  },
  classification_curves: {
    n_samples: 100,
    n_positive: 35,
    n_negative: 65,
    prevalence: 0.35,
    threshold: 0.5,
    auroc: 0.85,
    auprc: 0.78,
    fpr: [0, 0.15, 1],
    tpr: [0, 0.8, 1],
    roc_thresholds: [null, 0.5, 0],
    precision: [1, 0.74, 0.35],
    recall: [0, 0.8, 1],
    pr_thresholds: [1, 0.5, 0],
    operating_fpr: 0.15,
    operating_tpr: 0.8,
    operating_precision: 0.74,
    operating_recall: 0.8,
    findings: [],
  },
  calibration: {
    brier_score: 0.19,
    expected_calibration_error: 0.11,
    max_calibration_error: 0.22,
    prevalence: 0.35,
    n_samples: 100,
    n_bins: 2,
    bin_counts: [50, 50],
    bin_confidences: [0.2, 0.8],
    bin_accuracies: [0.3, 0.68],
    observed_rate: 0.35,
    expected_rate: 0.49,
    oe_ratio: 0.71,
    calibration_intercept: -0.4,
    calibration_slope: 0.75,
    converged: true,
    findings: [
      { code: "high_ece", severity: "warning", message: "ECE exceeds 0.10 threshold." },
    ],
  },
  risk_coverage: {
    coverages: [0.2, 0.5, 1.0],
    risks: [0.05, 0.1, 0.18],
    aurc: 0.112,
    n_samples: 100,
  },
  dvh_reference_roi: "PTV_60",
  dvh_curves: {
    PTV_60: {
      roi_name: "PTV_60",
      dose_unit: "Gy",
      volume_unit: "cc",
      voxel_count: 1000,
      volume_cc: 120.5,
      min_gy: 54,
      max_gy: 66,
      mean_gy: 61.2,
      d98_gy: 57.5,
      d95_gy: 59.8,
      d50_gy: 61.0,
      d2_gy: 64.5,
      bin_width_gy: 0.5,
      n_bins: 3,
      curve_dose_gy: [0, 59.8, 66],
      curve_volume_pct: [100, 95, 0],
    },
  },
  dose_evaluation: {
    case: { case_id: "DEMO_01" },
    dose_unit: "Gy",
    evaluated_region: "body_mask",
    global_mae_gy: 1.45,
    global_rmse_gy: 2.1,
    global_bias_gy: -0.2,
    dvh_score_gy: 1.15,
    roi_errors: {
      PTV_60: {
        roi_name: "PTV_60",
        dose_unit: "Gy",
        volume_unit: "cc",
        voxel_count: 1000,
        volume_cc: 120.5,
        mae_gy: 1.2,
        rmse_gy: 1.6,
        bias_gy: -0.1,
        max_abs_error_gy: 4.5,
        dmean_error_gy: -0.1,
        d98_error_gy: -0.5,
        d95_error_gy: -0.3,
        d50_error_gy: -0.1,
        d2_error_gy: 0.4,
        dmax_error_gy: 1.2,
      },
    },
    findings: [],
  },
};

const SKIP_FINDINGS: FindingItem[] = [
  {
    code: "site_survival_skipped_missing_site_values",
    severity: "info",
    message: "Multi-site survival evaluation skipped because site metadata is unavailable.",
    source: "Tabular Cohort",
  },
];

describe("AnalyticsView", () => {
  it("supports all 5 accessible tabs, endpoint switching, stratified KM missing note, LSO null raw cal, DCA separation, honest calibration badge, and DVH/dose", async () => {
    const user = userEvent.setup();
    render(
      <AnalyticsView
        analytics={SAMPLE_ANALYTICS}
        tabular={SAMPLE_TABULAR}
        findings={SKIP_FINDINGS}
      />,
    );

    const tablist = screen.getByRole("tablist", { name: "Analytics sections" });
    expect(within(tablist).getAllByRole("tab")).toHaveLength(5);
    expect(screen.getByText(/Multi-site survival evaluation skipped/i)).toBeInTheDocument();

    // Overview tab groups 13 availability cards without an orphan row
    expect(screen.getByText("Survival & Multi-Site")).toBeInTheDocument();
    expect(screen.getByText("Decision Curves & External Validation")).toBeInTheDocument();
    expect(screen.getByText("Classification, Calibration & Dose")).toBeInTheDocument();

    // Survival & KM tab
    await user.click(screen.getByRole("tab", { name: "Survival & KM" }));
    expect(screen.getByText("Events sum: 40 / 40")).toBeInTheDocument();
    expect(screen.getByText("Censored sum: 60 / 60")).toBeInTheDocument();
    expect(
      screen.getByText("3 patient(s) with missing subgroup excluded from stratified curves."),
    ).toBeInTheDocument();
    expect(screen.getByText("0.742")).toBeInTheDocument();
    expect(screen.getByText(/Aalen–Johansen CIF vs. Naive 1 − KM/i)).toBeInTheDocument();

    // Switch survival endpoint OS -> DFS
    await user.click(screen.getByRole("button", { name: "Disease-Free Survival (DFS)" }));
    expect(screen.getByText("Events sum: 45 / 45")).toBeInTheDocument();

    // Multi-Site & Recalibration tab
    await user.click(screen.getByRole("tab", { name: "Multi-Site & Recalibration" }));
    expect(screen.getByText("explicit")).toBeInTheDocument();
    expect(screen.getByText("lso_SITE_A")).toBeInTheDocument();
    expect(screen.getByText(/raw_calibration: null/i)).toBeInTheDocument();

    // Decision Curves tab: strict separation & plain-language tooltips
    await user.click(screen.getByRole("tab", { name: "Decision Curves" }));
    expect(screen.getByText(/Prevalence \(n_pos \/ n\): 35\.0%/i)).toBeInTheDocument();
    const riskSourceBadges = screen.getAllByText(/risk_source: lso_recalibrated_event_risk/i);
    expect(riskSourceBadges.length).toBeGreaterThanOrEqual(1);
    expect(riskSourceBadges[0]).toHaveAttribute("title", expect.stringMatching(/leave-site-out/i));
    expect(
      screen.getByText(/horizon_source: explicit/i),
    ).toHaveAttribute("title", expect.stringMatching(/User-specified/i));
    expect(screen.getByText("42.0%")).toBeInTheDocument();

    // Classification & Dose tab
    await user.click(screen.getByRole("tab", { name: "Classification & Dose" }));
    expect(screen.getByText("Miscalibrated / Review")).toBeInTheDocument();
    expect(screen.queryByText(/^CALIBRATED$/i)).not.toBeInTheDocument();
    expect(screen.getByText(/AURC: 0.1120/i)).toBeInTheDocument();
    expect(screen.getByText(/Reference ROI: PTV_60 · D95 = 59.80 Gy/i)).toBeInTheDocument();
    const deliverabilityToken = screen.getByText(/deliverability_not_inferred/i);
    expect(deliverabilityToken).toBeInTheDocument();
    expect(deliverabilityToken).toHaveAttribute(
      "title",
      expect.stringMatching(/plan deliverability/i),
    );
    const cmTable = screen.getByRole("table", { name: "Classification confusion matrix" });
    expect(cmTable.closest("div.max-w-lg")).not.toBeNull();
  });

  it("labels unverified calibration honestly without emitting CALIBRATED falsely", async () => {
    const user = userEvent.setup();
    render(
      <AnalyticsView
        analytics={{
          calibration: {
            brier_score: 0.14,
            expected_calibration_error: 0.03,
            max_calibration_error: 0.05,
            prevalence: 0.4,
            n_samples: 80,
            n_bins: 2,
            bin_counts: [40, 40],
            bin_confidences: [0.25, 0.75],
            bin_accuracies: [0.24, 0.74],
            observed_rate: 0.4,
            expected_rate: 0.4,
            oe_ratio: 1.0,
            calibration_intercept: 0.0,
            calibration_slope: 1.0,
            converged: true,
            findings: [],
          },
        }}
        tabular={null}
        findings={[]}
      />,
    );

    const overviewTab = screen.getByRole("tab", { name: "Overview" });
    overviewTab.focus();
    await user.keyboard("{End}");
    expect(
      screen.getByRole("tab", { name: "Classification & Dose" }),
    ).toHaveAttribute("aria-selected", "true");
    expect(screen.getByText("Unverified")).toBeInTheDocument();
    expect(screen.queryByText(/^CALIBRATED$/i)).not.toBeInTheDocument();
  });

  it("does not fall back to OS at-risk rows or stratified KM when switched DFS omits them (CA-002)", async () => {
    const user = userEvent.setup();
    render(
      <AnalyticsView
        analytics={{
          ...SAMPLE_ANALYTICS,
          stratified_km: SAMPLE_ANALYTICS.survival_endpoints?.OS?.stratified_km,
          survival_endpoints: {
            OS: SAMPLE_ANALYTICS.survival_endpoints!.OS!,
            DFS: {
              label: "Disease-Free Survival (DFS)",
              time_unit: "months",
              n_samples: 90,
              n_events: 45,
              n_censored: 45,
              kaplan_meier: SAMPLE_ANALYTICS.survival_endpoints!.DFS!.kaplan_meier,
              kaplan_meier_at_risk_summary: null,
            },
          },
        }}
        tabular={SAMPLE_TABULAR}
        findings={[]}
      />,
    );

    await user.click(screen.getByRole("tab", { name: "Survival & KM" }));
    expect(screen.getByText("Events sum: 40 / 40")).toBeInTheDocument();
    expect(screen.getAllByText(/Stratified KM by STAGE/i).length).toBeGreaterThanOrEqual(1);

    await user.click(screen.getByRole("button", { name: "Disease-Free Survival (DFS)" }));
    expect(screen.queryByText("Events sum: 40 / 40")).not.toBeInTheDocument();
    expect(
      screen.queryByRole("table", { name: "Kaplan-Meier at-risk summary" }),
    ).not.toBeInTheDocument();
    expect(screen.queryByText(/Stratified KM by STAGE/i)).not.toBeInTheDocument();
  });

  it("does not emit a green Verified calibration badge when caller flags calibrated despite high ECE/MCE and small n (CA-003)", async () => {
    const user = userEvent.setup();
    render(
      <AnalyticsView
        analytics={{
          classification: {
            ...SAMPLE_ANALYTICS.classification!,
            probabilities_calibrated: true,
          },
          calibration: {
            brier_score: 0.19,
            expected_calibration_error: 0.25,
            max_calibration_error: 0.495,
            prevalence: 0.5,
            n_samples: 12,
            n_bins: 4,
            bin_counts: [3, 3, 3, 3],
            bin_confidences: [0.15, 0.4, 0.65, 0.9],
            bin_accuracies: [0.0, 0.67, 0.33, 1.0],
            observed_rate: 0.5,
            expected_rate: 0.525,
            oe_ratio: 1.051,
            calibration_intercept: 0.0,
            calibration_slope: 1.049,
            converged: true,
            findings: [],
          },
        }}
        tabular={null}
        findings={[]}
      />,
    );

    await user.click(screen.getByRole("tab", { name: "Classification & Dose" }));
    const badge = screen.getByText("Caller-flagged calibrated");
    expect(badge.className).toContain("--badge-neutral-text");
    expect(badge.className).not.toContain("--sem-pass-text");
    expect(screen.queryByText(/^Verified$/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/^CALIBRATED$/i)).not.toBeInTheDocument();
    expect(screen.getByText(/check O:E and slope bands rather than ECE\/MCE/i)).toBeInTheDocument();
  });

  it("renders honest skip state when analytics payloads are missing", async () => {
    const user = userEvent.setup();
    render(<AnalyticsView analytics={{}} tabular={null} findings={SKIP_FINDINGS} />);

    await user.click(screen.getByRole("tab", { name: "Multi-Site & Recalibration" }));
    expect(
      screen.getByText(/No multi-site survival, LSO recalibration, or external validation/i),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/site metadata is unavailable/i),
    ).toBeInTheDocument();
  });
});
