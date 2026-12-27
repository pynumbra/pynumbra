import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { FindingsDrawer } from "@/components/FindingsDrawer";
import { TopBar } from "@/components/TopBar";
import { collectSessionFindings } from "@/lib/api";
import type { FindingItem, OverviewPayload } from "@/lib/types";

describe("FindingsDrawer and TopBar pill", () => {
  it("renders severity badges accurately and supports closing via Escape", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const findings: FindingItem[] = [
      { code: "crit_check", severity: "critical", message: "Critical leakage found.", source: "Audit" },
      { code: "err_check", severity: "error", message: "Missing label column.", source: "Loader" },
      { code: "warn_check", severity: "warning", message: "Low event count.", source: "Analytics" },
      { code: "info_check", severity: "info", message: "Subsampled for preview.", source: "Workspace" },
    ];

    render(<FindingsDrawer open={true} onClose={onClose} findings={findings} />);

    const dialog = screen.getByRole("dialog", { name: "Session Findings" });
    expect(within(dialog).getByText("Critical: 1")).toBeInTheDocument();
    expect(within(dialog).getByText("Error: 1")).toBeInTheDocument();
    expect(within(dialog).getByText("Warning: 1")).toBeInTheDocument();
    expect(within(dialog).getByText("Info: 1")).toBeInTheDocument();

    expect(within(dialog).getByText("CRITICAL")).toBeInTheDocument();
    expect(within(dialog).getByText("ERROR")).toBeInTheDocument();
    expect(within(dialog).getByText("WARNING")).toBeInTheDocument();
    expect(within(dialog).getByText("INFO")).toBeInTheDocument();

    expect(within(dialog).getByText("Critical leakage found.")).toBeInTheDocument();
    expect(within(dialog).getByText("Low event count.")).toBeInTheDocument();

    await user.keyboard("{Escape}");
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("shows empty state cleanly when no findings exist", () => {
    render(<FindingsDrawer open={true} onClose={() => undefined} findings={[]} />);
    expect(screen.getByText("No findings reported")).toBeInTheDocument();
  });

  it("triggers drawer from single Findings Pill in TopBar", async () => {
    const user = userEvent.setup();
    const onOpenFindings = vi.fn();
    render(
      <TopBar
        activeSection="overview"
        hasImaging={false}
        status={null}
        findings={[{ code: "w1", severity: "warning", message: "Warn" }]}
        theme="dark"
        onToggleTheme={() => undefined}
        onOpenFindings={onOpenFindings}
        onOpenLoadData={() => undefined}
      />,
    );

    const pill = screen.getByTestId("findings-pill");
    expect(pill).toHaveTextContent("1 finding");
    await user.click(pill);
    expect(onOpenFindings).toHaveBeenCalledTimes(1);
  });

  it("extracts analytics.dose_evaluation.findings in collectSessionFindings", () => {
    const overview: OverviewPayload = {
      title: "Demo",
      is_synthetic_demo: true,
      n_cases: 1,
      has_tabular: false,
      n_tabular_samples: 0,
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
      n_manifests: 0,
      n_case_manifests: 0,
    };
    const collected = collectSessionFindings(
      overview,
      null,
      null,
      {
        dose_evaluation: {
          findings: [
            { code: "gamma_low", severity: "warning", message: "Gamma pass rate below 95%." },
          ],
        },
      },
      [],
    );
    expect(collected).toEqual([
      {
        code: "gamma_low",
        severity: "warning",
        message: "Gamma pass rate below 95%.",
        source: "Analytics (dose_evaluation)",
      },
    ]);
  });

  it("extracts classification_curves, classification_ci, and per-endpoint kaplan_meier findings (CA-007)", () => {
    const overview: OverviewPayload = {
      title: "Demo",
      is_synthetic_demo: false,
      n_cases: 0,
      has_tabular: true,
      n_tabular_samples: 50,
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
      n_manifests: 0,
      n_case_manifests: 0,
    };
    const collected = collectSessionFindings(
      overview,
      null,
      null,
      {
        classification_curves: {
          findings: [{ code: "curve_note", severity: "info", message: "ROC note." }],
        },
        classification_ci: {
          findings: [{ code: "ci_warn", severity: "warning", message: "Low bootstrap resamples." }],
        },
        survival_endpoints: {
          DFS: {
            kaplan_meier: {
              findings: [{ code: "dfs_km_note", severity: "info", message: "Median not reached." }],
            },
          },
        },
      },
      [],
    );
    expect(collected.map((f) => f.code)).toEqual(["ci_warn", "curve_note", "dfs_km_note"]);
    expect(collected.map((f) => f.source)).toEqual([
      "Analytics (classification_ci)",
      "Analytics (classification_curves)",
      "Analytics (survival_endpoints.DFS.kaplan_meier)",
    ]);
  });
});
