import { FindingsBannerList } from "@/components/FindingsBannerList";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  formatCount,
  formatDecimal,
  formatHorizonSource,
  horizonSourceTooltip,
} from "@/lib/format";
import type { AnalyticsPayload, FindingItem, TabularPayload } from "@/lib/types";

export interface AnalyticsOverviewTabProps {
  analytics: AnalyticsPayload | null;
  tabular: TabularPayload | null;
  findings: FindingItem[];
}

export function AnalyticsOverviewTab({
  analytics,
  tabular,
  findings,
}: AnalyticsOverviewTabProps) {
  const skipFindings = findings.filter((f) => f.code.includes("skipped"));
  const otherFindings = findings.filter((f) => !f.code.includes("skipped"));
  const dvhKeys = analytics?.dvh_curves ? Object.keys(analytics.dvh_curves) : [];
  const endpointKeys = analytics?.survival_endpoints
    ? Object.keys(analytics.survival_endpoints)
    : [];

  const availabilityGroups: Array<{
    id: string;
    heading: string;
    gridClass: string;
    items: Array<{ label: string; present: boolean; detail?: string }>;
  }> = [
    {
      id: "survival",
      heading: "Survival & Multi-Site",
      gridClass: "grid gap-3 sm:grid-cols-2 lg:grid-cols-3",
      items: [
        {
          label: "Kaplan–Meier",
          present: Boolean(analytics?.kaplan_meier),
          detail: analytics?.kaplan_meier
            ? `n=${formatCount(analytics.kaplan_meier.n_samples)}, ${formatCount(analytics.kaplan_meier.n_events)} events`
            : "Not present",
        },
        {
          label: "Survival Endpoints",
          present: endpointKeys.length > 0,
          detail: endpointKeys.length > 0 ? endpointKeys.join(", ") : "Default curve only",
        },
        {
          label: "Survival Metrics",
          present: Boolean(analytics?.survival),
          detail: analytics?.survival
            ? `C-index: ${formatDecimal(analytics.survival.c_index, 3)}`
            : "Requires survival + score_col",
        },
        {
          label: "Competing Risks",
          present: Boolean(analytics?.competing_risks),
          detail: analytics?.competing_risks
            ? `Target events: ${formatCount(analytics.competing_risks.n_target_events)}`
            : "Not present",
        },
        {
          label: "Multi-Site Survival",
          present: Boolean(analytics?.site_survival),
          detail: analytics?.site_survival
            ? `${formatCount(analytics.site_survival.n_sites)} sites`
            : "Requires site_col + score_col",
        },
        {
          label: "LSO Recalibration",
          present: Boolean(analytics?.survival_recalibration),
          detail: analytics?.survival_recalibration
            ? `${formatCount(analytics.survival_recalibration.n_sites)} folds`
            : "Requires multi-site + score_col",
        },
      ],
    },
    {
      id: "dca-validation",
      heading: "Decision Curves & External Validation",
      gridClass: "grid gap-3 sm:grid-cols-2 lg:grid-cols-3",
      items: [
        {
          label: "Binary DCA",
          present: Boolean(analytics?.decision_curve),
          detail: analytics?.decision_curve
            ? `n=${formatCount(analytics.decision_curve.n_samples)}`
            : "Requires binary labels + [0,1] probs",
        },
        {
          label: "Survival DCA (Vickers)",
          present: Boolean(analytics?.survival_dca),
          detail: analytics?.survival_dca
            ? `t=${formatDecimal(analytics.survival_dca.horizon_time, 1)}`
            : "Requires survival + valid event risk",
        },
        {
          label: "External Validation",
          present: Boolean(analytics?.external_validation),
          detail: analytics?.external_validation
            ? `Ref: ${analytics.external_validation.reference_site_name}`
            : "Not present",
        },
      ],
    },
    {
      id: "classification-dose",
      heading: "Classification, Calibration & Dose",
      gridClass: "grid gap-3 sm:grid-cols-2 lg:grid-cols-4",
      items: [
        {
          label: "Classification",
          present: Boolean(analytics?.classification),
          detail: analytics?.classification
            ? `AUROC: ${formatDecimal(analytics.classification.auroc, 3)}`
            : "Requires label_col + score_col",
        },
        {
          label: "Calibration",
          present: Boolean(analytics?.calibration),
          detail: analytics?.calibration
            ? `ECE: ${formatDecimal(analytics.calibration.expected_calibration_error, 3)}`
            : "Not present",
        },
        {
          label: "Risk–Coverage",
          present: Boolean(analytics?.risk_coverage),
          detail: analytics?.risk_coverage
            ? `AURC: ${formatDecimal(analytics.risk_coverage.aurc, 3)}`
            : "Not present",
        },
        {
          label: "DVH & Dose Eval",
          present: dvhKeys.length > 0 || Boolean(analytics?.dose_evaluation),
          detail:
            dvhKeys.length > 0 || analytics?.dose_evaluation
              ? `${formatCount(dvhKeys.length)} ROI DVHs${analytics?.dose_evaluation ? " + dose eval" : ""}`
              : "Imaging/RT only",
        },
      ],
    },
  ];

  const horizonTime =
    analytics?.site_survival?.horizon_time ??
    analytics?.survival_recalibration?.horizon_time ??
    analytics?.survival_dca?.horizon_time ??
    tabular?.survival_horizon ??
    null;
  const horizonSource =
    analytics?.site_survival?.horizon_source ??
    analytics?.survival_recalibration?.horizon_source ??
    analytics?.survival_dca?.horizon_source ??
    tabular?.horizon_source ??
    null;

  return (
    <div className="space-y-4">
      {horizonTime != null ? (
        <div className="flex flex-wrap items-center gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-2.5 text-xs">
          <span className="text-[var(--text-secondary)]">Active survival evaluation horizon:</span>
          <span className="font-mono font-semibold tabular-nums text-[var(--text-primary)]">
            {formatDecimal(horizonTime, 2)} {tabular?.time_unit ?? analytics?.kaplan_meier?.time_unit ?? "units"}
          </span>
          <Badge
            variant="neutral"
            className="font-mono"
            title={horizonSourceTooltip(horizonSource)}
          >
            {formatHorizonSource(horizonSource)}
          </Badge>
        </div>
      ) : null}

      {!tabular && !analytics?.kaplan_meier && !analytics?.classification ? (
        <Card data-testid="analytics-imaging-scope-note">
          <CardHeader>
            <CardTitle>Imaging-Only Analytics Scope</CardTitle>
            <Badge variant="neutral">Outcomes required for survival/classification</Badge>
          </CardHeader>
          <CardContent className="text-xs text-[var(--text-secondary)]">
            {dvhKeys.length > 0
              ? `Cumulative DVH curves are available for ${formatCount(dvhKeys.length)} ROI(s) across the loaded RT cohort (see Classification & Dose tab). `
              : "No RTSTRUCT + RTDOSE DVH curves are available for the loaded imaging cases yet. "}
            Kaplan–Meier survival curves, Harrell C-index, classification ROC/PR, calibration,
            decision curve analysis, and multi-site LSO recalibration require clinical outcome
            columns or risk predictions (load a CSV/cBioPortal cohort with outcomes to enable
            those tabs).
          </CardContent>
        </Card>
      ) : null}

      <section aria-label="Analytics Availability" className="space-y-4">
        {availabilityGroups.map((group) => (
          <div key={group.id} className="space-y-2">
            <h3 className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              {group.heading}
            </h3>
            <div className={group.gridClass}>
              {group.items.map((item) => (
                <div
                  key={item.label}
                  className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-3"
                >
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-xs font-medium text-[var(--text-primary)]">{item.label}</p>
                    <Badge variant={item.present ? "pass" : "neutral"}>
                      {item.present ? "Available" : "Unavailable"}
                    </Badge>
                  </div>
                  <p className="mt-1 text-[11px] tabular-nums text-[var(--text-secondary)]">
                    {item.detail}
                  </p>
                </div>
              ))}
            </div>
          </div>
        ))}
      </section>

      {skipFindings.length > 0 ? (
        <Card>
          <CardHeader>
            <CardTitle>Skipped Track B &amp; Analytics Prerequisites</CardTitle>
            <Badge variant="info" className="tabular-nums">
              {skipFindings.length}
            </Badge>
          </CardHeader>
          <CardContent>
            <FindingsBannerList findings={skipFindings} />
          </CardContent>
        </Card>
      ) : null}

      {otherFindings.length > 0 ? (
        <Card>
          <CardHeader>
            <CardTitle>Analytics Findings</CardTitle>
            <Badge variant="neutral" className="tabular-nums">
              {otherFindings.length}
            </Badge>
          </CardHeader>
          <CardContent>
            <FindingsBannerList findings={otherFindings} />
          </CardContent>
        </Card>
      ) : null}

      {skipFindings.length === 0 && otherFindings.length === 0 ? (
        <Card>
          <CardContent className="p-4 text-xs text-[var(--text-secondary)]">
            No analytics or Track B findings reported for this session.
          </CardContent>
        </Card>
      ) : null}
    </div>
  );
}
