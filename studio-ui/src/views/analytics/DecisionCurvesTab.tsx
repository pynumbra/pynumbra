import { LineCurveChart } from "@/components/charts";
import { FindingsBannerList } from "@/components/FindingsBannerList";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  formatCount,
  formatDecimal,
  formatHorizonSource,
  formatPercent,
  formatRiskSource,
  horizonSourceTooltip,
  riskSourceTooltip,
} from "@/lib/format";
import type { AnalyticsPayload, FindingItem, TabularPayload } from "@/lib/types";

function computeDcaYDomain(
  modelY: number[],
  allY: number[],
  prevalence: number | null,
): { domain: [number, number]; clipped: boolean; minRaw: number; minClip: number } {
  const finiteModel = modelY.filter((v) => Number.isFinite(v));
  const finiteAll = allY.filter((v) => Number.isFinite(v));
  const allVals = [...finiteModel, ...finiteAll];
  const minRaw = allVals.length > 0 ? Math.min(...allVals) : 0;
  const maxRaw = allVals.length > 0 ? Math.max(...allVals, 0) : 0.1;
  const basePeak = Math.max(maxRaw, prevalence != null && Number.isFinite(prevalence) ? prevalence : 0, 0.05);
  const yMax = basePeak * 1.15;
  const floorCap = -Math.max(0.05, Math.min(0.2, basePeak * 0.6));
  const minClip = Math.max(minRaw, floorCap);
  const clipped = minRaw < floorCap - 1e-6;
  return {
    domain: [minClip, yMax],
    clipped,
    minRaw,
    minClip,
  };
}

export interface DecisionCurvesTabProps {
  analytics: AnalyticsPayload | null;
  tabular: TabularPayload | null;
  findings: FindingItem[];
}

export function DecisionCurvesTab({
  analytics,
  tabular,
  findings,
}: DecisionCurvesTabProps) {
  const binaryDca = analytics?.decision_curve ?? null;
  const survivalDca = analytics?.survival_dca ?? null;
  const timeUnit = tabular?.time_unit ?? analytics?.kaplan_meier?.time_unit ?? "units";

  const binarySkipFindings = findings.filter(
    (f) => f.code.includes("dca_skipped") && !f.code.includes("survival_dca_skipped"),
  );
  const survivalSkipFindings = findings.filter((f) => f.code.includes("survival_dca_skipped"));

  const binaryY = binaryDca
    ? computeDcaYDomain(binaryDca.net_benefit_model, binaryDca.net_benefit_all, binaryDca.prevalence)
    : null;
  const survivalY = survivalDca
    ? computeDcaYDomain(
        survivalDca.net_benefit_model,
        survivalDca.net_benefit_all,
        survivalDca.observed_event_probability,
      )
    : null;

  return (
    <div className="space-y-4">
      <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-2.5 text-[11px] text-[var(--text-secondary)]">
        Binary Classification DCA and Vickers Survival DCA are evaluated separately because binary{" "}
        <code className="font-mono">prevalence</code> (<code>n_positive / n_samples</code>) is not
        interchangeable with KM-estimated horizon{" "}
        <code className="font-mono">observed_event_probability</code> under right-censoring.
      </div>

      {/* Strictly Separate Panel 1: Binary Classification DCA */}
      <Card>
        <CardHeader className="flex-wrap">
          <div className="flex flex-wrap items-center gap-2">
            <CardTitle>Binary Classification DCA</CardTitle>
            <Badge variant="neutral">
              {binaryDca ? "Binary outcome" : "Unavailable"}
            </Badge>
          </div>
          {binaryDca ? (
            <div className="flex flex-wrap gap-1.5">
              <Badge variant="neutral" className="tabular-nums">
                Prevalence (n_pos / n): {formatPercent(binaryDca.prevalence)} (
                {formatCount(binaryDca.n_positive)} / {formatCount(binaryDca.n_samples)})
              </Badge>
            </div>
          ) : null}
        </CardHeader>
        <CardContent className="space-y-4">
          {!binaryDca ? (
            <div className="space-y-3">
              <p className="text-xs text-[var(--text-secondary)]">
                Binary Classification DCA is not available in this session. It requires binary
                labels and predicted probabilities inside <code>[0, 1]</code>.
              </p>
              <FindingsBannerList findings={binarySkipFindings} />
            </div>
          ) : (
            <>
              <div className="grid gap-4 lg:grid-cols-2">
                <LineCurveChart
                  title="Binary Net Benefit"
                  description={`Binary prevalence = ${formatPercent(binaryDca.prevalence)}`}
                  xLabel="Threshold probability"
                  yLabel="Net benefit"
                  yDomain={binaryY?.domain}
                  clipNote={
                    binaryY?.clipped
                      ? `Y-axis clipped at ${formatDecimal(binaryY.minClip, 2)} (raw min ${formatDecimal(binaryY.minRaw, 2)})`
                      : undefined
                  }
                  horizontalZero
                  series={[
                    {
                      id: "bin-model",
                      label: "Model",
                      x: binaryDca.thresholds,
                      y: binaryDca.net_benefit_model,
                      color: "var(--chart-1)",
                    },
                    {
                      id: "bin-all",
                      label: "Treat All",
                      x: binaryDca.thresholds,
                      y: binaryDca.net_benefit_all,
                      color: "var(--chart-2)",
                      dashArray: "6 3",
                    },
                    {
                      id: "bin-none",
                      label: "Treat None",
                      x: binaryDca.thresholds,
                      y: binaryDca.net_benefit_none,
                      color: "var(--chart-ref)",
                      dashArray: "2 3",
                    },
                  ]}
                />
                <LineCurveChart
                  title="Binary Net Interventions Avoided per 100"
                  xLabel="Threshold probability"
                  yLabel="Avoided per 100"
                  horizontalZero
                  series={[
                    {
                      id: "bin-avoided",
                      label: "Net avoided / 100",
                      x: binaryDca.thresholds,
                      y: binaryDca.net_interventions_avoided_per_100,
                      color: "var(--chart-2)",
                    },
                  ]}
                />
              </div>
              {binaryDca.findings.length > 0 ? (
                <FindingsBannerList findings={binaryDca.findings} compact />
              ) : null}
            </>
          )}
        </CardContent>
      </Card>

      {/* Strictly Separate Panel 2: Vickers Survival DCA */}
      <Card>
        <CardHeader className="flex-wrap">
          <div className="flex flex-wrap items-center gap-2">
            <CardTitle>Vickers Survival DCA (Time-to-Event)</CardTitle>
            <Badge variant="neutral">{survivalDca ? "KM-adjusted horizon" : "Unavailable"}</Badge>
          </div>
          {survivalDca ? (
            <div className="flex flex-wrap gap-1.5">
              <Badge variant="neutral" className="font-mono tabular-nums">
                Horizon: {formatDecimal(survivalDca.horizon_time, 2)} {timeUnit}
              </Badge>
              <Badge variant="neutral" className="font-mono">
                <abbr
                  title={horizonSourceTooltip(survivalDca.horizon_source)}
                  className="cursor-help underline decoration-dotted underline-offset-2"
                >
                  horizon_source: {formatHorizonSource(survivalDca.horizon_source)}
                </abbr>
              </Badge>
              <Badge variant="neutral" className="font-mono">
                <abbr
                  title={riskSourceTooltip(survivalDca.risk_source)}
                  className="cursor-help underline decoration-dotted underline-offset-2"
                >
                  risk_source: {formatRiskSource(survivalDca.risk_source)}
                </abbr>
              </Badge>
            </div>
          ) : null}
        </CardHeader>
        <CardContent className="space-y-4">
          {!survivalDca ? (
            <div className="space-y-3">
              <p className="text-xs text-[var(--text-secondary)]">
                Vickers Survival DCA is not available in this session. It requires survival
                time/event data plus event risk probabilities in <code>[0, 1]</code> or
                out-of-sample LSO recalibrated predictions.
              </p>
              <FindingsBannerList findings={survivalSkipFindings} />
            </div>
          ) : (
            <>
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2">
                  <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                    KM Observed Event Prob.
                  </p>
                  <p className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                    {formatPercent(survivalDca.observed_event_probability)}
                  </p>
                </div>
                <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2">
                  <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                    Censoring Before Horizon
                  </p>
                  <p className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                    {formatPercent(survivalDca.censoring_fraction_before_horizon)}
                  </p>
                </div>
                <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2">
                  <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                    Positive Threshold Range
                  </p>
                  <p className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                    {survivalDca.positive_threshold_min != null &&
                    survivalDca.positive_threshold_max != null
                      ? `[${formatDecimal(survivalDca.positive_threshold_min, 2)}, ${formatDecimal(survivalDca.positive_threshold_max, 2)}]`
                      : "None"}
                  </p>
                </div>
                <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2">
                  <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                    Samples / Events
                  </p>
                  <p className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                    {formatCount(survivalDca.n_samples)} / {formatCount(survivalDca.n_events)}
                  </p>
                </div>
              </div>

              <div className="grid gap-4 lg:grid-cols-2">
                <LineCurveChart
                  title="Survival Net Benefit"
                  description={`t = ${formatDecimal(survivalDca.horizon_time, 2)} ${timeUnit} · risk_source: ${formatRiskSource(survivalDca.risk_source)}`}
                  descriptionTitle={riskSourceTooltip(survivalDca.risk_source)}
                  xLabel="Threshold probability"
                  yLabel="Net benefit"
                  yDomain={survivalY?.domain}
                  clipNote={
                    survivalY?.clipped
                      ? `Y-axis clipped at ${formatDecimal(survivalY.minClip, 2)} (raw min ${formatDecimal(survivalY.minRaw, 2)})`
                      : undefined
                  }
                  horizontalZero
                  series={[
                    {
                      id: "surv-model",
                      label: "Model",
                      x: survivalDca.thresholds,
                      y: survivalDca.net_benefit_model,
                      color: "var(--chart-1)",
                    },
                    {
                      id: "surv-all",
                      label: "Treat All",
                      x: survivalDca.thresholds,
                      y: survivalDca.net_benefit_all,
                      color: "var(--chart-2)",
                      dashArray: "6 3",
                    },
                    {
                      id: "surv-none",
                      label: "Treat None",
                      x: survivalDca.thresholds,
                      y: survivalDca.net_benefit_none,
                      color: "var(--chart-ref)",
                      dashArray: "2 3",
                    },
                  ]}
                />
                <LineCurveChart
                  title="Survival Net Interventions Avoided per 100"
                  xLabel="Threshold probability"
                  yLabel="Avoided per 100"
                  horizontalZero
                  series={[
                    {
                      id: "surv-avoided",
                      label: "Net avoided / 100",
                      x: survivalDca.thresholds,
                      y: survivalDca.net_interventions_avoided_per_100,
                      color: "var(--chart-2)",
                    },
                  ]}
                />
              </div>
              {survivalDca.findings.length > 0 ? (
                <FindingsBannerList findings={survivalDca.findings} compact />
              ) : null}
            </>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
