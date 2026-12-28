import { CalibrationPlot, type CalibrationSeries } from "@/components/charts";
import { FindingsBannerList } from "@/components/FindingsBannerList";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import {
  formatCount,
  formatDecimal,
  formatHorizonSource,
  formatInterval,
  formatPercent,
  horizonSourceTooltip,
  predictedSurvivalSourceTooltip,
} from "@/lib/format";
import type { AnalyticsPayload, FindingItem, TabularPayload } from "@/lib/types";

export interface MultiSiteTabProps {
  analytics: AnalyticsPayload | null;
  tabular: TabularPayload | null;
  findings: FindingItem[];
}

export function MultiSiteTab({ analytics, tabular, findings }: MultiSiteTabProps) {
  const siteSurvival = analytics?.site_survival ?? null;
  const recal = analytics?.survival_recalibration ?? null;
  const extVal = analytics?.external_validation ?? null;

  const horizonTime =
    siteSurvival?.horizon_time ?? recal?.horizon_time ?? tabular?.survival_horizon ?? null;
  const horizonSource =
    siteSurvival?.horizon_source ?? recal?.horizon_source ?? tabular?.horizon_source ?? null;
  const timeUnit = tabular?.time_unit ?? analytics?.kaplan_meier?.time_unit ?? "units";

  const multiSiteSkips = findings.filter(
    (f) =>
      f.code.includes("skipped") &&
      (f.code.includes("site_survival") || f.code.includes("survival_recalibration")),
  );

  const calSeries: CalibrationSeries[] = [];
  if (recal?.recalibrated_calibration) {
    calSeries.push({
      id: "recal-oof",
      label: "LSO Recalibrated (OOF)",
      points: recal.recalibrated_calibration.bins.map((b) => ({
        predicted: b.mean_predicted_event_probability,
        observed: b.km_observed_event_probability,
        count: b.n_samples,
      })),
      color: "var(--chart-2)",
    });
  }
  if (recal?.raw_calibration) {
    calSeries.push({
      id: "raw-cal",
      label: "Raw (1 − score)",
      points: recal.raw_calibration.bins.map((b) => ({
        predicted: b.mean_predicted_event_probability,
        observed: b.km_observed_event_probability,
        count: b.n_samples,
      })),
      color: "var(--chart-3)",
      dashed: true,
    });
  }

  return (
    <div className="space-y-4">
      {/* Horizon metadata header */}
      <div className="flex flex-wrap items-center gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-2.5 text-xs">
        <span className="font-medium text-[var(--text-secondary)]">Evaluation Horizon:</span>
        <span className="font-mono font-semibold tabular-nums text-[var(--text-primary)]">
          {horizonTime != null ? `${formatDecimal(horizonTime, 2)} ${timeUnit}` : "—"}
        </span>
        <Badge
          variant="neutral"
          className="font-mono"
          title={horizonSourceTooltip(horizonSource)}
        >
          {formatHorizonSource(horizonSource)}
        </Badge>
        {siteSurvival?.predicted_survival_source ? (
          <Badge
            variant="neutral"
            className="font-mono"
            title={predictedSurvivalSourceTooltip(siteSurvival.predicted_survival_source)}
          >
            {siteSurvival.predicted_survival_source}
          </Badge>
        ) : null}
      </div>

      {!siteSurvival && !recal && !extVal ? (
        <Card>
          <CardHeader>
            <CardTitle>Multi-Site Survival &amp; Recalibration</CardTitle>
            <Badge variant="neutral">Unavailable</Badge>
          </CardHeader>
          <CardContent className="space-y-3">
            <p className="text-xs text-[var(--text-secondary)]">
              No multi-site survival, LSO recalibration, or external validation results are present
              in this session.
            </p>
            <FindingsBannerList findings={multiSiteSkips} />
          </CardContent>
        </Card>
      ) : null}

      {/* Site Survival */}
      {siteSurvival ? (
        <Card>
          <CardHeader>
            <CardTitle>Multi-Site Survival Evaluation</CardTitle>
            <div className="flex flex-wrap gap-1.5">
              <Badge variant="neutral" className="tabular-nums">
                {formatCount(siteSurvival.n_sites)} sites
              </Badge>
              <Badge variant="neutral" className="tabular-nums">
                n={formatCount(siteSurvival.n_samples)}
              </Badge>
              <Badge variant="neutral" className="tabular-nums">
                Events: {formatCount(siteSurvival.n_events)} ({formatPercent(siteSurvival.event_rate)})
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2.5">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Pooled C-index
                </p>
                <p className="mt-1 font-mono text-sm font-semibold tabular-nums">
                  {formatDecimal(siteSurvival.pooled_c_index, 3)}
                </p>
                <p className="text-[10px] font-mono tabular-nums text-[var(--text-secondary)]">
                  CI {formatInterval(siteSurvival.pooled_c_index_ci_low, siteSurvival.pooled_c_index_ci_high, 3)}
                </p>
              </div>
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2.5">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Weighted Within-Site C
                </p>
                <p className="mt-1 font-mono text-sm font-semibold tabular-nums">
                  {formatDecimal(siteSurvival.weighted_within_site_c_index, 3)}
                </p>
                <p className="text-[10px] text-[var(--text-secondary)] tabular-nums">
                  Worst site: {formatDecimal(siteSurvival.worst_site_c_index, 3)}
                </p>
              </div>
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2.5">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Simpson Gap (Pooled − Within)
                </p>
                <p className="mt-1 font-mono text-sm font-semibold tabular-nums">
                  {formatDecimal(siteSurvival.pooled_vs_within_site_gap, 3)}
                </p>
                <p className="text-[10px] text-[var(--text-secondary)] tabular-nums">
                  Event-rate spread: {formatPercent(siteSurvival.event_rate_spread)}
                </p>
              </div>
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2.5">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Pooled IPCW Metrics
                </p>
                <p className="mt-1 font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
                  AUROC: {formatDecimal(siteSurvival.pooled_ipcw_auroc, 3)}
                </p>
                <p className="font-mono text-[11px] tabular-nums text-[var(--text-secondary)]">
                  Brier: {formatDecimal(siteSurvival.pooled_ipcw_brier_score, 3)} · O:E:{" "}
                  {formatDecimal(siteSurvival.pooled_oe_ratio, 3)}
                </p>
              </div>
            </div>

            <Table aria-label="Per-site survival metrics">
              <TableHeader>
                <TableRow>
                  <TableHead>Site</TableHead>
                  <TableHead className="text-right">N</TableHead>
                  <TableHead className="text-right">Events</TableHead>
                  <TableHead className="text-right">Event Rate</TableHead>
                  <TableHead className="text-right">C-index</TableHead>
                  <TableHead className="text-right">Bootstrap CI</TableHead>
                  <TableHead className="text-right">IPCW AUROC</TableHead>
                  <TableHead className="text-right">IPCW Brier</TableHead>
                  <TableHead className="text-right">O:E</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {siteSurvival.site_summaries.map((s) => (
                  <TableRow key={s.site_id}>
                    <TableCell className="font-mono text-[11px] font-medium">{s.site_id}</TableCell>
                    <TableCell className="text-right tabular-nums">{formatCount(s.n_samples)}</TableCell>
                    <TableCell className="text-right tabular-nums">{formatCount(s.n_events)}</TableCell>
                    <TableCell className="text-right tabular-nums">{formatPercent(s.event_rate)}</TableCell>
                    <TableCell className="text-right font-mono text-[11px] tabular-nums">
                      {formatDecimal(s.c_index, 3)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-[11px] tabular-nums">
                      {formatInterval(s.c_index_ci_low, s.c_index_ci_high, 3)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-[11px] tabular-nums">
                      {formatDecimal(s.ipcw_auroc, 3)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-[11px] tabular-nums">
                      {formatDecimal(s.ipcw_brier_score, 4)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-[11px] tabular-nums">
                      {formatDecimal(s.oe_ratio, 3)}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>

            {siteSurvival.findings.length > 0 ? (
              <FindingsBannerList findings={siteSurvival.findings} compact />
            ) : null}
          </CardContent>
        </Card>
      ) : null}

      {/* LSO Survival Recalibration */}
      {recal ? (
        <Card>
          <CardHeader>
            <CardTitle>Leave-Site-Out (LSO) Survival Recalibration</CardTitle>
            <div className="flex flex-wrap gap-1.5">
              <Badge variant="neutral" className="font-mono">
                {recal.evaluation_mode}
              </Badge>
              <Badge variant="neutral" className="font-mono">
                {recal.method}
              </Badge>
              <Badge variant="neutral" className="tabular-nums">
                {formatCount(recal.n_sites)} folds
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-4">
            {recal.raw_calibration === null ? (
              <div
                role="note"
                className="rounded-md border border-[var(--sem-info-border)] bg-[var(--sem-info-bg)] px-3 py-2 text-[11px] text-[var(--sem-info-text)]"
              >
                Raw horizon calibration is unavailable (<code>raw_calibration: null</code>) because
                raw scores lie outside <code>[0, 1]</code> and are not directly interpretable as
                event probabilities. Only out-of-sample LSO recalibrated predictions are plotted.
              </div>
            ) : null}

            <CalibrationPlot
              title={`Pooled Horizon Calibration (t = ${formatDecimal(recal.horizon_time, 2)} ${timeUnit})`}
              description="Observed KM event probability vs. mean predicted event probability"
              xLabel="Mean predicted event probability"
              yLabel="KM observed event probability"
              series={calSeries}
            />

            <Table aria-label="LSO recalibration folds">
              <TableHeader>
                <TableRow>
                  <TableHead>Fold</TableHead>
                  <TableHead>Held-Out Site</TableHead>
                  <TableHead className="text-right">Train / Test</TableHead>
                  <TableHead className="text-right">Slope / Intercept</TableHead>
                  <TableHead>Converged</TableHead>
                  <TableHead className="text-right">Recal O:E</TableHead>
                  <TableHead className="text-right">Recal Brier</TableHead>
                  <TableHead className="text-right">Raw O:E</TableHead>
                  <TableHead className="text-right">Raw Brier</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {recal.folds.map((fold) => (
                  <TableRow key={fold.fold_id}>
                    <TableCell className="font-mono text-[11px] font-medium">
                      {fold.fold_id}
                    </TableCell>
                    <TableCell className="font-mono text-[11px]">{fold.held_out_site}</TableCell>
                    <TableCell className="text-right tabular-nums">
                      {formatCount(fold.n_train)} / {formatCount(fold.n_test)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-[11px] tabular-nums">
                      {formatDecimal(fold.recalibrator.slope, 3)} /{" "}
                      {formatDecimal(fold.recalibrator.intercept, 3)}
                    </TableCell>
                    <TableCell>
                      <Badge variant={fold.recalibrator.converged ? "pass" : "warning"}>
                        {fold.recalibrator.converged ? "Yes" : "No"}
                      </Badge>
                    </TableCell>
                    <TableCell className="text-right font-mono text-[11px] tabular-nums">
                      {formatDecimal(fold.calibration.oe_ratio, 3)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-[11px] tabular-nums">
                      {formatDecimal(fold.calibration.ipcw_brier_score, 4)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-[11px] tabular-nums">
                      {fold.raw_calibration ? formatDecimal(fold.raw_calibration.oe_ratio, 3) : "—"}
                    </TableCell>
                    <TableCell className="text-right font-mono text-[11px] tabular-nums">
                      {fold.raw_calibration
                        ? formatDecimal(fold.raw_calibration.ipcw_brier_score, 4)
                        : "—"}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>

            {recal.findings.length > 0 ? (
              <FindingsBannerList findings={recal.findings} compact />
            ) : null}
          </CardContent>
        </Card>
      ) : null}

      {/* External Validation Comparisons */}
      {extVal ? (
        <Card>
          <CardHeader>
            <CardTitle>External Validation Comparisons</CardTitle>
            <Badge variant="neutral" className="font-mono">
              Ref: {extVal.reference_site_name}
            </Badge>
          </CardHeader>
          <CardContent className="space-y-4">
            {Object.keys(extVal.comparisons).length === 0 ? (
              <p className="text-xs text-[var(--text-secondary)]">
                No external site comparisons recorded.
              </p>
            ) : (
              <Table aria-label="External validation site comparisons">
                <TableHeader>
                  <TableRow>
                    <TableHead>Site</TableHead>
                    <TableHead>Metric</TableHead>
                    <TableHead className="text-right">Ref Mean</TableHead>
                    <TableHead className="text-right">Ext Mean</TableHead>
                    <TableHead className="text-right">Delta (CI)</TableHead>
                    <TableHead>Status</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {Object.entries(extVal.comparisons)
                    .sort(([a], [b]) => a.localeCompare(b))
                    .flatMap(([site, mmap]) =>
                      Object.entries(mmap)
                        .sort(([a], [b]) => a.localeCompare(b))
                        .map(([metricKey, cmp]) => (
                          <TableRow key={`${site}-${metricKey}`}>
                            <TableCell className="font-mono text-[11px] font-medium">
                              {cmp.site_name}
                            </TableCell>
                            <TableCell className="font-mono text-[11px]">{cmp.metric_name}</TableCell>
                            <TableCell className="text-right font-mono text-[11px] tabular-nums">
                              {formatDecimal(cmp.reference_mean, 3)}
                            </TableCell>
                            <TableCell className="text-right font-mono text-[11px] tabular-nums">
                              {formatDecimal(cmp.external_mean, 3)}
                            </TableCell>
                            <TableCell className="text-right font-mono text-[11px] tabular-nums">
                              {formatDecimal(cmp.delta_mean, 3)}{" "}
                              {formatInterval(cmp.delta_ci_low, cmp.delta_ci_high, 3)}
                            </TableCell>
                            <TableCell>
                              <Badge variant={cmp.degradation_detected ? "error" : "pass"}>
                                {cmp.degradation_detected ? "Degradation" : "Stable"}
                              </Badge>
                            </TableCell>
                          </TableRow>
                        )),
                    )}
                </TableBody>
              </Table>
            )}
            {extVal.findings.length > 0 ? (
              <FindingsBannerList findings={extVal.findings} compact />
            ) : null}
          </CardContent>
        </Card>
      ) : null}
    </div>
  );
}
