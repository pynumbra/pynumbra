import { useEffect, useMemo, useState } from "react";
import {
  CHART_COLORS,
  CHART_DASH_PATTERNS,
  StepCurveChart,
  type StepCurveSeries,
} from "@/components/charts";
import { FindingsBannerList } from "@/components/FindingsBannerList";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Select } from "@/components/ui/input";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { formatCount, formatDecimal, formatPercent } from "@/lib/format";
import type { AnalyticsPayload, FindingItem, KmAtRiskSummaryRow } from "@/lib/types";

export interface SurvivalTabProps {
  analytics: AnalyticsPayload | null;
  findings: FindingItem[];
}

export function SurvivalTab({ analytics, findings }: SurvivalTabProps) {
  const endpointKeys = useMemo(
    () => (analytics?.survival_endpoints ? Object.keys(analytics.survival_endpoints) : []),
    [analytics],
  );
  const [selectedEndpoint, setSelectedEndpoint] = useState<string>(endpointKeys[0] ?? "");
  useEffect(() => {
    if (endpointKeys.length > 0 && !endpointKeys.includes(selectedEndpoint)) {
      setSelectedEndpoint(endpointKeys[0] ?? "");
    }
  }, [endpointKeys, selectedEndpoint]);

  const activeEndpoint =
    selectedEndpoint && analytics?.survival_endpoints?.[selectedEndpoint]
      ? analytics.survival_endpoints[selectedEndpoint]
      : null;

  const activeKm = activeEndpoint?.kaplan_meier ?? analytics?.kaplan_meier ?? null;
  const activeAtRisk: KmAtRiskSummaryRow[] = activeEndpoint
    ? (activeEndpoint.kaplan_meier_at_risk_summary ?? [])
    : (analytics?.kaplan_meier_at_risk_summary ?? []);
  const activeStratifiedMap = activeEndpoint
    ? (activeEndpoint.stratified_km ?? {})
    : (analytics?.stratified_km ?? {});
  const stratKeys = useMemo(() => Object.keys(activeStratifiedMap).sort(), [activeStratifiedMap]);
  const [selectedStratKey, setSelectedStratKey] = useState<string>(stratKeys[0] ?? "");
  useEffect(() => {
    if (stratKeys.length > 0 && !stratKeys.includes(selectedStratKey)) {
      setSelectedStratKey(stratKeys[0] ?? "");
    }
  }, [stratKeys, selectedStratKey]);

  const activeStrat =
    selectedStratKey && activeStratifiedMap[selectedStratKey]
      ? activeStratifiedMap[selectedStratKey]
      : null;

  const survivalMetrics = analytics?.survival ?? null;
  const competing = analytics?.competing_risks ?? null;
  const survivalSkips = findings.filter(
    (f) =>
      f.code.includes("skipped") &&
      (f.code.includes("survival") || f.code.includes("km") || f.code.includes("competing")),
  );

  const kmSeries: StepCurveSeries[] = activeKm
    ? [
        {
          id: "km-primary",
          label: activeEndpoint ? activeEndpoint.label : "Kaplan–Meier",
          times: activeKm.times,
          values: activeKm.survival,
          ciLow: activeKm.ci_low,
          ciHigh: activeKm.ci_high,
          censoredTimes: activeKm.censored_times,
          censoredValues: activeKm.censored_survival,
          color: "var(--chart-1)",
        },
      ]
    : [];

  const atRiskEventSum = activeAtRisk.reduce((acc, row) => acc + row.n_events, 0);
  const atRiskCensoredSum = activeAtRisk.reduce((acc, row) => acc + row.n_censored, 0);
  const hasBinnedAtRisk = activeAtRisk.some((row) => row.is_binned);

  const stratSeries: StepCurveSeries[] = activeStrat
    ? activeStrat.groups.map((grp, idx) => ({
        id: grp.label,
        label: `${grp.label} (n=${grp.n})`,
        times: grp.curve.times,
        values: grp.curve.survival,
        censoredTimes: grp.curve.censored_times,
        censoredValues: grp.curve.censored_survival,
        color: CHART_COLORS[idx % CHART_COLORS.length],
        dashArray: CHART_DASH_PATTERNS[idx % CHART_DASH_PATTERNS.length],
      }))
    : [];

  const competingSeries: StepCurveSeries[] = competing
    ? [
        {
          id: "aj-cif",
          label: "Aalen–Johansen CIF",
          times: competing.event_times,
          values: competing.aalen_johansen_cif,
          color: "var(--chart-1)",
        },
        {
          id: "naive-km",
          label: "Naive 1 − KM (overestimates under competing risk)",
          times: competing.event_times,
          values: competing.naive_one_minus_km,
          color: "var(--chart-2)",
          dashArray: "6 3",
        },
      ]
    : [];

  return (
    <div className="space-y-4">
      {!activeKm && !survivalMetrics && !competing ? (
        <Card>
          <CardHeader>
            <CardTitle>Survival &amp; Kaplan–Meier</CardTitle>
            <Badge variant="neutral">Unavailable</Badge>
          </CardHeader>
          <CardContent className="space-y-3">
            <p className="text-xs text-[var(--text-secondary)]">
              No survival or Kaplan–Meier payload is loaded in this session. Load a cohort with
              time-to-event columns (<code>time_col</code> and <code>event_col</code>) or a
              cBioPortal JSON study.
            </p>
            <FindingsBannerList findings={survivalSkips} />
          </CardContent>
        </Card>
      ) : null}

      {activeKm ? (
        <Card>
          <CardHeader className="flex-wrap">
            <div className="flex flex-wrap items-center gap-2">
              <CardTitle>Kaplan–Meier Survival Curve</CardTitle>
              <Badge variant="neutral" className="tabular-nums">
                n={formatCount(activeKm.n_samples)}
              </Badge>
              <Badge variant="neutral" className="tabular-nums">
                Events: {formatCount(activeKm.n_events)}
              </Badge>
              <Badge variant="neutral" className="tabular-nums">
                Censored: {formatCount(activeKm.n_censored)}
              </Badge>
              <Badge variant="neutral" className="tabular-nums">
                {Math.round(activeKm.ci_level * 100)}% Greenwood CI
              </Badge>
            </div>
            {endpointKeys.length > 0 ? (
              <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Survival endpoint switcher">
                {endpointKeys.map((key) => {
                  const ep = analytics?.survival_endpoints?.[key];
                  const active = key === selectedEndpoint;
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setSelectedEndpoint(key)}
                      aria-pressed={active}
                      className={`rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                        active
                          ? "border-[var(--accent)] bg-[var(--accent-muted)] text-[var(--accent-text)]"
                          : "border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {ep?.label ?? key}
                    </button>
                  );
                })}
              </div>
            ) : null}
          </CardHeader>
          <CardContent className="space-y-4">
            <StepCurveChart
              title={activeEndpoint ? `${activeEndpoint.label} — Kaplan–Meier` : "Kaplan–Meier Estimate"}
              description={`Median survival: ${
                activeKm.median_survival != null
                  ? `${formatDecimal(activeKm.median_survival, 2)} ${activeKm.time_unit}`
                  : "Not reached"
              }`}
              xLabel={`Time (${activeKm.time_unit})`}
              yLabel="Survival probability"
              series={kmSeries}
              horizontalRef={{ value: 0.5, label: "Median (0.5)" }}
              verticalRef={
                activeKm.median_survival != null
                  ? {
                      value: activeKm.median_survival,
                      label: `Median ${formatDecimal(activeKm.median_survival, 1)}`,
                    }
                  : undefined
              }
            />

            {activeAtRisk.length > 0 ? (
              <div className="space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    Number at Risk ({hasBinnedAtRisk ? "Non-truncating binned intervals" : "Exact timepoints"})
                  </h4>
                  <div className="flex flex-wrap gap-1.5">
                    <Badge
                      variant={atRiskEventSum === activeKm.n_events ? "pass" : "warning"}
                      className="tabular-nums"
                    >
                      Events sum: {formatCount(atRiskEventSum)} / {formatCount(activeKm.n_events)}
                    </Badge>
                    <Badge
                      variant={atRiskCensoredSum === activeKm.n_censored ? "pass" : "warning"}
                      className="tabular-nums"
                    >
                      Censored sum: {formatCount(atRiskCensoredSum)} / {formatCount(activeKm.n_censored)}
                    </Badge>
                  </div>
                </div>
                <div className="overflow-x-auto rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/40">
                  <table
                    aria-label="Kaplan-Meier at-risk summary"
                    className="w-full border-collapse text-[11px] tabular-nums"
                  >
                    <thead className="border-b border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[10px] font-semibold text-[var(--text-muted)]">
                      <tr>
                        <th className="sticky left-0 z-10 bg-[var(--bg-elevated)] px-3 py-1.5 text-left uppercase tracking-wider whitespace-nowrap">
                          {hasBinnedAtRisk ? `Interval (${activeKm.time_unit})` : `Time (${activeKm.time_unit})`}
                        </th>
                        {activeAtRisk.map((row, idx) => (
                          <th
                            key={`hdr-${row.time}-${row.time_end}-${idx}`}
                            className="px-2.5 py-1.5 text-right font-mono whitespace-nowrap"
                          >
                            {row.is_binned && row.time_end !== row.time
                              ? `${formatDecimal(row.time, 1)}–${formatDecimal(row.time_end, 1)}`
                              : formatDecimal(row.time, 1)}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)]">
                      <tr>
                        <th
                          scope="row"
                          className="sticky left-0 z-10 bg-[var(--bg-surface)] px-3 py-1.5 text-left font-medium text-[var(--text-secondary)] whitespace-nowrap"
                        >
                          At risk
                        </th>
                        {activeAtRisk.map((row, idx) => (
                          <td
                            key={`ar-${idx}`}
                            className="px-2.5 py-1.5 text-right font-mono text-[var(--text-primary)]"
                          >
                            {formatCount(row.n_at_risk)}
                          </td>
                        ))}
                      </tr>
                      <tr>
                        <th
                          scope="row"
                          className="sticky left-0 z-10 bg-[var(--bg-surface)] px-3 py-1.5 text-left font-medium text-[var(--text-secondary)] whitespace-nowrap"
                        >
                          Events
                        </th>
                        {activeAtRisk.map((row, idx) => (
                          <td
                            key={`ev-${idx}`}
                            className="px-2.5 py-1.5 text-right font-mono text-[var(--text-primary)]"
                          >
                            {formatCount(row.n_events)}
                          </td>
                        ))}
                      </tr>
                      <tr>
                        <th
                          scope="row"
                          className="sticky left-0 z-10 bg-[var(--bg-surface)] px-3 py-1.5 text-left font-medium text-[var(--text-secondary)] whitespace-nowrap"
                        >
                          Censored
                        </th>
                        {activeAtRisk.map((row, idx) => (
                          <td
                            key={`cs-${idx}`}
                            className="px-2.5 py-1.5 text-right font-mono text-[var(--text-primary)]"
                          >
                            {formatCount(row.n_censored)}
                          </td>
                        ))}
                      </tr>
                    </tbody>
                  </table>
                </div>
              </div>
            ) : null}

            {activeKm.findings.length > 0 ? (
              <FindingsBannerList findings={activeKm.findings} compact />
            ) : null}
          </CardContent>
        </Card>
      ) : null}

      {/* Stratified KM */}
      {stratKeys.length > 0 && activeStrat ? (
        <Card>
          <CardHeader className="flex-wrap">
            <div className="flex flex-wrap items-center gap-2">
              <CardTitle>Stratified Kaplan–Meier</CardTitle>
              <Badge variant="neutral" className="tabular-nums">
                {formatCount(activeStrat.n_groups)} strata
              </Badge>
              {activeStrat.n_missing_excluded > 0 ? (
                <Badge variant="warning" className="tabular-nums">
                  {formatCount(activeStrat.n_missing_excluded)} excluded (missing)
                </Badge>
              ) : null}
            </div>
            <div className="w-56">
              <Select
                aria-label="Stratification variable"
                value={selectedStratKey}
                onChange={(e) => setSelectedStratKey(e.target.value)}
              >
                {stratKeys.map((k) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
              </Select>
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 px-3 py-2 text-[11px] text-[var(--text-secondary)]">
              <span>{activeStrat.missing_note}</span>
              <Badge variant="neutral">Confidence bands and log-rank test not computed</Badge>
            </div>
            <StepCurveChart
              title={`Stratified KM by ${selectedStratKey}`}
              xLabel={`Time (${activeStrat.time_unit})`}
              yLabel="Survival probability"
              series={stratSeries}
              horizontalRef={{ value: 0.5, label: "Median (0.5)" }}
            />
            <div className="max-w-xl">
              <Table aria-label="Stratified KM group summary">
                <TableHeader>
                  <TableRow>
                    <TableHead>Group</TableHead>
                    <TableHead className="text-right">N</TableHead>
                    <TableHead className="text-right">Events</TableHead>
                    <TableHead className="text-right">Median ({activeStrat.time_unit})</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {activeStrat.groups.map((grp) => (
                    <TableRow key={grp.label}>
                      <TableCell className="font-medium">{grp.label}</TableCell>
                      <TableCell className="text-right tabular-nums">{formatCount(grp.n)}</TableCell>
                      <TableCell className="text-right tabular-nums">
                        {formatCount(grp.n_events)}
                      </TableCell>
                      <TableCell className="text-right tabular-nums font-mono text-[11px]">
                        {grp.median_survival != null
                          ? formatDecimal(grp.median_survival, 2)
                          : "Not reached"}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          </CardContent>
        </Card>
      ) : null}

      {/* Harrell C-index & IPCW Brier */}
      {survivalMetrics ? (
        <Card>
          <CardHeader>
            <CardTitle>Survival Discrimination &amp; IPCW Brier</CardTitle>
            <Badge variant="neutral" className="tabular-nums">
              {formatCount(survivalMetrics.n_comparable_pairs)} comparable pairs
            </Badge>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2.5">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Harrell&apos;s C-index
                </p>
                <p className="mt-1 font-mono text-base font-semibold tabular-nums">
                  {formatDecimal(survivalMetrics.c_index, 3)}
                </p>
              </div>
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2.5">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Censoring Fraction
                </p>
                <p className="mt-1 font-mono text-base font-semibold tabular-nums">
                  {formatPercent(survivalMetrics.censoring_fraction)}
                </p>
              </div>
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2.5">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Samples
                </p>
                <p className="mt-1 font-mono text-base font-semibold tabular-nums">
                  {formatCount(survivalMetrics.n_samples)}
                </p>
              </div>
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2.5">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Events
                </p>
                <p className="mt-1 font-mono text-base font-semibold tabular-nums">
                  {formatCount(survivalMetrics.n_events)}
                </p>
              </div>
            </div>

            {Object.keys(survivalMetrics.ipcw_brier_by_horizon).length > 0 ? (
              <div className="max-w-xl">
                <Table aria-label="IPCW Brier scores by horizon">
                  <TableHeader>
                    <TableRow>
                      <TableHead>Horizon</TableHead>
                      <TableHead className="text-right">IPCW Brier Score</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {Object.entries(survivalMetrics.ipcw_brier_by_horizon).map(([h, val]) => (
                      <TableRow key={h}>
                        <TableCell className="font-mono text-[11px] tabular-nums">{h}</TableCell>
                        <TableCell className="text-right font-mono text-[11px] tabular-nums">
                          {formatDecimal(val, 4)}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
            ) : null}

            {survivalMetrics.findings.length > 0 ? (
              <FindingsBannerList findings={survivalMetrics.findings} compact />
            ) : null}
          </CardContent>
        </Card>
      ) : null}

      {/* Competing Risks */}
      {competing ? (
        <Card>
          <CardHeader>
            <CardTitle>Competing Risks — Aalen–Johansen CIF vs. Naive 1 − KM</CardTitle>
            <div className="flex flex-wrap gap-1.5">
              <Badge variant="neutral" className="tabular-nums">
                Target event: {competing.target_event}
              </Badge>
              <Badge variant="neutral" className="tabular-nums">
                Target: {formatCount(competing.n_target_events)}
              </Badge>
              <Badge variant="neutral" className="tabular-nums">
                Competing: {formatCount(competing.n_competing_events)}
              </Badge>
              <Badge variant="neutral" className="tabular-nums">
                Censored: {formatCount(competing.n_censored)}
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-4">
            <StepCurveChart
              title="Cumulative Incidence Function (CIF)"
              description={`Cause-specific C-index: ${formatDecimal(competing.cause_specific_c_index, 3)}`}
              xLabel={`Time (${activeKm?.time_unit ?? "units"})`}
              yLabel="Cumulative incidence"
              series={competingSeries}
            />
            {Object.keys(competing.cif_by_horizon).length > 0 ? (
              <div className="max-w-xl">
                <Table aria-label="CIF by horizon">
                  <TableHeader>
                    <TableRow>
                      <TableHead>Horizon</TableHead>
                      <TableHead className="text-right">Aalen–Johansen CIF</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {Object.entries(competing.cif_by_horizon).map(([h, val]) => (
                      <TableRow key={h}>
                        <TableCell className="font-mono text-[11px] tabular-nums">{h}</TableCell>
                        <TableCell className="text-right font-mono text-[11px] tabular-nums">
                          {formatDecimal(val, 4)}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
            ) : null}
            {competing.findings.length > 0 ? (
              <FindingsBannerList findings={competing.findings} compact />
            ) : null}
          </CardContent>
        </Card>
      ) : null}
    </div>
  );
}
