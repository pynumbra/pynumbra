import {
  CalibrationPlot,
  CHART_COLORS,
  CHART_DASH_PATTERNS,
  LineCurveChart,
  type LineCurveSeries,
} from "@/components/charts";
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
import { formatCount, formatDecimal, formatInterval, formatPercent } from "@/lib/format";
import type { AnalyticsPayload } from "@/lib/types";

export interface ClassificationDoseTabProps {
  analytics: AnalyticsPayload | null;
}

function getCalibrationBadge(
  calibration: NonNullable<AnalyticsPayload["calibration"]>,
  probabilitiesCalibrated: boolean | undefined,
): { variant: "neutral" | "warning"; label: string } {
  const hasSeriousFinding = calibration.findings.some(
    (f) => f.severity === "warning" || f.severity === "error" || f.severity === "critical",
  );
  if (!calibration.converged) {
    return { variant: "warning", label: "Non-converged" };
  }
  if (hasSeriousFinding) {
    return { variant: "warning", label: "Miscalibrated / Review" };
  }
  if (probabilitiesCalibrated === true) {
    return { variant: "neutral", label: "Caller-flagged calibrated" };
  }
  return { variant: "neutral", label: "Unverified" };
}

export function ClassificationDoseTab({ analytics }: ClassificationDoseTabProps) {
  const cls = analytics?.classification ?? null;
  const clsCurves = analytics?.classification_curves ?? null;
  const clsCi = analytics?.classification_ci ?? null;
  const cal = analytics?.calibration ?? null;
  const rc = analytics?.risk_coverage ?? null;
  const dvhMap = analytics?.dvh_curves ?? {};
  const dvhKeys = Object.keys(dvhMap).sort();
  const dvhRefRoi = analytics?.dvh_reference_roi ?? null;
  const doseEval = analytics?.dose_evaluation ?? null;

  const dvhSeries: LineCurveSeries[] = dvhKeys
    .reduce<LineCurveSeries[]>((acc, key, idx) => {
      const d = dvhMap[key];
      if (!d || !Array.isArray(d.curve_dose_gy) || !Array.isArray(d.curve_volume_pct)) {
        return acc;
      }
      acc.push({
        id: key,
        label: key,
        x: d.curve_dose_gy,
        y: d.curve_volume_pct,
        color: CHART_COLORS[idx % CHART_COLORS.length],
        dashArray: CHART_DASH_PATTERNS[idx % CHART_DASH_PATTERNS.length],
      });
      return acc;
    }, []);

  const refDvh = dvhRefRoi ? dvhMap[dvhRefRoi] : undefined;
  const calBadge = cal ? getCalibrationBadge(cal, cls?.probabilities_calibrated) : null;

  const hasAnySection = Boolean(cls || clsCurves || cal || rc || dvhKeys.length > 0 || doseEval);

  return (
    <div className="space-y-4">
      {!hasAnySection ? (
        <Card>
          <CardContent className="p-6 text-xs text-[var(--text-secondary)]">
            No classification, calibration, risk–coverage, DVH, or dose evaluation payloads are
            loaded in this session.
          </CardContent>
        </Card>
      ) : null}

      {/* Classification Metrics & Curves */}
      {cls ? (
        <Card>
          <CardHeader className="flex-wrap">
            <div className="flex flex-wrap items-center gap-2">
              <CardTitle>Classification Metrics</CardTitle>
              <Badge variant="neutral" className="tabular-nums">
                Threshold: {formatDecimal(cls.threshold, 3)}
              </Badge>
              <Badge variant="neutral" className="tabular-nums">
                Prevalence: {formatPercent(cls.prevalence)}
              </Badge>
              <Badge variant={cls.probabilities_calibrated ? "neutral" : "warning"}>
                {cls.probabilities_calibrated ? "Calibrated flag: true" : "Probabilities unverified"}
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {[
                {
                  label: "AUROC",
                  value: formatDecimal(cls.auroc, 3),
                  sub: clsCi
                    ? `CI ${formatInterval(clsCi.auroc_ci_low, clsCi.auroc_ci_high, 3)}`
                    : undefined,
                },
                {
                  label: "AUPRC",
                  value: formatDecimal(cls.auprc, 3),
                  sub: clsCi
                    ? `CI ${formatInterval(clsCi.auprc_ci_low, clsCi.auprc_ci_high, 3)}`
                    : undefined,
                },
                { label: "Sensitivity", value: formatDecimal(cls.sensitivity, 3) },
                { label: "Specificity", value: formatDecimal(cls.specificity, 3) },
                { label: "PPV", value: formatDecimal(cls.ppv, 3) },
                { label: "NPV", value: formatDecimal(cls.npv, 3) },
                { label: "F1 Score", value: formatDecimal(cls.f1, 3) },
                { label: "Balanced Accuracy", value: formatDecimal(cls.balanced_accuracy, 3) },
              ].map((m) => (
                <div
                  key={m.label}
                  className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2"
                >
                  <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                    {m.label}
                  </p>
                  <p className="mt-0.5 font-mono text-sm font-semibold tabular-nums">{m.value}</p>
                  {m.sub ? (
                    <p className="font-mono text-[10px] tabular-nums text-[var(--text-secondary)]">
                      {m.sub}
                    </p>
                  ) : null}
                </div>
              ))}
            </div>

            <div className="max-w-lg">
              <h4 className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Confusion Matrix (n={formatCount(cls.n_samples)})
              </h4>
              <Table aria-label="Classification confusion matrix">
                <TableHeader>
                  <TableRow>
                    <TableHead>Actual \ Predicted</TableHead>
                    <TableHead className="text-right">Positive</TableHead>
                    <TableHead className="text-right">Negative</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  <TableRow>
                    <TableCell className="font-medium">Positive ({formatCount(cls.n_positive)})</TableCell>
                    <TableCell className="text-right font-mono tabular-nums">
                      TP: {formatCount(cls.confusion_matrix.tp)}
                    </TableCell>
                    <TableCell className="text-right font-mono tabular-nums">
                      FN: {formatCount(cls.confusion_matrix.fn)}
                    </TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="font-medium">Negative ({formatCount(cls.n_negative)})</TableCell>
                    <TableCell className="text-right font-mono tabular-nums">
                      FP: {formatCount(cls.confusion_matrix.fp)}
                    </TableCell>
                    <TableCell className="text-right font-mono tabular-nums">
                      TN: {formatCount(cls.confusion_matrix.tn)}
                    </TableCell>
                  </TableRow>
                </TableBody>
              </Table>
            </div>

            {clsCurves ? (
              <div className="grid gap-4 lg:grid-cols-2">
                <LineCurveChart
                  title="ROC Curve"
                  description={`AUROC = ${formatDecimal(clsCurves.auroc, 3)}`}
                  xLabel="False Positive Rate"
                  yLabel="True Positive Rate"
                  xDomain={[0, 1]}
                  yDomain={[0, 1]}
                  diagonalRef
                  diagonalRefLabel="Chance (y = x)"
                  series={[
                    {
                      id: "roc",
                      label: "ROC",
                      x: clsCurves.fpr,
                      y: clsCurves.tpr,
                      color: "var(--chart-1)",
                    },
                  ]}
                  markers={
                    clsCurves.operating_fpr != null && clsCurves.operating_tpr != null
                      ? [
                          {
                            x: clsCurves.operating_fpr,
                            y: clsCurves.operating_tpr,
                            label: `t=${formatDecimal(clsCurves.threshold, 2)}`,
                            color: "var(--chart-2)",
                          },
                        ]
                      : undefined
                  }
                />
                <LineCurveChart
                  title="Precision–Recall Curve"
                  description={`AUPRC = ${formatDecimal(clsCurves.auprc, 3)}`}
                  xLabel="Recall"
                  yLabel="Precision"
                  xDomain={[0, 1]}
                  yDomain={[0, 1]}
                  horizontalRef={{
                    value: clsCurves.prevalence,
                    label: `Prevalence (${formatPercent(clsCurves.prevalence)})`,
                    dashArray: "4 4",
                  }}
                  series={[
                    {
                      id: "pr",
                      label: "PR",
                      x: clsCurves.recall,
                      y: clsCurves.precision,
                      color: "var(--chart-4)",
                      stepMode: "pre",
                    },
                  ]}
                  markers={
                    clsCurves.operating_recall != null && clsCurves.operating_precision != null
                      ? [
                          {
                            x: clsCurves.operating_recall,
                            y: clsCurves.operating_precision,
                            label: `t=${formatDecimal(clsCurves.threshold, 2)}`,
                            color: "var(--chart-2)",
                          },
                        ]
                      : undefined
                  }
                />
              </div>
            ) : null}

            {cls.findings.length > 0 ? <FindingsBannerList findings={cls.findings} compact /> : null}
          </CardContent>
        </Card>
      ) : null}

      {/* Calibration Reliability Diagram & Risk-Coverage */}
      {cal || rc ? (
        <div className="grid gap-4 xl:grid-cols-2">
          {cal && calBadge ? (
            <Card>
              <CardHeader className="flex-wrap">
                <CardTitle>Calibration Reliability</CardTitle>
                <Badge variant={calBadge.variant}>{calBadge.label}</Badge>
              </CardHeader>
              <CardContent className="space-y-3">
                <div className="grid gap-2 sm:grid-cols-3 text-[11px] tabular-nums">
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-2.5 py-1.5">
                    <span className="text-[var(--text-muted)]">Brier: </span>
                    <span className="font-mono font-medium">{formatDecimal(cal.brier_score, 4)}</span>
                  </div>
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-2.5 py-1.5">
                    <span className="text-[var(--text-muted)]">ECE: </span>
                    <span className="font-mono font-medium">
                      {formatDecimal(cal.expected_calibration_error, 4)}
                    </span>
                  </div>
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-2.5 py-1.5">
                    <span className="text-[var(--text-muted)]">O:E: </span>
                    <span className="font-mono font-medium">{formatDecimal(cal.oe_ratio, 3)}</span>
                  </div>
                </div>
                <CalibrationPlot
                  title="Reliability Diagram"
                  description={`Slope: ${formatDecimal(cal.calibration_slope, 3)} · Intercept: ${formatDecimal(cal.calibration_intercept, 3)}`}
                  series={[
                    {
                      id: "bin-cal",
                      label: `Model (n=${cal.n_samples})`,
                      points: cal.bin_confidences.map((conf, idx) => ({
                        predicted: conf,
                        observed: cal.bin_accuracies[idx] ?? null,
                        count: cal.bin_counts[idx],
                      })),
                      color: "var(--chart-1)",
                    },
                  ]}
                />
                <p className="text-[11px] text-[var(--text-muted)]">
                  Backend <code>calibration_metrics</code> findings check O:E and slope bands
                  rather than ECE/MCE or sample size (<code>n</code>); inspect bin errors directly
                  before treating probabilities as calibrated.
                </p>
                {cal.findings.length > 0 ? <FindingsBannerList findings={cal.findings} compact /> : null}
              </CardContent>
            </Card>
          ) : null}

          {rc ? (
            <Card>
              <CardHeader>
                <CardTitle>Risk–Coverage Curve</CardTitle>
                <Badge variant="neutral" className="font-mono tabular-nums">
                  AURC: {formatDecimal(rc.aurc, 4)}
                </Badge>
              </CardHeader>
              <CardContent>
                <LineCurveChart
                  title="Selective Prediction Risk–Coverage"
                  description={`n = ${formatCount(rc.n_samples)}`}
                  xLabel="Coverage"
                  yLabel="Risk"
                  xDomain={[0, 1]}
                  series={[
                    {
                      id: "risk-coverage",
                      label: "Risk",
                      x: rc.coverages,
                      y: rc.risks,
                      color: "var(--chart-5)",
                    },
                  ]}
                />
              </CardContent>
            </Card>
          ) : null}
        </div>
      ) : null}

      {/* Cumulative DVH */}
      {dvhKeys.length > 0 ? (
        <Card>
          <CardHeader className="flex-wrap">
            <div className="flex flex-wrap items-center gap-2">
              <CardTitle>Cumulative Dose–Volume Histogram (DVH)</CardTitle>
              <Badge variant="neutral" className="tabular-nums">
                {formatCount(dvhKeys.length)} ROIs
              </Badge>
            </div>
            {dvhRefRoi && refDvh ? (
              <Badge variant="neutral" className="font-mono tabular-nums">
                Reference ROI: {dvhRefRoi} · D95 = {formatDecimal(refDvh.d95_gy, 2)} Gy
              </Badge>
            ) : (
              <Badge variant="neutral">No unambiguous reference ROI (D95 omitted)</Badge>
            )}
          </CardHeader>
          <CardContent className="space-y-4">
            <LineCurveChart
              title="Cumulative DVH"
              xLabel="Dose (Gy)"
              yLabel="Volume (%)"
              yDomain={[0, 100]}
              series={dvhSeries}
              verticalRef={
                dvhRefRoi && refDvh
                  ? {
                      value: refDvh.d95_gy,
                      label: `${dvhRefRoi} D95 (${formatDecimal(refDvh.d95_gy, 1)} Gy)`,
                    }
                  : undefined
              }
            />
            <Table aria-label="DVH summary metrics">
              <TableHeader>
                <TableRow>
                  <TableHead>ROI</TableHead>
                  <TableHead className="text-right">Vol (cc)</TableHead>
                  <TableHead className="text-right">D98 (Gy)</TableHead>
                  <TableHead className="text-right">D95 (Gy)</TableHead>
                  <TableHead className="text-right">D50 (Gy)</TableHead>
                  <TableHead className="text-right">D2 (Gy)</TableHead>
                  <TableHead className="text-right">Mean (Gy)</TableHead>
                  <TableHead className="text-right">Max (Gy)</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {dvhKeys.map((key) => {
                  const d = dvhMap[key];
                  if (!d) return null;
                  return (
                    <TableRow key={key}>
                      <TableCell className="font-mono text-[11px] font-medium">
                        {key}
                        {key === dvhRefRoi ? (
                          <Badge variant="neutral" className="ml-2">
                            Ref
                          </Badge>
                        ) : null}
                      </TableCell>
                      <TableCell className="text-right font-mono text-[11px] tabular-nums">
                        {formatDecimal(d.volume_cc, 2)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-[11px] tabular-nums">
                        {formatDecimal(d.d98_gy, 2)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-[11px] tabular-nums">
                        {formatDecimal(d.d95_gy, 2)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-[11px] tabular-nums">
                        {formatDecimal(d.d50_gy, 2)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-[11px] tabular-nums">
                        {formatDecimal(d.d2_gy, 2)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-[11px] tabular-nums">
                        {formatDecimal(d.mean_gy, 2)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-[11px] tabular-nums">
                        {formatDecimal(d.max_gy, 2)}
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
      ) : null}

      {/* Dose Evaluation */}
      {doseEval ? (
        <Card>
          <CardHeader>
            <CardTitle>Dose Prediction Evaluation</CardTitle>
            <Badge variant="neutral" className="font-mono">
              {doseEval.evaluated_region}
            </Badge>
          </CardHeader>
          <CardContent className="space-y-4">
            <div
              role="note"
              className="rounded-md border border-[var(--sem-info-border)] bg-[var(--sem-info-bg)] px-3 py-2 text-[11px] text-[var(--sem-info-text)]"
            >
              <strong>
                Plan deliverability caveat (
                <abbr
                  title="Voxel-wise dose and DVH errors do not establish physical plan deliverability, machine QA compliance, or clinical suitability."
                  className="cursor-help font-mono underline decoration-dotted underline-offset-2"
                >
                  deliverability_not_inferred
                </abbr>
                ):
              </strong>{" "}
              Voxel-wise dose and DVH errors do not establish physical plan deliverability, machine
              QA compliance, or clinical suitability.
            </div>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Global MAE
                </p>
                <p className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                  {formatDecimal(doseEval.global_mae_gy, 3)} Gy
                </p>
              </div>
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Global RMSE
                </p>
                <p className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                  {formatDecimal(doseEval.global_rmse_gy, 3)} Gy
                </p>
              </div>
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Global Bias
                </p>
                <p className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                  {formatDecimal(doseEval.global_bias_gy, 3)} Gy
                </p>
              </div>
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  DVH Score
                </p>
                <p className="mt-0.5 font-mono text-sm font-semibold tabular-nums">
                  {doseEval.dvh_score_gy != null
                    ? `${formatDecimal(doseEval.dvh_score_gy, 3)} Gy`
                    : "—"}
                </p>
              </div>
            </div>

            {Object.keys(doseEval.roi_errors).length > 0 ? (
              <Table aria-label="ROI dose errors">
                <TableHeader>
                  <TableRow>
                    <TableHead>ROI</TableHead>
                    <TableHead className="text-right">MAE (Gy)</TableHead>
                    <TableHead className="text-right">RMSE (Gy)</TableHead>
                    <TableHead className="text-right">Bias (Gy)</TableHead>
                    <TableHead className="text-right">ΔD95 (Gy)</TableHead>
                    <TableHead className="text-right">ΔDmean (Gy)</TableHead>
                    <TableHead className="text-right">ΔDmax (Gy)</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {Object.entries(doseEval.roi_errors)
                    .sort(([a], [b]) => a.localeCompare(b))
                    .map(([key, err]) => (
                      <TableRow key={key}>
                        <TableCell className="font-mono text-[11px] font-medium">
                          {err.roi_name}
                        </TableCell>
                        <TableCell className="text-right font-mono text-[11px] tabular-nums">
                          {formatDecimal(err.mae_gy, 3)}
                        </TableCell>
                        <TableCell className="text-right font-mono text-[11px] tabular-nums">
                          {formatDecimal(err.rmse_gy, 3)}
                        </TableCell>
                        <TableCell className="text-right font-mono text-[11px] tabular-nums">
                          {formatDecimal(err.bias_gy, 3)}
                        </TableCell>
                        <TableCell className="text-right font-mono text-[11px] tabular-nums">
                          {formatDecimal(err.d95_error_gy, 3)}
                        </TableCell>
                        <TableCell className="text-right font-mono text-[11px] tabular-nums">
                          {formatDecimal(err.dmean_error_gy, 3)}
                        </TableCell>
                        <TableCell className="text-right font-mono text-[11px] tabular-nums">
                          {formatDecimal(err.dmax_error_gy, 3)}
                        </TableCell>
                      </TableRow>
                    ))}
                </TableBody>
              </Table>
            ) : null}
            {doseEval.findings.length > 0 ? (
              <FindingsBannerList findings={doseEval.findings} compact />
            ) : null}
          </CardContent>
        </Card>
      ) : null}
    </div>
  );
}
