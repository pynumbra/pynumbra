import type { FindingItem, FindingSeverity, OverviewPayload, SessionMode } from "./types";

export function formatCount(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return Math.round(value).toLocaleString("en-US");
}

export function formatDecimal(value: number | null | undefined, digits = 3): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatInterval(
  low: number | null | undefined,
  high: number | null | undefined,
  digits = 3,
): string {
  if (
    typeof low !== "number" ||
    !Number.isFinite(low) ||
    typeof high !== "number" ||
    !Number.isFinite(high)
  ) {
    return "—";
  }
  return `[${low.toFixed(digits)}, ${high.toFixed(digits)}]`;
}

export function formatShape(shape: number[] | undefined): string {
  if (!shape || shape.length === 0) return "—";
  return shape.join("×");
}

export function formatSpacing(spacing: number[] | undefined): string {
  if (!spacing || spacing.length === 0) return "—";
  return `${spacing.map((v) => v.toFixed(2)).join(" × ")} mm`;
}

export function formatDims(rows: number | null | undefined, cols: number | null | undefined): string {
  if (rows == null || cols == null) return "—";
  return `${rows}×${cols}`;
}

export function folderBasename(rawPath: string | null | undefined): string {
  if (!rawPath) return "";
  const trimmed = rawPath.replace(/[\\/]+$/, "");
  const parts = trimmed.split(/[\\/]/);
  return parts[parts.length - 1] ?? trimmed;
}

export function resolveSessionMode(overview: OverviewPayload): SessionMode {
  if (overview.session_mode) return overview.session_mode;
  const hasImaging = overview.has_imaging ?? overview.n_cases > 0;
  if (hasImaging && overview.has_tabular) return "imaging_tabular";
  if (hasImaging) return "imaging";
  if (overview.has_tabular) return "tabular";
  return "empty";
}

export function sessionModeLabel(mode: SessionMode): string {
  switch (mode) {
    case "imaging_tabular":
      return "Imaging + Tabular";
    case "imaging":
      return "Imaging Cohort";
    case "tabular":
      return "Tabular Cohort";
    case "empty":
      return "Empty Session";
  }
}

export function countFindingsBySeverity(
  findings: FindingItem[],
): Record<FindingSeverity, number> {
  const counts: Record<FindingSeverity, number> = {
    critical: 0,
    error: 0,
    warning: 0,
    info: 0,
  };
  for (const f of findings) {
    counts[f.severity] += 1;
  }
  return counts;
}

export function findingBadgeVariant(severity: FindingSeverity): "info" | "warning" | "error" {
  if (severity === "critical" || severity === "error") return "error";
  if (severity === "warning") return "warning";
  return "info";
}

export function formatHorizonSource(source: string | null | undefined): string {
  if (!source) return "Unspecified";
  if (source === "explicit") return "explicit";
  if (source === "median_followup_default") return "median_followup_default";
  return source;
}

export function horizonSourceTooltip(source: string | null | undefined): string {
  if (!source) return "Evaluation horizon source was not specified.";
  if (source === "explicit") return "User-specified evaluation horizon (explicit).";
  if (source === "median_followup_default") {
    return "Default horizon set to the cohort median follow-up time (median_followup_default).";
  }
  return `Evaluation horizon source: ${source}.`;
}

export function formatRiskSource(source: string | null | undefined): string {
  if (!source) return "—";
  if (source === "score_col_probability") return "score_col_probability";
  if (source === "lso_recalibrated_event_risk") return "lso_recalibrated_event_risk";
  return source;
}

export function riskSourceTooltip(source: string | null | undefined): string {
  if (!source) return "Event risk source was not specified.";
  if (source === "score_col_probability") {
    return "Event probability supplied directly via score_col (score_col_probability).";
  }
  if (source === "lso_recalibrated_event_risk") {
    return "Out-of-sample leave-site-out recalibrated event risk at the evaluation horizon (lso_recalibrated_event_risk).";
  }
  return `Event risk source: ${source}.`;
}

export function predictedSurvivalSourceTooltip(source: string | null | undefined): string {
  if (!source) return "Predicted survival probability source was not specified.";
  if (source === "lso_recalibrated_out_of_sample") {
    return "Out-of-sample leave-site-out recalibrated survival probability at the evaluation horizon (lso_recalibrated_out_of_sample).";
  }
  if (source === "score_col_probability") {
    return "Survival probability supplied directly via score_col (score_col_probability).";
  }
  return `Predicted survival probability source: ${source}.`;
}
