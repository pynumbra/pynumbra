import { ArrowDown, ArrowUp, ArrowUpDown, Loader2, Play, Search } from "lucide-react";
import { useMemo, useState } from "react";
import { evaluateCohort } from "@/lib/api";
import {
  formatCount,
  formatDecimal,
  formatInterval,
  formatPercent,
  formatShape,
  formatSpacing,
} from "@/lib/format";
import type {
  CohortAuditPayload,
  CohortPayload,
  EvaluateCohortResponse,
  FindingItem,
  MetricSummary,
  OverviewPayload,
  TabularPayload,
  TabularRowPreview,
} from "@/lib/types";
import { FindingsBannerList } from "@/components/FindingsBannerList";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

export interface CohortViewProps {
  overview: OverviewPayload;
  cohort: CohortPayload | null;
  tabular: TabularPayload | null;
  imagingAudit?: CohortAuditPayload | null;
  activeModelCompatible?: boolean;
  onWorkspaceUpdated?: () => Promise<void>;
}

type SortKey =
  | "case_id"
  | "patient_id"
  | "subgroup"
  | "event_time"
  | "event_observed"
  | "label"
  | "score"
  | "missing_fraction";

type SortDir = "asc" | "desc";

function compareNullable(
  a: string | number | null | undefined,
  b: string | number | null | undefined,
  dir: SortDir,
): number {
  const aMissing = a == null || (typeof a === "number" && !Number.isFinite(a)) || a === "";
  const bMissing = b == null || (typeof b === "number" && !Number.isFinite(b)) || b === "";
  if (aMissing && bMissing) return 0;
  if (aMissing) return 1;
  if (bMissing) return -1;
  let cmp = 0;
  if (typeof a === "number" && typeof b === "number") {
    cmp = a - b;
  } else {
    cmp = String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: "base" });
  }
  return dir === "asc" ? cmp : -cmp;
}

function getAuditRows(tabular: TabularPayload | null): TabularRowPreview[] {
  if (!tabular || !Array.isArray(tabular.rows)) return [];
  return tabular.rows;
}

function formatSiteHeader(site: string): string {
  return site === "__unspecified__" ? "Unspecified" : site;
}

function formatMetricSummaryRows(metrics: Record<string, MetricSummary> | undefined): MetricSummary[] {
  if (!metrics) return [];
  return Object.keys(metrics)
    .sort()
    .map((key) => metrics[key])
    .filter((item): item is MetricSummary => Boolean(item));
}

export function CohortView({
  overview,
  cohort,
  tabular,
  imagingAudit = null,
  activeModelCompatible = true,
  onWorkspaceUpdated,
}: CohortViewProps) {
  const [rowSearch, setRowSearch] = useState("");
  const [subgroupFilter, setSubgroupFilter] = useState("__all__");
  const [outcomeFilter, setOutcomeFilter] = useState("__all__");
  const [missingFilter, setMissingFilter] = useState("__all__");
  const [sortKey, setSortKey] = useState<SortKey | null>(null);
  const [sortDir, setSortDir] = useState<SortDir>("asc");
  const [caseSearch, setCaseSearch] = useState("");
  const [caseSubgroupFilter, setCaseSubgroupFilter] = useState("__all__");
  const [evalBusy, setEvalBusy] = useState(false);
  const [evalError, setEvalError] = useState<string | null>(null);
  const [evalResult, setEvalResult] = useState<EvaluateCohortResponse | null>(null);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(key);
      setSortDir("asc");
    }
  };

  const handleEvaluateCohort = async () => {
    setEvalBusy(true);
    setEvalError(null);
    try {
      const res = await evaluateCohort({ threshold: 0.5 });
      setEvalResult(res);
      if (onWorkspaceUpdated) {
        await onWorkspaceUpdated();
      }
    } catch (err) {
      setEvalError(err instanceof Error ? err.message : "Failed to evaluate cohort.");
    } finally {
      setEvalBusy(false);
    }
  };

  const audit = tabular?.cohort_audit ?? null;
  const auditMeta = tabular?.cohort_audit_meta ?? null;
  const tabularRows = useMemo(() => getAuditRows(tabular), [tabular]);

  const combinedFindings = useMemo<FindingItem[]>(() => {
    const out: FindingItem[] = [];
    if (audit?.findings) {
      for (const f of audit.findings) out.push({ ...f, source: f.source ?? "Cohort Audit" });
    }
    if (imagingAudit?.findings) {
      for (const f of imagingAudit.findings) {
        out.push({ ...f, source: f.source ?? "Imaging Cohort Audit" });
      }
    }
    if (cohort?.findings) {
      for (const f of cohort.findings) out.push({ ...f, source: f.source ?? "Cohort Evaluation" });
    }
    if (tabular?.findings) {
      for (const f of tabular.findings) out.push({ ...f, source: f.source ?? "Tabular Cohort" });
    }
    const seen = new Set<string>();
    return out.filter((f) => {
      const k = `${f.severity}::${f.code}::${f.message}`;
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    });
  }, [audit, imagingAudit, cohort, tabular]);

  const topCovariateSmd = useMemo(() => {
    if (!audit?.numeric_covariate_shift) return null;
    const entries = Object.values(audit.numeric_covariate_shift);
    let nonFinite: {
      field: string;
      value: null;
      nonFinite: true;
      pair: string;
    } | null = null;
    let best: {
      field: string;
      value: number;
      nonFinite: false;
      pair: string | null;
    } | null = null;
    for (const entry of entries) {
      if (entry.max_abs_smd === null && entry.max_smd_site_pair !== null) {
        if (!nonFinite) {
          nonFinite = {
            field: entry.field_name,
            value: null,
            nonFinite: true,
            pair: entry.max_smd_site_pair.map(formatSiteHeader).join(" vs "),
          };
        }
        continue;
      }
      if (typeof entry.max_abs_smd !== "number" || !Number.isFinite(entry.max_abs_smd)) {
        continue;
      }
      if (!best || entry.max_abs_smd > best.value) {
        best = {
          field: entry.field_name,
          value: entry.max_abs_smd,
          nonFinite: false,
          pair: entry.max_smd_site_pair
            ? entry.max_smd_site_pair.map(formatSiteHeader).join(" vs ")
            : null,
        };
      }
    }
    return nonFinite ?? best;
  }, [audit]);

  const sites = audit?.sites ?? [];
  const hasRealSites = sites.some((s) => s !== "__unspecified__");
  const onlyUnspecifiedSite = sites.length === 1 && sites[0] === "__unspecified__";

  const subgroupOptions = useMemo(() => {
    const set = new Set<string>();
    for (const row of tabularRows) {
      if (row.subgroup) set.add(row.subgroup);
    }
    return Array.from(set).sort();
  }, [tabularRows]);

  const filteredRows = useMemo(() => {
    const q = rowSearch.trim().toLowerCase();
    const matched = tabularRows.filter((row) => {
      if (subgroupFilter !== "__all__" && (row.subgroup ?? "") !== subgroupFilter) {
        return false;
      }
      if (outcomeFilter === "event_1" && row.event_observed !== 1) return false;
      if (outcomeFilter === "event_0" && row.event_observed !== 0) return false;
      if (outcomeFilter === "label_1" && row.label !== 1) return false;
      if (outcomeFilter === "label_0" && row.label !== 0) return false;
      if (missingFilter === "has_missing" && row.n_missing_features <= 0) return false;
      if (missingFilter === "complete" && row.n_missing_features > 0) return false;
      if (q) {
        const hay = `${row.case_id} ${row.patient_id} ${row.subgroup ?? ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    if (!sortKey) return matched;
    return [...matched].sort((a, b) => compareNullable(a[sortKey], b[sortKey], sortDir));
  }, [tabularRows, rowSearch, subgroupFilter, outcomeFilter, missingFilter, sortKey, sortDir]);

  const caseSubgroupOptions = useMemo(() => {
    const set = new Set<string>();
    for (const c of overview.cases) {
      if (c.subgroup) set.add(c.subgroup);
    }
    return Array.from(set).sort();
  }, [overview.cases]);

  const filteredCases = useMemo(() => {
    const q = caseSearch.trim().toLowerCase();
    return overview.cases.filter((c) => {
      if (caseSubgroupFilter !== "__all__" && (c.subgroup ?? "") !== caseSubgroupFilter) {
        return false;
      }
      if (q) {
        const hay = `${c.case_id} ${c.subgroup ?? ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [overview.cases, caseSearch, caseSubgroupFilter]);

  const overallCohortMetrics = formatMetricSummaryRows(cohort?.overall);
  const excludedEntries = cohort?.excluded_reasons
    ? Object.entries(cohort.excluded_reasons).sort(([a], [b]) => a.localeCompare(b))
    : [];
  const subgroupDistributionEntries = tabular?.subgroup_distributions
    ? Object.entries(tabular.subgroup_distributions).sort(([a], [b]) => a.localeCompare(b))
    : [];
  const hasAnyData = Boolean(audit || imagingAudit || cohort || tabular || overview.cases.length > 0);

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <h1 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
            Cohort &amp; Integrity
          </h1>
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
            {audit ? <Badge variant="neutral">Track A Audit</Badge> : null}
            {cohort ? <Badge variant="neutral">Imaging Evaluation</Badge> : null}
            {tabular?.format ? (
              <Badge variant="neutral" className="uppercase">
                {tabular.format}
              </Badge>
            ) : null}
            {audit?.patient_id_collapse_flagged ? (
              <Badge variant="warning">Patient ID Collapse Flagged</Badge>
            ) : null}
            {audit?.prevalence_shift_flagged ? (
              <Badge variant="warning">Prevalence Shift Flagged</Badge>
            ) : null}
            {audit && audit.cross_site_patient_ids.length > 0 ? (
              <Badge variant="error">Cross-Site Patients: {audit.cross_site_patient_ids.length}</Badge>
            ) : null}
          </div>
        </div>
        {overview.n_cases > 0 ? (
          <div className="flex flex-wrap items-center gap-2">
            {evalResult ? (
              <Badge variant="neutral" className="font-mono" data-testid="cohort-eval-scope-badge">
                scope: {evalResult.evaluation_scope}
              </Badge>
            ) : null}
            <Button
              size="default"
              variant="secondary"
              disabled={evalBusy || !activeModelCompatible}
              onClick={() => void handleEvaluateCohort()}
              data-testid="btn-evaluate-cohort"
              title={
                activeModelCompatible
                  ? "Run active model adapter across all imaging cases and append a RunManifest."
                  : "Active model adapter is incompatible with this session."
              }
            >
              {evalBusy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              Evaluate Cohort
            </Button>
          </div>
        ) : null}
      </div>

      {evalError ? (
        <div
          role="alert"
          className="rounded-md border border-[var(--sem-error-border)] bg-[var(--sem-error-bg)] px-3 py-2 text-xs text-[var(--sem-error-text)]"
        >
          {evalError}
        </div>
      ) : null}

      {evalResult ? (
        <div
          role="status"
          className="flex flex-wrap items-center gap-2 rounded-md border border-[var(--sem-pass-border)] bg-[var(--sem-pass-bg)] px-3 py-2 text-xs text-[var(--sem-pass-text)]"
        >
          <span>
            Evaluated {formatCount(evalResult.n_requested)} case(s):{" "}
            {formatCount(evalResult.n_evaluated_full)} full_volume,{" "}
            {formatCount(evalResult.n_evaluated_cropped)} cropped_patch,{" "}
            {formatCount(evalResult.n_missing_reference)} prediction_only (missing reference).
          </span>
        </div>
      ) : null}

      {!hasAnyData ? (
        <Card>
          <CardContent className="p-6 text-xs text-[var(--text-secondary)]">
            No cohort evaluation or tabular integrity audit data is loaded in this session.
          </CardContent>
        </Card>
      ) : null}

      {/* Findings banners */}
      {combinedFindings.length > 0 ? (
        <Card>
          <CardHeader>
            <CardTitle>Integrity &amp; Cohort Findings</CardTitle>
            <Badge variant="neutral" className="tabular-nums">
              {combinedFindings.length}
            </Badge>
          </CardHeader>
          <CardContent>
            <FindingsBannerList findings={combinedFindings} />
          </CardContent>
        </Card>
      ) : null}

      {!audit && imagingAudit ? (
        <Card data-testid="imaging-cohort-audit-card">
          <CardHeader className="flex-wrap">
            <div className="flex flex-wrap items-center gap-2">
              <CardTitle>Imaging Cohort Integrity Audit</CardTitle>
              <Badge variant="neutral">Backend audit_cohort_integrity</Badge>
            </div>
            <Badge variant="neutral" className="tabular-nums">
              {formatCount(imagingAudit.n_unique_cases)} cases ·{" "}
              {formatCount(imagingAudit.n_unique_patients)} patients
            </Badge>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {[
                { label: "Unique Cases", value: formatCount(imagingAudit.n_unique_cases) },
                { label: "Unique Patients", value: formatCount(imagingAudit.n_unique_patients) },
                {
                  label: "Repeat Patient Clusters",
                  value: formatCount(imagingAudit.repeat_patient_clusters.length),
                },
                {
                  label: "Max Cases / Patient",
                  value: formatCount(imagingAudit.max_cases_per_patient),
                },
              ].map((kpi) => (
                <div
                  key={kpi.label}
                  className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2"
                >
                  <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                    {kpi.label}
                  </p>
                  <p className="mt-0.5 font-mono text-sm font-semibold tabular-nums text-[var(--text-primary)]">
                    {kpi.value}
                  </p>
                </div>
              ))}
            </div>
            {imagingAudit.metadata_columns.length > 0 ? (
              <Table aria-label="Imaging cohort modality and mask missingness">
                <TableHeader>
                  <TableRow>
                    <TableHead>Field</TableHead>
                    <TableHead className="text-right">Missing Fraction</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {imagingAudit.metadata_columns.map((field) => (
                    <TableRow key={field}>
                      <TableCell className="font-mono text-[11px]">{field}</TableCell>
                      <TableCell className="text-right font-mono text-[11px] tabular-nums">
                        {formatPercent(imagingAudit.overall_missingness[field])}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            ) : null}
          </CardContent>
        </Card>
      ) : null}

      {overview.n_cases > 0 && !tabular && !cohort ? (
        <Card data-testid="cohort-imaging-scope-note">
          <CardHeader>
            <CardTitle>Cohort Scope &amp; Available Metrics</CardTitle>
            <Badge variant="neutral">Imaging-only cohort</Badge>
          </CardHeader>
          <CardContent className="grid gap-3 text-xs sm:grid-cols-2">
            <div className="space-y-1">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Available now
              </p>
              <p className="text-[var(--text-secondary)]">
                Full-cohort case inventory ({formatCount(overview.n_cases)}{" "}
                {overview.n_cases === 1 ? "case" : "cases"}), anonymized patient-cluster counts,
                modality/mask coverage missingness, and <strong>Evaluate Cohort</strong> to run
                the active model adapter across all loaded cases (Dice / Surface Dice / HD95 when
                RT/SEG reference masks are present).
              </p>
            </div>
            <div className="space-y-1">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Requires outcomes / labels / tabular metadata
              </p>
              <p className="text-[var(--text-secondary)]">
                Multi-site prevalence shift, numeric covariate SMD, label discordance (Cohen&apos;s
                κ), and clinical survival/classification metrics require tabular outcomes or
                reference labels.
              </p>
            </div>
          </CardContent>
        </Card>
      ) : null}

      {/* Track A Cohort Integrity Audit KPI Strip */}
      {audit ? (
        <section aria-label="Cohort Integrity Audit KPIs" className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
              Track A Cohort Integrity Audit
            </h2>
            <div className="flex flex-wrap items-center gap-1.5">
              {auditMeta?.metadata_columns_truncated ? (
                <Badge variant="warning" className="tabular-nums">
                  Metadata truncated: {formatCount(auditMeta.n_metadata_columns_included)} of{" "}
                  {formatCount(auditMeta.n_metadata_columns_total)} columns
                </Badge>
              ) : auditMeta ? (
                <Badge variant="neutral" className="tabular-nums">
                  Metadata columns: {formatCount(auditMeta.n_metadata_columns_included)} /{" "}
                  {formatCount(auditMeta.n_metadata_columns_total)}
                </Badge>
              ) : null}
            </div>
          </div>

          {auditMeta?.metadata_columns_truncated ? (
            <div
              role="note"
              className="rounded-md border border-[var(--sem-warning-border)] bg-[var(--sem-warning-bg)] px-3 py-2 text-[11px] text-[var(--sem-warning-text)]"
            >
              Audit metadata was capped at {formatCount(auditMeta.n_metadata_columns_included)} of{" "}
              {formatCount(auditMeta.n_metadata_columns_total)} sorted feature columns; remaining
              columns are excluded from missingness and covariate shift statistics.
            </div>
          ) : null}

          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 2xl:grid-cols-6">
            {[
              { label: "Rows", value: formatCount(audit.n_rows) },
              { label: "Unique Cases", value: formatCount(audit.n_unique_cases) },
              { label: "Unique Patients", value: formatCount(audit.n_unique_patients) },
              {
                label: "Sites",
                value: formatCount(audit.sites.length),
                sub: audit.sites.length > 0 ? audit.sites.map(formatSiteHeader).join(", ") : "None",
                subTitle: audit.sites.length > 0 ? audit.sites.join(", ") : undefined,
              },
              {
                label: "Duplicate Case IDs",
                value: formatCount(audit.duplicate_case_ids.length),
                tone: audit.duplicate_case_ids.length > 0 ? "error" : "neutral",
              },
              {
                label: "Cross-Site Patients",
                value: formatCount(audit.cross_site_patient_ids.length),
                tone: audit.cross_site_patient_ids.length > 0 ? "error" : "neutral",
              },
              {
                label: "Placeholder Rows",
                value: formatCount(audit.placeholder_row_count),
                tone: audit.placeholder_row_count > 0 ? "warning" : "neutral",
              },
              {
                label: "Patient Collapse",
                value: audit.patient_id_collapse_flagged ? "Flagged" : "Clear",
                tone: audit.patient_id_collapse_flagged ? "warning" : "pass",
              },
              {
                label: "Max Cases / Patient",
                value: formatCount(audit.max_cases_per_patient),
                sub: `Share: ${formatPercent(audit.max_patient_case_share)}`,
              },
              {
                label: "Max Missingness Gap",
                value: formatPercent(audit.max_missingness_gap),
              },
              {
                label: "Max Prevalence Spread",
                value: formatPercent(audit.max_prevalence_spread),
                tone: audit.prevalence_shift_flagged ? "warning" : "neutral",
              },
              {
                label: "Top Covariate |SMD|",
                value: topCovariateSmd
                  ? topCovariateSmd.nonFinite
                    ? "—"
                    : formatDecimal(topCovariateSmd.value, 3)
                  : "—",
                tone: topCovariateSmd?.nonFinite ? "warning" : "neutral",
                sub: topCovariateSmd
                  ? topCovariateSmd.nonFinite
                    ? `${topCovariateSmd.field} (${topCovariateSmd.pair}): non-finite shift — see site_covariate_shift finding`
                    : `${topCovariateSmd.field}${topCovariateSmd.pair ? ` (${topCovariateSmd.pair})` : ""}`
                  : hasRealSites
                    ? "No finite pairwise SMD"
                    : "Multi-site data required",
              },
            ].map((kpi) => {
              const valueClass =
                kpi.tone === "error"
                  ? "text-[var(--sem-error-text)]"
                  : kpi.tone === "warning"
                    ? "text-[var(--sem-warning-text)]"
                    : kpi.tone === "pass"
                      ? "text-[var(--sem-pass-text)]"
                      : "text-[var(--text-primary)]";
              return (
                <div
                  key={kpi.label}
                  className="min-w-0 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-2.5"
                >
                  <p className="text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
                    {kpi.label}
                  </p>
                  <p className={`mt-1 break-words text-sm font-semibold tabular-nums ${valueClass}`}>
                    {kpi.value}
                  </p>
                  {kpi.sub ? (
                    <p
                      className="mt-0.5 break-words text-[10px] text-[var(--text-secondary)]"
                      title={kpi.subTitle ?? kpi.sub}
                    >
                      {kpi.sub}
                    </p>
                  ) : null}
                </div>
              );
            })}
          </div>
        </section>
      ) : null}

      {/* Repeat & Cross-Site Patient Clusters */}
      {audit ? (
        <Card>
          <CardHeader>
            <CardTitle>Repeat &amp; Cross-Site Patient Clusters</CardTitle>
            <Badge
              variant={audit.cross_site_patient_ids.length > 0 ? "error" : "neutral"}
              className="tabular-nums"
            >
              {formatCount(audit.repeat_patient_clusters.length)} repeat{" "}
              {audit.repeat_patient_clusters.length === 1 ? "cluster" : "clusters"}
            </Badge>
          </CardHeader>
          <CardContent className="space-y-3">
            {audit.duplicate_case_ids.length > 0 ? (
              <div className="flex flex-wrap items-center gap-1.5 rounded-md border border-[var(--sem-error-border)] bg-[var(--sem-error-bg)] px-3 py-2 text-[11px]">
                <Badge variant="error">Duplicate Case IDs</Badge>
                {audit.duplicate_case_ids.map((cid) => (
                  <span key={cid} className="font-mono text-[var(--text-primary)] tabular-nums">
                    {cid} (×{formatCount(audit.duplicate_case_counts[cid])})
                  </span>
                ))}
              </div>
            ) : null}

            {Object.keys(audit.placeholder_patient_id_counts).length > 0 ? (
              <div className="flex flex-wrap items-center gap-1.5 rounded-md border border-[var(--sem-warning-border)] bg-[var(--sem-warning-bg)] px-3 py-2 text-[11px]">
                <Badge variant="warning">Placeholder Patient IDs</Badge>
                {Object.entries(audit.placeholder_patient_id_counts).map(([pid, cnt]) => (
                  <span key={pid} className="font-mono text-[var(--text-primary)] tabular-nums">
                    {pid} ({formatCount(cnt)})
                  </span>
                ))}
              </div>
            ) : null}

            {audit.repeat_patient_clusters.length === 0 ? (
              <p className="text-xs text-[var(--text-secondary)]">
                No repeat patient clusters detected (every patient maps to a single row).
              </p>
            ) : (
              <Table aria-label="Repeat patient clusters">
                <TableHeader>
                  <TableRow>
                    <TableHead>Patient ID</TableHead>
                    <TableHead className="text-right">Cases</TableHead>
                    <TableHead>Sites</TableHead>
                    <TableHead>Case IDs</TableHead>
                    <TableHead>Timepoints</TableHead>
                    <TableHead className="text-right">Missing TP</TableHead>
                    <TableHead>Status</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {audit.repeat_patient_clusters.map((cluster) => {
                    const tpEntries = Object.entries(cluster.timepoint_counts ?? {});
                    return (
                      <TableRow key={cluster.patient_id}>
                        <TableCell className="font-mono text-[11px] font-medium">
                          {cluster.patient_id}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {formatCount(cluster.case_count)}
                        </TableCell>
                        <TableCell>
                          <div className="flex flex-wrap gap-1">
                            {cluster.site_ids.map((s) => (
                              <Badge key={s} variant="neutral" className="font-mono" title={s}>
                                {formatSiteHeader(s)}
                              </Badge>
                            ))}
                          </div>
                        </TableCell>
                        <TableCell className="font-mono text-[10px] [overflow-wrap:anywhere] text-[var(--text-secondary)]">
                          {cluster.case_ids.join(", ")}
                        </TableCell>
                        <TableCell className="text-[11px] tabular-nums">
                          {tpEntries.length > 0
                            ? tpEntries.map(([tp, n]) => `${tp} (${n})`).join(", ")
                            : `${formatCount(cluster.distinct_timepoint_count)} distinct`}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {formatCount(cluster.missing_timepoint_count)}
                        </TableCell>
                        <TableCell>
                          {cluster.cross_site ? (
                            <Badge variant="error">cross_site</Badge>
                          ) : (
                            <Badge variant="neutral">within_site</Badge>
                          )}
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            )}
          </CardContent>
        </Card>
      ) : null}

      {/* Site-Stratified Missingness & Site Class Prevalence */}
      {audit ? (
        <div className="grid gap-4 xl:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle>Site-Stratified Missingness</CardTitle>
              <Badge variant="neutral" className="tabular-nums">
                {formatCount(audit.metadata_columns.length)} fields
              </Badge>
            </CardHeader>
            <CardContent className="space-y-3">
              {onlyUnspecifiedSite ? (
                <p className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 px-3 py-2 text-[11px] text-[var(--text-secondary)]">
                  No site column was supplied; all rows are grouped under{" "}
                  <code className="font-mono">__unspecified__</code>.
                </p>
              ) : null}
              {audit.metadata_columns.length === 0 ? (
                <p className="text-xs text-[var(--text-secondary)]">
                  No metadata columns available for missingness auditing.
                </p>
              ) : (
                <Table aria-label="Site-stratified missingness">
                  <TableHeader>
                    <TableRow>
                      <TableHead>Field</TableHead>
                      <TableHead className="text-right">Overall</TableHead>
                      {sites.map((site) => (
                        <TableHead key={site} className="text-right font-mono" title={site}>
                          {formatSiteHeader(site)}
                        </TableHead>
                      ))}
                      <TableHead className="text-right">Gap</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {audit.metadata_columns.map((field) => (
                      <TableRow key={field}>
                        <TableCell className="font-mono text-[11px] font-medium [overflow-wrap:anywhere]">
                          {field}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {formatPercent(audit.overall_missingness[field])}
                        </TableCell>
                        {sites.map((site) => (
                          <TableCell key={site} className="text-right tabular-nums">
                            {formatPercent(audit.site_missingness[site]?.[field])}
                          </TableCell>
                        ))}
                        <TableCell className="text-right tabular-nums font-medium">
                          {formatPercent(audit.missingness_gap_by_field[field])}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Site Class Counts &amp; Prevalence</CardTitle>
              <Badge variant={audit.prevalence_shift_flagged ? "warning" : "neutral"}>
                {audit.prevalence_shift_flagged
                  ? `Shift flagged (${formatPercent(audit.max_prevalence_spread)})`
                  : `Spread: ${formatPercent(audit.max_prevalence_spread)}`}
              </Badge>
            </CardHeader>
            <CardContent className="space-y-3">
              {Object.keys(audit.site_class_counts).length === 0 ? (
                <p className="text-xs text-[var(--text-secondary)]">
                  No primary label or event indicator counts available by site.
                </p>
              ) : (
                <Table aria-label="Site class counts and prevalence">
                  <TableHeader>
                    <TableRow>
                      <TableHead>Site</TableHead>
                      <TableHead>Class Counts</TableHead>
                      <TableHead>Prevalence</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {Object.keys(audit.site_class_counts)
                      .sort()
                      .map((site) => {
                        const counts = audit.site_class_counts[site] ?? {};
                        const prevs = audit.site_label_prevalence[site] ?? {};
                        const labels = Array.from(
                          new Set([...Object.keys(counts), ...Object.keys(prevs)]),
                        ).sort();
                        return (
                          <TableRow key={site}>
                            <TableCell className="font-mono text-[11px] font-medium" title={site}>
                              {formatSiteHeader(site)}
                            </TableCell>
                            <TableCell className="text-[11px] tabular-nums">
                              {labels.length > 0
                                ? labels.map((lbl) => `${lbl}: ${formatCount(counts[lbl])}`).join(" · ")
                                : "—"}
                            </TableCell>
                            <TableCell className="text-[11px] tabular-nums">
                              {labels.length > 0
                                ? labels.map((lbl) => `${lbl}: ${formatPercent(prevs[lbl])}`).join(" · ")
                                : "—"}
                            </TableCell>
                          </TableRow>
                        );
                      })}
                  </TableBody>
                </Table>
              )}
            </CardContent>
          </Card>
        </div>
      ) : null}

      {/* Label Discordance */}
      {audit && Object.keys(audit.label_discordance).length > 0 ? (
        <Card>
          <CardHeader>
            <CardTitle>Label Discordance</CardTitle>
            <Badge variant="neutral" className="tabular-nums">
              {Object.keys(audit.label_discordance).length} source(s)
            </Badge>
          </CardHeader>
          <CardContent className="space-y-4">
            {Object.values(audit.label_discordance).map((disc) => {
              const rowLabels = Object.keys(disc.confusion).sort();
              const colLabels = Array.from(
                new Set(rowLabels.flatMap((r) => Object.keys(disc.confusion[r] ?? {}))),
              ).sort();
              const siteKeys = Object.keys(disc.per_site_compared).sort();
              return (
                <div
                  key={disc.secondary_label}
                  className="space-y-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 p-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <Badge variant="neutral" className="font-mono">
                        {disc.secondary_label}
                      </Badge>
                      <span className="text-xs text-[var(--text-secondary)] tabular-nums">
                        Compared: {formatCount(disc.n_compared)} · Discordant:{" "}
                        {formatCount(disc.discordant_count)}
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px] tabular-nums">
                      <Badge variant="neutral">
                        Cohen&apos;s κ: {formatDecimal(disc.cohen_kappa, 3)}
                      </Badge>
                      <Badge variant="neutral">
                        Agreement: {formatPercent(disc.agreement_rate)}
                      </Badge>
                      <Badge variant={disc.discordant_count > 0 ? "warning" : "neutral"}>
                        Discordance: {formatPercent(disc.discordance_rate)}
                      </Badge>
                    </div>
                  </div>

                  {rowLabels.length > 0 ? (
                    <Table aria-label={`Confusion counts for ${disc.secondary_label}`}>
                      <TableHeader>
                        <TableRow>
                          <TableHead>Primary \ Secondary</TableHead>
                          {colLabels.map((cl) => (
                            <TableHead key={cl} className="text-right font-mono">
                              {cl}
                            </TableHead>
                          ))}
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {rowLabels.map((rl) => (
                          <TableRow key={rl}>
                            <TableCell className="font-mono text-[11px] font-medium">{rl}</TableCell>
                            {colLabels.map((cl) => (
                              <TableCell key={cl} className="text-right tabular-nums">
                                {formatCount(disc.confusion[rl]?.[cl] ?? 0)}
                              </TableCell>
                            ))}
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  ) : null}

                  {siteKeys.length > 0 ? (
                    <div className="flex flex-wrap gap-2 text-[11px] text-[var(--text-secondary)] tabular-nums">
                      {siteKeys.map((sk) => (
                        <span key={sk}>
                          <code className="font-mono" title={sk}>
                            {formatSiteHeader(sk)}
                          </code>:{" "}
                          {formatCount(disc.per_site_discordance[sk])}/
                          {formatCount(disc.per_site_compared[sk])} (
                          {formatPercent(disc.per_site_discordance_rate[sk])})
                        </span>
                      ))}
                    </div>
                  ) : null}
                </div>
              );
            })}
          </CardContent>
        </Card>
      ) : null}

      {/* Numeric Covariate Shift / SMD */}
      {audit ? (
        <Card>
          <CardHeader>
            <CardTitle>Numeric Covariate Shift (SMD)</CardTitle>
            <Badge variant="neutral" className="tabular-nums">
              {Object.keys(audit.numeric_covariate_shift).length} fields
            </Badge>
          </CardHeader>
          <CardContent>
            {!hasRealSites && Object.keys(audit.numeric_covariate_shift).length === 0 ? (
              <p className="text-xs text-[var(--text-secondary)]">
                No multi-site numeric covariates available to compute standardized mean differences.
              </p>
            ) : Object.keys(audit.numeric_covariate_shift).length === 0 ? (
              <p className="text-xs text-[var(--text-secondary)]">
                No numeric metadata fields reported in covariate shift summary.
              </p>
            ) : (
              <Table aria-label="Numeric covariate shift">
                <TableHeader>
                  <TableRow>
                    <TableHead>Field</TableHead>
                    <TableHead className="text-right">Max |SMD|</TableHead>
                    <TableHead>Max Pair</TableHead>
                    <TableHead>Pairwise SMD</TableHead>
                    <TableHead>Per-Site Median (IQR) / Mean±Std</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {Object.values(audit.numeric_covariate_shift).map((cov) => {
                    const pairEntries = Object.entries(cov.pairwise_smd ?? {}).sort(([a], [b]) =>
                      a.localeCompare(b),
                    );
                    const siteStatEntries = Object.entries(cov.site_stats ?? {}).sort(([a], [b]) =>
                      a.localeCompare(b),
                    );
                    return (
                      <TableRow key={cov.field_name}>
                        <TableCell className="font-mono text-[11px] font-medium [overflow-wrap:anywhere]">
                          {cov.field_name}
                        </TableCell>
                        <TableCell className="text-right tabular-nums font-mono text-[11px]">
                          {formatDecimal(cov.max_abs_smd, 3)}
                        </TableCell>
                        <TableCell className="font-mono text-[10px] text-[var(--text-secondary)]">
                          {cov.max_smd_site_pair ? (
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span
                                title={`${cov.max_smd_site_pair[0]} vs ${cov.max_smd_site_pair[1]}`}
                              >
                                {formatSiteHeader(cov.max_smd_site_pair[0])} vs{" "}
                                {formatSiteHeader(cov.max_smd_site_pair[1])}
                              </span>
                              {cov.max_abs_smd === null ? (
                                <Badge variant="warning">non-finite</Badge>
                              ) : null}
                            </div>
                          ) : (
                            "—"
                          )}
                        </TableCell>
                        <TableCell className="font-mono text-[10px] tabular-nums text-[var(--text-secondary)]">
                          {pairEntries.length > 0
                            ? pairEntries
                                .map(([pair, val]) => `${pair}: ${formatDecimal(val, 3)}`)
                                .join(" · ")
                            : "—"}
                        </TableCell>
                        <TableCell className="text-[11px] tabular-nums text-[var(--text-secondary)]">
                          <div className="space-y-0.5">
                            {siteStatEntries.map(([site, st]) => (
                              <div key={site}>
                                <span className="font-mono text-[var(--text-primary)]" title={site}>
                                  {formatSiteHeader(site)}
                                </span>{" "}
                                (n={formatCount(st.n_finite)}): med {formatDecimal(st.median, 2)}{" "}
                                (IQR {formatDecimal(st.iqr, 2)}), mean {formatDecimal(st.mean, 2)} ±{" "}
                                {formatDecimal(st.std, 2)}
                              </div>
                            ))}
                          </div>
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            )}
          </CardContent>
        </Card>
      ) : null}

      {/* Subgroup Distributions */}
      {subgroupDistributionEntries.length > 0 ? (
        <Card>
          <CardHeader>
            <CardTitle>Subgroup Distributions</CardTitle>
            {tabular?.subgroup_column ? (
              <Badge variant="neutral" className="font-mono">
                {tabular.subgroup_column}
              </Badge>
            ) : null}
          </CardHeader>
          <CardContent className="grid gap-4 md:grid-cols-3">
            {subgroupDistributionEntries.map(([col, dist]) => {
              const items = Object.entries(dist).sort(([a], [b]) => a.localeCompare(b));
              return (
                <div
                  key={col}
                  className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/30 p-3"
                >
                  <p className="mb-2 font-mono text-[11px] font-semibold text-[var(--text-primary)]">
                    {col}
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {items.map(([label, count]) => (
                      <Badge key={label} variant="neutral" className="tabular-nums">
                        {label}: {formatCount(count)}
                      </Badge>
                    ))}
                  </div>
                </div>
              );
            })}
          </CardContent>
        </Card>
      ) : null}

      {/* Searchable & Filterable Tabular Cohort Rows */}
      {tabularRows.length > 0 ? (
        <Card>
          <CardHeader>
            <div className="flex flex-wrap items-center gap-2">
              <CardTitle>Cohort Sample Table</CardTitle>
              <Badge variant="neutral" className="tabular-nums">
                {formatCount(filteredRows.length)} / {formatCount(tabularRows.length)} shown
              </Badge>
              {tabular?.rows_truncated ? (
                <Badge variant="info" className="tabular-nums">
                  Preview capped (total: {formatCount(tabular.n_samples)})
                </Badge>
              ) : null}
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
              <div className="relative">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
                <Input
                  aria-label="Search cohort rows"
                  placeholder="Search case, patient, subgroup…"
                  value={rowSearch}
                  onChange={(e) => setRowSearch(e.target.value)}
                  className="pl-8"
                />
              </div>
              <Select
                aria-label="Filter by subgroup"
                value={subgroupFilter}
                onChange={(e) => setSubgroupFilter(e.target.value)}
              >
                <option value="__all__">All subgroups</option>
                {subgroupOptions.map((sg) => (
                  <option key={sg} value={sg}>
                    {sg}
                  </option>
                ))}
              </Select>
              <Select
                aria-label="Filter by outcome"
                value={outcomeFilter}
                onChange={(e) => setOutcomeFilter(e.target.value)}
              >
                <option value="__all__">All outcomes</option>
                <option value="event_1">Event = 1</option>
                <option value="event_0">Censored (Event = 0)</option>
                <option value="label_1">Label = 1</option>
                <option value="label_0">Label = 0</option>
              </Select>
              <Select
                aria-label="Filter by missingness"
                value={missingFilter}
                onChange={(e) => setMissingFilter(e.target.value)}
              >
                <option value="__all__">All missingness</option>
                <option value="has_missing">Has missing features</option>
                <option value="complete">Complete rows (0 missing)</option>
              </Select>
            </div>

            {filteredRows.length === 0 ? (
              <p className="text-xs text-[var(--text-secondary)]">
                No rows match the active search/filter criteria.
              </p>
            ) : (
              <Table aria-label="Tabular cohort rows" stickyHeader maxHeight="420px">
                <TableHeader>
                  <TableRow>
                    {(
                      [
                        { key: "case_id", label: "Case ID", align: "left" },
                        { key: "patient_id", label: "Patient ID", align: "left" },
                        { key: "subgroup", label: "Subgroup", align: "left" },
                        {
                          key: "event_time",
                          label: `Time${tabular?.time_unit ? ` (${tabular.time_unit})` : ""}`,
                          align: "right",
                        },
                        { key: "event_observed", label: "Event", align: "right" },
                        { key: "label", label: "Label", align: "right" },
                        { key: "score", label: "Score", align: "right" },
                        { key: "missing_fraction", label: "Missing", align: "right" },
                      ] as Array<{ key: SortKey; label: string; align: "left" | "right" }>
                    ).map((col) => {
                      const active = sortKey === col.key;
                      const ariaSort = active
                        ? sortDir === "asc"
                          ? "ascending"
                          : "descending"
                        : "none";
                      const Icon = !active
                        ? ArrowUpDown
                        : sortDir === "asc"
                          ? ArrowUp
                          : ArrowDown;
                      return (
                        <TableHead
                          key={col.key}
                          aria-sort={ariaSort}
                          className={col.align === "right" ? "text-right" : "text-left"}
                        >
                          <button
                            type="button"
                            onClick={() => handleSort(col.key)}
                            className={`inline-flex items-center gap-1 uppercase tracking-wider hover:text-[var(--text-primary)] cursor-pointer ${
                              col.align === "right" ? "ml-auto justify-end" : ""
                            }`}
                          >
                            <span>{col.label}</span>
                            <Icon className="h-3 w-3 shrink-0 opacity-80" aria-hidden="true" />
                          </button>
                        </TableHead>
                      );
                    })}
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {filteredRows.map((row, idx) => (
                    <TableRow key={`${row.case_id}-${row.patient_id}-${idx}`}>
                      <TableCell className="font-mono text-[11px] font-medium">
                        {row.case_id}
                      </TableCell>
                      <TableCell className="font-mono text-[11px]">{row.patient_id}</TableCell>
                      <TableCell>{row.subgroup ?? "—"}</TableCell>
                      <TableCell className="text-right tabular-nums font-mono text-[11px]">
                        {formatDecimal(row.event_time, 2)}
                      </TableCell>
                      <TableCell className="text-right tabular-nums">
                        {row.event_observed == null ? "—" : formatCount(row.event_observed)}
                      </TableCell>
                      <TableCell className="text-right tabular-nums">
                        {row.label == null ? "—" : formatCount(row.label)}
                      </TableCell>
                      <TableCell className="text-right tabular-nums font-mono text-[11px]">
                        {formatDecimal(row.score, 3)}
                      </TableCell>
                      <TableCell className="text-right tabular-nums text-[11px]">
                        {formatCount(row.n_missing_features)}/{formatCount(row.n_total_features)} (
                        {formatPercent(row.missing_fraction)})
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </CardContent>
        </Card>
      ) : null}

      {/* Imaging Cohort Evaluation Summary */}
      {cohort ? (
        <Card>
          <CardHeader>
            <CardTitle>Imaging Cohort Evaluation</CardTitle>
            <div className="flex flex-wrap gap-1.5">
              <Badge variant="neutral" className="tabular-nums">
                Included: {formatCount(cohort.n_included_cases)}
              </Badge>
              <Badge variant="neutral" className="tabular-nums">
                Patients: {formatCount(cohort.n_included_patients)}
              </Badge>
              <Badge
                variant={cohort.n_excluded_cases > 0 ? "warning" : "neutral"}
                className="tabular-nums"
              >
                Excluded: {formatCount(cohort.n_excluded_cases)}
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-4">
            {overallCohortMetrics.length > 0 ? (
              <div>
                <h4 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  Overall Metrics ({Math.round(cohort.ci_level * 100)}% CI,{" "}
                  {formatCount(cohort.n_bootstrap)} bootstrap)
                </h4>
                <Table aria-label="Imaging cohort overall metrics">
                  <TableHeader>
                    <TableRow>
                      <TableHead>Metric</TableHead>
                      <TableHead className="text-right">Mean</TableHead>
                      <TableHead className="text-right">Median</TableHead>
                      <TableHead className="text-right">IQR</TableHead>
                      <TableHead className="text-right">CI</TableHead>
                      <TableHead className="text-right">Finite / Total</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {overallCohortMetrics.map((m) => (
                      <TableRow key={m.metric_name}>
                        <TableCell className="font-mono text-[11px] font-medium">
                          {m.metric_name}
                        </TableCell>
                        <TableCell className="text-right tabular-nums font-mono text-[11px]">
                          {formatDecimal(m.mean, 3)}
                        </TableCell>
                        <TableCell className="text-right tabular-nums font-mono text-[11px]">
                          {formatDecimal(m.median, 3)}
                        </TableCell>
                        <TableCell className="text-right tabular-nums font-mono text-[11px]">
                          {formatDecimal(m.iqr, 3)}
                        </TableCell>
                        <TableCell className="text-right tabular-nums font-mono text-[11px]">
                          {formatInterval(m.ci_low, m.ci_high, 3)}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {formatCount(m.n_finite)} / {formatCount(m.n_cases)}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
            ) : null}

            {Object.keys(cohort.by_subgroup).length > 0 ? (
              <div className="space-y-2">
                <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  Metrics by Subgroup
                </h4>
                <Table aria-label="Imaging cohort subgroup metrics">
                  <TableHeader>
                    <TableRow>
                      <TableHead>Subgroup</TableHead>
                      <TableHead>Metric</TableHead>
                      <TableHead className="text-right">Mean</TableHead>
                      <TableHead className="text-right">Median</TableHead>
                      <TableHead className="text-right">CI</TableHead>
                      <TableHead className="text-right">Cases</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {Object.entries(cohort.by_subgroup)
                      .sort(([a], [b]) => a.localeCompare(b))
                      .flatMap(([sg, mmap]) =>
                        formatMetricSummaryRows(mmap).map((m) => (
                          <TableRow key={`${sg}-${m.metric_name}`}>
                            <TableCell className="font-medium">{sg}</TableCell>
                            <TableCell className="font-mono text-[11px]">{m.metric_name}</TableCell>
                            <TableCell className="text-right tabular-nums font-mono text-[11px]">
                              {formatDecimal(m.mean, 3)}
                            </TableCell>
                            <TableCell className="text-right tabular-nums font-mono text-[11px]">
                              {formatDecimal(m.median, 3)}
                            </TableCell>
                            <TableCell className="text-right tabular-nums font-mono text-[11px]">
                              {formatInterval(m.ci_low, m.ci_high, 3)}
                            </TableCell>
                            <TableCell className="text-right tabular-nums">
                              {formatCount(m.n_cases)}
                            </TableCell>
                          </TableRow>
                        )),
                      )}
                  </TableBody>
                </Table>
              </div>
            ) : null}

            {excludedEntries.length > 0 ? (
              <div className="space-y-2">
                <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  Excluded Cases
                </h4>
                <ul className="space-y-1 text-xs">
                  {excludedEntries.map(([cid, reason]) => (
                    <li
                      key={cid}
                      className="flex flex-wrap items-center gap-2 rounded-md border border-[var(--sem-warning-border)] bg-[var(--sem-warning-bg)] px-3 py-1.5"
                    >
                      <span className="font-mono text-[11px] font-medium text-[var(--text-primary)]">
                        {cid}
                      </span>
                      <span className="text-[11px] text-[var(--sem-warning-text)]">
                        {reason ?? "Reason unspecified"}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </CardContent>
        </Card>
      ) : null}

      {/* Searchable Imaging Cases Table */}
      {overview.cases.length > 0 ? (
        <Card>
          <CardHeader>
            <CardTitle>Imaging Cases</CardTitle>
            <Badge variant="neutral" className="tabular-nums">
              {formatCount(filteredCases.length)} / {formatCount(overview.cases.length)}
            </Badge>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="grid gap-2 sm:grid-cols-2">
              <div className="relative">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
                <Input
                  aria-label="Search imaging cases"
                  placeholder="Search case ID or subgroup…"
                  value={caseSearch}
                  onChange={(e) => setCaseSearch(e.target.value)}
                  className="pl-8"
                />
              </div>
              <Select
                aria-label="Filter imaging cases by subgroup"
                value={caseSubgroupFilter}
                onChange={(e) => setCaseSubgroupFilter(e.target.value)}
              >
                <option value="__all__">All subgroups</option>
                {caseSubgroupOptions.map((sg) => (
                  <option key={sg} value={sg}>
                    {sg}
                  </option>
                ))}
              </Select>
            </div>
            <Table aria-label="Imaging cases">
              <TableHeader>
                <TableRow>
                  <TableHead>Case ID</TableHead>
                  <TableHead>Subgroup</TableHead>
                  <TableHead>Shape (S×R×C)</TableHead>
                  <TableHead>Spacing</TableHead>
                  <TableHead>Modalities</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {filteredCases.map((c, idx) => {
                  const mods = Object.entries(c.modalities_present ?? {})
                    .filter(([, ok]) => ok)
                    .map(([k]) => k.toUpperCase());
                  return (
                    <TableRow key={`${c.case_id}-${idx}`}>
                      <TableCell className="font-mono text-[11px] font-medium">
                        {c.case_id}
                      </TableCell>
                      <TableCell>{c.subgroup ?? "—"}</TableCell>
                      <TableCell className="tabular-nums font-mono text-[11px]">
                        {formatShape(c.shape)}
                      </TableCell>
                      <TableCell className="tabular-nums font-mono text-[11px]">
                        {formatSpacing(c.spacing_mm)}
                      </TableCell>
                      <TableCell>
                        <div className="flex flex-wrap gap-1">
                          {mods.length > 0 ? (
                            mods.map((m) => (
                              <Badge key={m} variant="neutral">
                                {m}
                              </Badge>
                            ))
                          ) : (
                            <span className="text-[var(--text-muted)]">—</span>
                          )}
                        </div>
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
      ) : null}
    </div>
  );
}
