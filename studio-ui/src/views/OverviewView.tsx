import { AlertTriangle, ChevronRight, Info } from "lucide-react";
import {
  countFindingsBySeverity,
  formatCount,
  formatDecimal,
  formatPercent,
  formatShape,
  formatSpacing,
  resolveSessionMode,
  sessionModeLabel,
} from "@/lib/format";
import type {
  FindingItem,
  OverviewPayload,
  TabularPayload,
  WorkspaceStatusPayload,
} from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

export interface OverviewViewProps {
  overview: OverviewPayload;
  status: WorkspaceStatusPayload | null;
  tabular: TabularPayload | null;
  findings: FindingItem[];
  cohortAvailable?: boolean;
  discoveryAvailable?: boolean;
  onOpenFindings: () => void;
  onOpenLoadData: () => void;
}

export function OverviewView({
  overview,
  status,
  tabular,
  findings,
  cohortAvailable,
  discoveryAvailable,
  onOpenFindings,
  onOpenLoadData,
}: OverviewViewProps) {
  const mode = resolveSessionMode(overview);
  const hasImaging = mode === "imaging" || mode === "imaging_tabular";
  const showCohortPill = cohortAvailable ?? overview.has_cohort;
  const showDiscoveryPill = discoveryAvailable ?? overview.has_discovery;
  const counts = countFindingsBySeverity(findings);
  const severeCount = counts.critical + counts.error;

  const activeModelDisplay =
    hasImaging && status?.active_model_key && status.active_model_compatible !== false
      ? status.active_model_key
      : null;

  const modalities = Array.isArray(tabular?.modalities) ? tabular.modalities : [];
  const imagingModalityKeys = Array.from(
    new Set(
      overview.cases.flatMap((c) =>
        Object.entries(c.modalities_present ?? {})
          .filter(([, present]) => present)
          .map(([k]) => k.toUpperCase()),
      ),
    ),
  ).sort();

  const kpis: Array<{
    label: string;
    value: string;
    sub?: string;
    pills?: string[];
    mono?: boolean;
  }> = hasImaging
    ? [
        { label: "Imaging Cases", value: formatCount(overview.n_cases) },
        {
          label: "Active Model",
          value: activeModelDisplay ?? "—",
          mono: activeModelDisplay !== null,
        },
        {
          label: "Modalities",
          value: imagingModalityKeys.length > 0 ? String(imagingModalityKeys.length) : "—",
          pills: imagingModalityKeys.length > 0 ? imagingModalityKeys : undefined,
        },
        { label: "Run Manifests", value: formatCount(overview.n_manifests) },
        { label: "Case Manifests", value: formatCount(overview.n_case_manifests) },
        {
          label: "Findings",
          value: formatCount(findings.length),
          sub:
            severeCount > 0
              ? `${severeCount} error/critical`
              : counts.warning > 0
                ? `${counts.warning} warning`
                : "No warnings",
        },
      ]
    : [
        { label: "Samples", value: formatCount(overview.n_tabular_samples) },
        {
          label: "Patients",
          value: formatCount(typeof tabular?.n_patients === "number" ? tabular.n_patients : null),
        },
        {
          label: "Features",
          value: formatCount(
            typeof tabular?.n_features_total === "number" ? tabular.n_features_total : null,
          ),
        },
        {
          label: "Active Model",
          value: "—",
          sub: "Evaluates precomputed score_col or Python-side adapters",
        },
        { label: "Run Manifests", value: formatCount(overview.n_manifests) },
        {
          label: "Findings",
          value: formatCount(findings.length),
          sub:
            severeCount > 0
              ? `${severeCount} error/critical`
              : counts.warning > 0
                ? `${counts.warning} warning`
                : "No warnings",
        },
      ];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <h1
            className="break-words text-lg font-semibold leading-snug tracking-tight text-[var(--text-primary)]"
            title={overview.title}
          >
            {overview.title}
          </h1>
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
            <Badge variant="neutral">{sessionModeLabel(mode)}</Badge>
            {overview.is_synthetic_demo ? (
              <Badge variant="neutral">Synthetic Demo</Badge>
            ) : null}
            {tabular?.format ? (
              <Badge variant="neutral" className="uppercase">
                {tabular.format}
              </Badge>
            ) : null}
            {status?.preset_key ? (
              <Badge variant="neutral" className="font-mono">
                {status.preset_key}
              </Badge>
            ) : null}
          </div>
        </div>
        <Button variant="secondary" size="sm" onClick={onOpenLoadData} className="shrink-0">
          Switch Dataset
        </Button>
      </div>

      {/* KPI Strip */}
      <section
        aria-label="Workspace KPIs"
        className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-6"
      >
        {kpis.map((kpi) => (
          <div
            key={kpi.label}
            className="flex min-w-0 flex-col rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-3"
          >
            <p className="text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
              {kpi.label}
            </p>
            <p
              className={`mt-1 break-words font-semibold text-[var(--text-primary)] tabular-nums ${
                kpi.mono
                  ? "font-mono text-xs leading-snug pt-0.5 [overflow-wrap:anywhere]"
                  : "text-base leading-tight"
              }`}
              title={kpi.value}
            >
              {kpi.value}
            </p>
            {kpi.pills && kpi.pills.length > 0 ? (
              <div className="mt-1.5 flex flex-wrap gap-1" title={kpi.pills.join(", ")}>
                {kpi.pills.map((pill) => (
                  <Badge key={pill} variant="neutral" className="px-1.5 py-0 text-[10px]">
                    {pill}
                  </Badge>
                ))}
              </div>
            ) : null}
            {kpi.sub ? (
              <p
                className="mt-1 break-words text-[10px] leading-snug text-[var(--text-secondary)]"
                title={kpi.sub}
              >
                {kpi.sub}
              </p>
            ) : null}
          </div>
        ))}
      </section>

      <div className="grid items-start gap-4 lg:grid-cols-3">
        {/* Cohort Metadata */}
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Cohort Metadata</CardTitle>
            <Badge variant="neutral">{sessionModeLabel(mode)}</Badge>
          </CardHeader>
          <CardContent>
            <dl className="grid gap-x-6 gap-y-3 sm:grid-cols-2 md:grid-cols-3 text-xs">
              <div>
                <dt className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Session Mode
                </dt>
                <dd className="mt-0.5 font-medium text-[var(--text-primary)]">
                  {sessionModeLabel(mode)}
                </dd>
              </div>
              <div>
                <dt className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Imaging Cases
                </dt>
                <dd className="mt-0.5 font-medium tabular-nums text-[var(--text-primary)]">
                  {formatCount(overview.n_cases)}
                </dd>
              </div>
              <div>
                <dt className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Tabular Samples
                </dt>
                <dd className="mt-0.5 font-medium tabular-nums text-[var(--text-primary)]">
                  {overview.has_tabular ? formatCount(overview.n_tabular_samples) : "—"}
                </dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Cohort Name
                </dt>
                <dd
                  className="mt-0.5 break-words font-medium text-[var(--text-primary)]"
                  title={
                    typeof tabular?.cohort_name === "string" && tabular.cohort_name
                      ? tabular.cohort_name
                      : overview.title
                  }
                >
                  {typeof tabular?.cohort_name === "string" && tabular.cohort_name
                    ? tabular.cohort_name
                    : overview.title}
                </dd>
              </div>
              <div>
                <dt className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Time Unit
                </dt>
                <dd className="mt-0.5 font-medium text-[var(--text-primary)]">
                  {typeof tabular?.time_unit === "string" && tabular.time_unit
                    ? tabular.time_unit
                    : "—"}
                </dd>
              </div>
              <div>
                <dt className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Available Sections
                </dt>
                <dd className="mt-1 flex flex-wrap gap-1">
                  {showCohortPill ? <Badge variant="neutral">Cohort</Badge> : null}
                  {overview.has_analytics ? <Badge variant="neutral">Analytics</Badge> : null}
                  {overview.has_graph ? <Badge variant="neutral">Graph</Badge> : null}
                  {showDiscoveryPill ? <Badge variant="neutral">Discovery</Badge> : null}
                  {overview.has_nlp ? <Badge variant="neutral">NLP</Badge> : null}
                  {!showCohortPill &&
                  !overview.has_analytics &&
                  !overview.has_graph &&
                  !showDiscoveryPill &&
                  !overview.has_nlp ? (
                    <span className="text-[var(--text-muted)]">—</span>
                  ) : null}
                </dd>
              </div>
            </dl>
          </CardContent>
        </Card>

        {/* Findings Summary */}
        <Card>
          <CardHeader>
            <CardTitle>Findings Summary</CardTitle>
            <Button variant="ghost" size="sm" onClick={onOpenFindings}>
              View all
              <ChevronRight className="h-3 w-3" />
            </Button>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex flex-wrap gap-1.5">
              <Badge variant={counts.critical > 0 ? "error" : "neutral"} className="tabular-nums">
                Critical: {counts.critical}
              </Badge>
              <Badge variant={counts.error > 0 ? "error" : "neutral"} className="tabular-nums">
                Error: {counts.error}
              </Badge>
              <Badge variant={counts.warning > 0 ? "warning" : "neutral"} className="tabular-nums">
                Warning: {counts.warning}
              </Badge>
              <Badge variant={counts.info > 0 ? "info" : "neutral"} className="tabular-nums">
                Info: {counts.info}
              </Badge>
            </div>

            {findings.length === 0 ? (
              <p className="text-xs text-[var(--text-secondary)]">
                No warnings or errors emitted for this session.
              </p>
            ) : (
              <ul className="space-y-2">
                {findings.slice(0, 3).map((f, i) => (
                  <li
                    key={`${f.code}-${i}`}
                    className="flex items-start gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 px-2.5 py-2 text-[11px]"
                  >
                    {f.severity === "info" ? (
                      <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--sem-info-text)]" />
                    ) : (
                      <AlertTriangle
                        className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${
                          f.severity === "warning"
                            ? "text-[var(--sem-warning-text)]"
                            : "text-[var(--sem-error-text)]"
                        }`}
                      />
                    )}
                    <div className="min-w-0">
                      <p
                        className="[overflow-wrap:anywhere] font-mono text-[10px] text-[var(--text-secondary)]"
                        title={f.code}
                      >
                        {f.code}
                      </p>
                      <p className="break-words text-[var(--text-primary)]">{f.message}</p>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </CardContent>
        </Card>
      </div>

      {/* Feature Summary Table (UI-M1-01) */}
      {modalities.length > 0 ? (
        <Card>
          <CardHeader>
            <CardTitle>Feature Summary</CardTitle>
            <Badge variant="neutral" className="tabular-nums">
              {modalities.length} {modalities.length === 1 ? "table" : "tables"}
            </Badge>
          </CardHeader>
          <div className="divide-y divide-[var(--border-subtle)]">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Modality / Table</TableHead>
                  <TableHead className="text-right">Features</TableHead>
                  <TableHead className="text-right">Samples</TableHead>
                  <TableHead className="text-right">Overall Missingness</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {modalities.map((mod, idx) => {
                  const modName = mod.name ?? mod.modality ?? `Table ${idx + 1}`;
                  const overallMissing = mod.overall_missing_fraction ?? mod.missing_fraction;
                  return (
                    <TableRow key={`${modName}-${idx}`}>
                      <TableCell className="font-medium break-words">
                        <Badge variant="neutral">{modName}</Badge>
                      </TableCell>
                      <TableCell className="text-right tabular-nums">
                        {formatCount(mod.n_features)}
                      </TableCell>
                      <TableCell className="text-right tabular-nums">
                        {formatCount(mod.n_samples ?? overview.n_tabular_samples)}
                      </TableCell>
                      <TableCell className="text-right tabular-nums">
                        {formatPercent(overallMissing)}
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>

            {modalities.map((mod, idx) => {
              const features = Array.isArray(mod.features) ? mod.features : [];
              if (features.length === 0) return null;
              const modName = mod.name ?? mod.modality ?? `Table ${idx + 1}`;
              return (
                <div key={`features-${modName}-${idx}`} className="space-y-2 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <h4 className="text-xs font-semibold text-[var(--text-primary)]">
                        Descriptive Statistics
                      </h4>
                      <Badge variant="neutral">{modName}</Badge>
                    </div>
                    <Badge variant="neutral" className="tabular-nums">
                      {features.length} {features.length === 1 ? "feature" : "features"}
                    </Badge>
                  </div>
                  <Table aria-label={`${modName} feature statistics`}>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Feature</TableHead>
                        <TableHead>Unit</TableHead>
                        <TableHead className="text-right">Observed</TableHead>
                        <TableHead className="text-right">Missing</TableHead>
                        <TableHead className="text-right">Missing %</TableHead>
                        <TableHead className="text-right">Min</TableHead>
                        <TableHead className="text-right">Median</TableHead>
                        <TableHead className="text-right">Mean</TableHead>
                        <TableHead className="text-right">Std</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {features.map((feat) => (
                        <TableRow key={`${modName}-${feat.name}`}>
                          <TableCell className="font-mono text-[11px] font-medium [overflow-wrap:anywhere]">
                            {feat.name}
                          </TableCell>
                          <TableCell className="text-[var(--text-secondary)]">
                            {feat.unit ?? "—"}
                          </TableCell>
                          <TableCell className="text-right tabular-nums">
                            {formatCount(feat.n_observed)}
                          </TableCell>
                          <TableCell className="text-right tabular-nums">
                            {formatCount(feat.n_missing)}
                          </TableCell>
                          <TableCell className="text-right tabular-nums">
                            {formatPercent(feat.missing_fraction)}
                          </TableCell>
                          <TableCell className="text-right tabular-nums font-mono text-[11px]">
                            {formatDecimal(feat.min, 3)}
                          </TableCell>
                          <TableCell className="text-right tabular-nums font-mono text-[11px]">
                            {formatDecimal(feat.median, 3)}
                          </TableCell>
                          <TableCell className="text-right tabular-nums font-mono text-[11px]">
                            {formatDecimal(feat.mean, 3)}
                          </TableCell>
                          <TableCell className="text-right tabular-nums font-mono text-[11px]">
                            {formatDecimal(feat.std, 3)}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              );
            })}
          </div>
        </Card>
      ) : null}

      {hasImaging && !overview.has_tabular && !overview.is_synthetic_demo ? (
        <Card data-testid="overview-imaging-scope-note">
          <CardHeader>
            <CardTitle>Cohort Scope &amp; Metric Availability</CardTitle>
            <Badge variant="neutral">Imaging-only DICOM session</Badge>
          </CardHeader>
          <CardContent className="grid gap-3 text-xs sm:grid-cols-2">
            <div className="space-y-1">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Available now
              </p>
              <p className="text-[var(--text-secondary)]">
                3-View MPR and Neural Explorer (per-case via the active-case switcher), full-cohort
                imaging case inventory and modality coverage matrix, backend integrity/cluster audit
                in <strong>Cohort &amp; Integrity</strong>, DVH curves when RTSTRUCT + RTDOSE are
                aligned, and cohort segmentation evaluation when GT/SEG masks exist.
              </p>
            </div>
            <div className="space-y-1">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Requires clinical outcomes / labels / predictions
              </p>
              <p className="text-[var(--text-secondary)]">
                Kaplan–Meier survival curves, Harrell C-index, classification ROC/PR, calibration,
                decision curve analysis, multi-site LSO recalibration, failure-mode discovery PCA,
                and clinical NLP span audits require tabular outcomes, predictions, or reports.
              </p>
            </div>
          </CardContent>
        </Card>
      ) : null}

      {hasImaging && overview.cases.length > 0 ? (
        <Card>
          <CardHeader>
            <CardTitle>Imaging Cases</CardTitle>
            <Badge variant="neutral" className="tabular-nums">
              {overview.cases.length} {overview.cases.length === 1 ? "case" : "cases"}
            </Badge>
          </CardHeader>
          <Table>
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
              {overview.cases.map((c) => {
                const mods = Object.entries(c.modalities_present ?? {})
                  .filter(([, ok]) => ok)
                  .map(([k]) => k.toUpperCase());
                return (
                  <TableRow key={c.case_id}>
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
        </Card>
      ) : null}

      {!hasImaging && modalities.length === 0 ? (
        <Card>
          <CardHeader>
            <CardTitle>Feature Summary</CardTitle>
          </CardHeader>
          <CardContent>
            <p className="text-xs text-[var(--text-secondary)]">
              No imaging cases or tabular feature modality tables are loaded in this session.
            </p>
          </CardContent>
        </Card>
      ) : null}
    </div>
  );
}
