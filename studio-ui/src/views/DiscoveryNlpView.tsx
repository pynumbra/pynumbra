import { Loader2, Search } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { fetchDiscovery, fetchInterventions, fetchNlp } from "@/lib/api";
import { formatCount, formatDecimal, formatPercent } from "@/lib/format";
import { CHART_COLORS, ChartFrame, useChartWidth } from "@/components/charts";
import {
  buildLinearTicks,
  DEFAULT_CHART_PADDING,
  finiteBounds,
  formatTick,
  scaleLinear,
} from "@/components/charts/chartUtils";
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
import type {
  DiscoveryPayload,
  InterventionsPayload,
  NlpPayload,
  OverviewPayload,
  RepresentationPoint,
} from "@/lib/types";

export interface DiscoveryNlpViewProps {
  overview: OverviewPayload;
  refreshToken: number;
}

function PcaScatterChart({ points }: { points: RepresentationPoint[] }) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const width = useChartWidth(containerRef, 640);
  const height = 270;
  const pad = DEFAULT_CHART_PADDING;
  const plotW = Math.max(120, width - pad.left - pad.right);
  const plotH = Math.max(120, height - pad.top - pad.bottom);

  const [hovered, setHovered] = useState<RepresentationPoint | null>(null);

  const subgroups = useMemo(() => {
    const s = new Set<string>();
    for (const p of points) s.add(p.subgroup ?? "default");
    return Array.from(s).sort();
  }, [points]);

  if (points.length === 0) {
    return (
      <ChartFrame
        title="Representation PCA Scatter"
        empty
        emptyMessage="No representation PCA points available in this session."
      >
        {null}
      </ChartFrame>
    );
  }

  const [rawXMin, rawXMax] = finiteBounds(
    points.map((p) => p.x),
    -1,
    1,
  );
  const [rawYMin, rawYMax] = finiteBounds(
    points.map((p) => p.y),
    -1,
    1,
  );
  const xPad = Math.max(0.15, (rawXMax - rawXMin) * 0.14);
  const yPad = Math.max(0.15, (rawYMax - rawYMin) * 0.18);
  const xMin = rawXMin - xPad;
  const xMax = rawXMax + xPad;
  const yMin = rawYMin - yPad;
  const yMax = rawYMax + yPad;

  const toX = (v: number) => scaleLinear(v, xMin, xMax, pad.left, pad.left + plotW);
  const toY = (v: number) => scaleLinear(v, yMin, yMax, pad.top + plotH, pad.top);

  const xTicks = buildLinearTicks(xMin, xMax, 5);
  const yTicks = buildLinearTicks(yMin, yMax, 5);

  const legend = subgroups.map((sg, idx) => ({
    label: sg,
    color: CHART_COLORS[idx % CHART_COLORS.length] ?? "var(--chart-1)",
  }));

  // Deterministic presentation-only label stagger to prevent overlapping text
  const placedLabels: Array<{ x: number; y: number; text: string; color: string; anchor: "start" | "end" }> = [];
  const labelBoxes: Array<{ x0: number; y0: number; x1: number; y1: number }> = [];

  const positionedPoints = points.map((p) => {
    const px = toX(p.x);
    const py = toY(p.y);
    const sgIdx = Math.max(0, subgroups.indexOf(p.subgroup ?? "default"));
    const color = CHART_COLORS[sgIdx % CHART_COLORS.length] ?? "var(--chart-1)";
    const labelW = p.case_id.length * 6.2;
    const anchor: "start" | "end" = px > pad.left + plotW * 0.72 ? "end" : "start";
    let lx = anchor === "end" ? px - 9 : px + 9;
    let ly = py - 4;
    const offsets = [0, 14, -14, 26, -26];
    for (const dy of offsets) {
      const candY = py - 4 + dy;
      const x0 = anchor === "end" ? lx - labelW : lx;
      const x1 = x0 + labelW;
      const y0 = candY - 10;
      const y1 = candY + 3;
      const collides = labelBoxes.some(
        (b) => !(x1 < b.x0 - 2 || x0 > b.x1 + 2 || y1 < b.y0 - 1 || y0 > b.y1 + 1),
      );
      if (!collides && y0 >= pad.top && y1 <= pad.top + plotH) {
        ly = candY;
        labelBoxes.push({ x0, y0, x1, y1 });
        break;
      }
    }
    placedLabels.push({ x: lx, y: ly, text: p.case_id, color, anchor });
    return { p, px, py, color };
  });

  return (
    <ChartFrame
      title="Representation PCA Scatter"
      description={`${formatCount(points.length)} cases (presentation label collision-avoidance)`}
      width={width}
      height={height}
      containerRef={containerRef}
      legend={legend}
      readout={
        hovered ? (
          <span>
            <strong className="font-mono">{hovered.case_id}</strong>
            {hovered.subgroup ? ` (${hovered.subgroup})` : ""} — PC1:{" "}
            {formatDecimal(hovered.x, 3)}, PC2: {formatDecimal(hovered.y, 3)}
            {hovered.dice != null ? ` · Dice: ${formatDecimal(hovered.dice, 3)}` : ""}
            {hovered.error_score != null ? ` · Error: ${formatDecimal(hovered.error_score, 3)}` : ""}
          </span>
        ) : (
          <span className="text-[var(--text-muted)]">
            Hover or Tab to a case point to inspect coordinates, Dice, and error score.
          </span>
        )
      }
    >
      {yTicks.map((t) => (
        <g key={`py-${t}`}>
          <line x1={pad.left} x2={pad.left + plotW} y1={toY(t)} y2={toY(t)} stroke="var(--chart-grid)" strokeWidth="1" />
          <text x={pad.left - 8} y={toY(t) + 3.5} textAnchor="end" fill="var(--chart-axis)" fontSize="10" className="tabular-nums">
            {formatTick(t, 2)}
          </text>
        </g>
      ))}
      {xTicks.map((t) => (
        <g key={`px-${t}`}>
          <line x1={toX(t)} x2={toX(t)} y1={pad.top} y2={pad.top + plotH} stroke="var(--chart-grid)" strokeWidth="1" />
          <text x={toX(t)} y={pad.top + plotH + 15} textAnchor="middle" fill="var(--chart-axis)" fontSize="10" className="tabular-nums">
            {formatTick(t, 2)}
          </text>
        </g>
      ))}
      <line x1={pad.left} x2={pad.left} y1={pad.top} y2={pad.top + plotH} stroke="var(--chart-axis)" strokeWidth="1" />
      <line x1={pad.left} x2={pad.left + plotW} y1={pad.top + plotH} y2={pad.top + plotH} stroke="var(--chart-axis)" strokeWidth="1" />
      <text x={pad.left + plotW / 2} y={height - 6} textAnchor="middle" fill="var(--text-secondary)" fontSize="11">
        PC1
      </text>
      <text transform={`translate(14, ${pad.top + plotH / 2}) rotate(-90)`} textAnchor="middle" fill="var(--text-secondary)" fontSize="11">
        PC2
      </text>

      {positionedPoints.map(({ p, px, py, color }) => {
        const isHot = hovered?.case_id === p.case_id;
        return (
          <circle
            key={p.case_id}
            cx={px}
            cy={py}
            r={isHot ? 6.5 : 5}
            fill={color}
            stroke={isHot ? "var(--text-primary)" : "var(--bg-surface)"}
            strokeWidth={isHot ? 2.5 : 1.5}
            tabIndex={0}
            aria-label={`${p.case_id}: PC1 ${formatDecimal(p.x, 3)}, PC2 ${formatDecimal(p.y, 3)}${p.dice != null ? `, Dice ${formatDecimal(p.dice, 3)}` : ""}`}
            className="cursor-pointer"
            onMouseEnter={() => setHovered(p)}
            onFocus={() => setHovered(p)}
            onMouseLeave={() => setHovered(null)}
            onBlur={() => setHovered(null)}
          />
        );
      })}
      {placedLabels.map((lbl, idx) => (
        <text
          key={`lbl-${idx}`}
          x={lbl.x}
          y={lbl.y}
          textAnchor={lbl.anchor}
          fontSize="10"
          fill="var(--text-secondary)"
          className="pointer-events-none font-mono"
        >
          {lbl.text}
        </text>
      ))}
    </ChartFrame>
  );
}

export function DiscoveryNlpView({ overview, refreshToken }: DiscoveryNlpViewProps) {
  const [discovery, setDiscovery] = useState<DiscoveryPayload | null>(null);
  const [interventions, setInterventions] = useState<InterventionsPayload | null>(null);
  const [nlp, setNlp] = useState<NlpPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setErrorMsg(null);
    Promise.all([fetchDiscovery(), fetchInterventions(), fetchNlp()])
      .then(([d, iv, n]) => {
        if (cancelled) return;
        setDiscovery(d);
        setInterventions(iv);
        setNlp(n);
        setLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setErrorMsg(err instanceof Error ? err.message : "Failed to load Discovery & NLP payloads.");
        setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [refreshToken]);

  const fd = discovery?.failure_discovery ?? null;
  const pcaPoints = discovery?.representation_points ?? [];
  const modCols = discovery?.modality_columns ?? [];
  const modMatrix = discovery?.modality_matrix ?? [];
  const modAblation = interventions?.modality_ablation ?? null;
  const modAblationMeta = interventions?.modality_ablation_meta ?? null;

  const ablationEntries = useMemo(() => {
    if (!modAblation) return [];
    if (Array.isArray(modAblation.entries)) return modAblation.entries;
    if (Array.isArray(modAblation.dropped_modalities)) return modAblation.dropped_modalities;
    if (Array.isArray(modAblation.modalities)) return modAblation.modalities;
    return [];
  }, [modAblation]);

  const hasAny = Boolean(fd || pcaPoints.length > 0 || modCols.length > 0 || modAblation || nlp);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
              Discovery &amp; NLP
            </h1>
            {overview.is_synthetic_demo ? <Badge variant="neutral">SYNTHETIC DEMO</Badge> : null}
          </div>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
            Reference-fit PCA representations, failure-mode clusters with bootstrap ARI stability,
            modality coverage &amp; ablation provenance, and privacy-safe clinical NLP claim audits.
          </p>
        </div>
      </div>

      {errorMsg ? (
        <div
          role="alert"
          className="rounded-md border border-[var(--sem-error-border)] bg-[var(--sem-error-bg)] px-3 py-2 text-xs text-[var(--sem-error-text)]"
        >
          {errorMsg}
        </div>
      ) : null}

      {loading ? (
        <Card>
          <CardContent className="flex items-center gap-2 p-6 text-xs text-[var(--text-secondary)]">
            <Loader2 className="h-4 w-4 animate-spin" />
            <span>Loading Discovery &amp; NLP payloads…</span>
          </CardContent>
        </Card>
      ) : !hasAny ? (
        <Card>
          <CardContent className="flex flex-col items-start gap-2 p-6 text-xs text-[var(--text-secondary)]">
            <div className="flex items-center gap-2 font-medium text-[var(--text-primary)]">
              <Search className="h-4 w-4 text-[var(--text-muted)]" />
              <span>No discovery, representation PCA, or clinical NLP audit data in this session</span>
            </div>
            <p>
              Tabular-only cohorts (such as cBioPortal JSON studies) omit imaging representation
              clusters and clinical note span audits unless computed externally and attached to a
              session.
            </p>
          </CardContent>
        </Card>
      ) : (
        <>
          {overview.n_cases > 0 && !fd && pcaPoints.length === 0 && !nlp ? (
            <Card data-testid="discovery-imaging-scope-note">
              <CardHeader>
                <CardTitle>Discovery Scope &amp; Prerequisites</CardTitle>
                <Badge variant="neutral">Imaging-only cohort</Badge>
              </CardHeader>
              <CardContent className="text-xs text-[var(--text-secondary)]">
                Showing modality coverage across all {formatCount(overview.n_cases)} loaded imaging{" "}
                {overview.n_cases === 1 ? "case" : "cases"}. Failure-mode clustering, PCA
                representation scatter plots, and clinical NLP span provenance audits require model
                embeddings/predictions with error scores or clinical document extraction outputs.
              </CardContent>
            </Card>
          ) : null}

          {/* PCA Scatter */}
          {pcaPoints.length > 0 ? (
            <Card>
              <CardHeader>
                <CardTitle>Representation Space (PCA)</CardTitle>
                <Badge variant="neutral" className="tabular-nums">
                  {formatCount(pcaPoints.length)} cases
                </Badge>
              </CardHeader>
              <CardContent>
                <PcaScatterChart points={pcaPoints} />
              </CardContent>
            </Card>
          ) : null}

          {/* Failure-Mode Clusters & Enrichments */}
          {fd ? (
            <Card>
              <CardHeader className="flex-wrap">
                <div className="flex flex-wrap items-center gap-2">
                  <CardTitle>Failure-Mode Discovery</CardTitle>
                  <Badge variant="neutral" className="tabular-nums">
                    {formatCount(fd.n_failure_cases)} / {formatCount(fd.n_cases)} failures (thr={" "}
                    {formatDecimal(fd.failure_threshold, 3)})
                  </Badge>
                  {fd.mean_bootstrap_ari != null ? (
                    <Badge variant={fd.stability_passed ? "pass" : "warning"} className="tabular-nums">
                      Mean ARI: {formatDecimal(fd.mean_bootstrap_ari, 3)}
                      {fd.bootstrap_ari_std != null ? ` ± ${formatDecimal(fd.bootstrap_ari_std, 3)}` : ""}
                      {fd.min_stability_ari != null ? ` (min ${formatDecimal(fd.min_stability_ari, 2)})` : ""}
                    </Badge>
                  ) : null}
                </div>
              </CardHeader>
              <CardContent className="space-y-4">
                {fd.findings.length > 0 ? <FindingsBannerList findings={fd.findings} compact /> : null}

                <div className="grid gap-4 lg:grid-cols-2">
                  <div className="space-y-1.5">
                    <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                      Clusters ({formatCount(fd.n_clusters)})
                    </h4>
                    <Table aria-label="Failure mode clusters">
                      <TableHeader>
                        <TableRow>
                          <TableHead>Cluster</TableHead>
                          <TableHead className="text-right">Cases</TableHead>
                          <TableHead className="text-right">Mean Err</TableHead>
                          <TableHead>Case IDs</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {fd.clusters.map((cl) => (
                          <TableRow key={cl.cluster_id}>
                            <TableCell className="font-mono text-[11px]">#{cl.cluster_id}</TableCell>
                            <TableCell className="text-right tabular-nums">{formatCount(cl.n_cases)}</TableCell>
                            <TableCell className="text-right font-mono text-[11px] tabular-nums">
                              {formatDecimal(cl.mean_error, 3)}
                            </TableCell>
                            <TableCell className="font-mono text-[11px]">{cl.case_ids.join(", ")}</TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </div>

                  {fd.enrichments.length > 0 ? (
                    <div className="space-y-1.5">
                      <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                        Factor Enrichments (Exploratory)
                      </h4>
                      <Table aria-label="Failure factor enrichments">
                        <TableHeader>
                          <TableRow>
                            <TableHead>Factor / Level</TableHead>
                            <TableHead className="text-right">Rate</TableHead>
                            <TableHead className="text-right">RR</TableHead>
                            <TableHead className="text-right">p-value</TableHead>
                          </TableRow>
                        </TableHeader>
                        <TableBody>
                          {fd.enrichments.map((en, i) => (
                            <TableRow key={`${en.factor_name}-${en.level}-${i}`}>
                              <TableCell className="font-mono text-[11px]">
                                {en.factor_name}={en.level}
                              </TableCell>
                              <TableCell className="text-right tabular-nums">
                                {formatCount(en.n_failures)}/{formatCount(en.n_cases)} (
                                {formatPercent(en.failure_rate)})
                              </TableCell>
                              <TableCell className="text-right font-mono text-[11px] tabular-nums">
                                {formatDecimal(en.relative_risk, 2)}
                              </TableCell>
                              <TableCell className="text-right font-mono text-[11px] tabular-nums">
                                {formatDecimal(en.permutation_p_value, 3)}
                              </TableCell>
                            </TableRow>
                          ))}
                        </TableBody>
                      </Table>
                    </div>
                  ) : null}
                </div>
              </CardContent>
            </Card>
          ) : null}

          {/* Modality Coverage Matrix & Modality Ablation */}
          <div className="grid gap-4 xl:grid-cols-2">
            {modCols.length > 0 && modMatrix.length > 0 ? (
              <Card>
                <CardHeader>
                  <CardTitle>Modality Coverage Matrix</CardTitle>
                  <Badge variant="neutral" className="tabular-nums">
                    {modMatrix.length} cases × {modCols.length} modalities
                  </Badge>
                </CardHeader>
                <CardContent>
                  <Table aria-label="Modality coverage matrix" stickyHeader maxHeight="280px">
                    <TableHeader>
                      <TableRow>
                        <TableHead>Case</TableHead>
                        {modCols.map((col) => (
                          <TableHead key={col} className="text-center">
                            {col}
                          </TableHead>
                        ))}
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {modMatrix.map((row) => (
                        <TableRow key={row.case_id}>
                          <TableCell className="font-mono text-[11px] font-medium">
                            {row.case_id}
                          </TableCell>
                          {modCols.map((col) => {
                            const present = Boolean(row.modalities[col]);
                            return (
                              <TableCell key={col} className="text-center">
                                <Badge variant={present ? "pass" : "warning"}>
                                  {present ? "PRESENT" : "MISSING"}
                                </Badge>
                              </TableCell>
                            );
                          })}
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </CardContent>
              </Card>
            ) : null}

            {modAblation ? (
              <Card>
                <CardHeader className="flex-wrap">
                  <CardTitle>
                    {modAblationMeta?.case_id
                      ? `Single-Case Modality Ablation (${modAblationMeta.case_id}${modAblationMeta.target_name ? ` · ${modAblationMeta.target_name}` : ""})`
                      : "Modality Ablation"}
                  </CardTitle>
                  {modAblationMeta?.is_heuristic || modAblationMeta?.is_synthetic_demo ? (
                    <Badge variant="warning">SYNTHETIC DEMO · HEURISTIC FORMULA</Badge>
                  ) : null}
                </CardHeader>
                <CardContent className="space-y-3">
                  {modAblationMeta ? (
                    <p className="text-[11px] text-[var(--text-secondary)]">
                      Scope: <code>{modAblationMeta.scope ?? "unknown"}</code> · Baseline:{" "}
                      <span className="font-mono tabular-nums">
                        {formatDecimal(modAblationMeta.baseline_score ?? modAblation.baseline_score, 3)}
                      </span>
                      {modAblationMeta.target_unit ? ` ${modAblationMeta.target_unit}` : ""}
                      {modAblationMeta.note ? ` — ${modAblationMeta.note}` : ""}
                    </p>
                  ) : null}
                  {ablationEntries.length > 0 ? (
                    <Table aria-label="Modality ablation summary">
                      <TableHeader>
                        <TableRow>
                          <TableHead>Modality</TableHead>
                          <TableHead>Status</TableHead>
                          <TableHead className="text-right">Ablated Score</TableHead>
                          <TableHead className="text-right">Delta</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {ablationEntries.map((entry, idx) => {
                          const modName = String(
                            entry.modality ?? entry.dropped_modality ?? `entry_${idx}`,
                          );
                          const statusLabel =
                            typeof entry.status === "string" && entry.status
                              ? entry.status
                              : "ablated";
                          const abScore =
                            typeof entry.ablated_score === "number" ? entry.ablated_score : null;
                          const delta =
                            typeof entry.score_delta === "number"
                              ? entry.score_delta
                              : typeof entry.delta === "number"
                                ? entry.delta
                                : null;
                          return (
                            <TableRow key={`${modName}-${idx}`}>
                              <TableCell className="font-mono text-[11px]">{modName}</TableCell>
                              <TableCell>
                                <Badge
                                  variant={statusLabel === "already_missing" ? "warning" : "neutral"}
                                  className="font-mono"
                                >
                                  {statusLabel}
                                </Badge>
                              </TableCell>
                              <TableCell className="text-right font-mono text-[11px] tabular-nums">
                                {formatDecimal(abScore, 3)}
                              </TableCell>
                              <TableCell className="text-right font-mono text-[11px] tabular-nums">
                                {formatDecimal(delta, 3)}
                              </TableCell>
                            </TableRow>
                          );
                        })}
                      </TableBody>
                    </Table>
                  ) : (
                    <pre className="max-h-40 overflow-auto rounded border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2 font-mono text-[10px] text-[var(--text-secondary)]">
                      {JSON.stringify(modAblation, null, 2)}
                    </pre>
                  )}
                  {modAblation.findings && modAblation.findings.length > 0 ? (
                    <FindingsBannerList findings={modAblation.findings} compact />
                  ) : null}
                </CardContent>
              </Card>
            ) : null}
          </div>

          {/* Clinical NLP Extraction Audit */}
          {nlp ? (
            <Card>
              <CardHeader className="flex-wrap">
                <div className="flex flex-wrap items-center gap-2">
                  <CardTitle>Clinical NLP Claim &amp; Span Provenance Audit</CardTitle>
                  <Badge variant="neutral">Privacy-safe (no raw text emitted)</Badge>
                </div>
                <Badge variant="neutral" className="tabular-nums">
                  {formatCount(nlp.n_claims_evaluated)} claims / {formatCount(nlp.n_records)} records
                </Badge>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  {[
                    { label: "Selective Accuracy", value: formatPercent(nlp.selective_accuracy) },
                    { label: "Evidence Grounding", value: formatPercent(nlp.evidence_grounding_rate) },
                    { label: "Abstention Rate", value: formatPercent(nlp.abstention_rate) },
                    {
                      label: "Hallucinated Citations",
                      value: formatPercent(nlp.hallucinated_citation_rate),
                      warn: (nlp.n_spans_hallucinated ?? 0) > 0,
                    },
                  ].map((m) => (
                    <div
                      key={m.label}
                      className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2"
                    >
                      <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                        {m.label}
                      </p>
                      <p
                        className={`mt-0.5 font-mono text-sm font-semibold tabular-nums ${
                          m.warn ? "text-[var(--sem-warning-text)]" : "text-[var(--text-primary)]"
                        }`}
                      >
                        {m.value}
                      </p>
                    </div>
                  ))}
                </div>

                {Object.keys(nlp.field_metrics).length > 0 ? (
                  <div className="max-w-2xl">
                    <Table aria-label="Clinical NLP field metrics">
                      <TableHeader>
                        <TableRow>
                          <TableHead>Field</TableHead>
                          <TableHead className="text-right">Answered</TableHead>
                          <TableHead className="text-right">Abstained</TableHead>
                          <TableHead className="text-right">Grounding</TableHead>
                          <TableHead className="text-right">Hallucination</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {Object.values(nlp.field_metrics)
                          .sort((a, b) => a.field_name.localeCompare(b.field_name))
                          .map((fm) => (
                            <TableRow key={fm.field_name}>
                              <TableCell className="font-mono text-[11px] font-medium">
                                {fm.field_name}
                              </TableCell>
                              <TableCell className="text-right tabular-nums">
                                {formatCount(fm.n_answered)}
                              </TableCell>
                              <TableCell className="text-right tabular-nums">
                                {formatCount(fm.n_abstained)}
                              </TableCell>
                              <TableCell className="text-right font-mono text-[11px] tabular-nums">
                                {formatPercent(fm.grounding_rate)}
                              </TableCell>
                              <TableCell className="text-right font-mono text-[11px] tabular-nums">
                                {formatPercent(fm.hallucination_rate)}
                              </TableCell>
                            </TableRow>
                          ))}
                      </TableBody>
                    </Table>
                  </div>
                ) : null}

                {nlp.claim_audits.length > 0 ? (
                  <Table aria-label="Evidence span claim audit" stickyHeader maxHeight="260px">
                    <TableHeader>
                      <TableRow>
                        <TableHead>Case ID</TableHead>
                        <TableHead>Doc ID</TableHead>
                        <TableHead>Field</TableHead>
                        <TableHead>Span Status</TableHead>
                        <TableHead className="text-right">Offsets</TableHead>
                        <TableHead>Doc SHA-256</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {nlp.claim_audits.map((cl, idx) => (
                        <TableRow key={`${cl.case_id}-${cl.field_name}-${idx}`}>
                          <TableCell className="font-mono text-[11px]">{cl.case_id}</TableCell>
                          <TableCell className="font-mono text-[11px]">{cl.doc_id ?? "—"}</TableCell>
                          <TableCell className="font-mono text-[11px]">{cl.field_name}</TableCell>
                          <TableCell>
                            <Badge
                              variant={
                                cl.span_status === "exact_substring"
                                  ? "pass"
                                  : cl.span_status === "abstained"
                                    ? "neutral"
                                    : "warning"
                              }
                              className="font-mono"
                            >
                              {cl.span_status}
                            </Badge>
                          </TableCell>
                          <TableCell className="text-right font-mono text-[11px] tabular-nums">
                            {cl.start != null && cl.end != null ? `[${cl.start}, ${cl.end})` : "—"}
                          </TableCell>
                          <TableCell className="font-mono text-[10px] text-[var(--text-muted)]">
                            {cl.doc_sha256 ? `${cl.doc_sha256.slice(0, 12)}…` : "—"}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                ) : null}
                {nlp.findings && nlp.findings.length > 0 ? (
                  <FindingsBannerList findings={nlp.findings} compact />
                ) : null}
              </CardContent>
            </Card>
          ) : null}
        </>
      )}
    </div>
  );
}
