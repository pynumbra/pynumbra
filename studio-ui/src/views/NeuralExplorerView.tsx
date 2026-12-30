import {
  AlertTriangle,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Layers,
  Loader2,
  Play,
} from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import {
  ablateChannels,
  fetchExplorerLayer,
  fetchExplorerOverview,
  multimodalProbe,
  occludeRegion,
  runModelOnCase,
} from "@/lib/api";
import { formatDecimal, formatPercent, formatShape } from "@/lib/format";
import { renderScalarMapToCanvas, sampleColormap, type ColormapName } from "@/lib/mprCanvas";
import type {
  AvailableModel,
  CaseSummary,
  ExecutedGraphPayload,
  ExplorerAblationPayload,
  ExplorerLayerMapsPayload,
  ExplorerLayerSummary,
  ExplorerMultimodalProbePayload,
  ExplorerOcclusionPayload,
  ExplorerOverviewPayload,
  OverviewPayload,
  WorkspaceStatusPayload,
} from "@/lib/types";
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

export interface NeuralExplorerViewProps {
  overview: OverviewPayload;
  status: WorkspaceStatusPayload | null;
  hasImaging: boolean;
  datasetReloadToken?: number;
  onOpenLoadData: () => void;
  onWorkspaceUpdated?: () => Promise<void>;
}

function formatScaleBound(value: number): string {
  if (!Number.isFinite(value)) return "—";
  const abs = Math.abs(value);
  if (abs === 0) return "0";
  if (abs >= 100) return formatDecimal(value, 0);
  if (abs >= 1) return formatDecimal(value, 2);
  if (abs >= 0.01) return formatDecimal(value, 3);
  return value.toExponential(1);
}

function colormapGradient(colormap: ColormapName): string {
  const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => {
    const [r, g, b] = sampleColormap(colormap, t);
    return `rgb(${r}, ${g}, ${b}) ${Math.round(t * 100)}%`;
  });
  return `linear-gradient(to right, ${stops.join(", ")})`;
}

function truncateGraphLabel(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  if (maxChars <= 1) return "…";
  return `${text.slice(0, maxChars - 1)}…`;
}

function ScalarCanvas({
  grid,
  label,
  vmin,
  vmax,
  colormap = "viridis",
  className = "",
}: {
  grid: number[][];
  label: string;
  vmin: number;
  vmax: number;
  colormap?: ColormapName;
  className?: string;
}) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    if (ref.current && grid.length > 0) {
      renderScalarMapToCanvas(ref.current, grid, { vmin, vmax, colormap });
    }
  }, [grid, vmin, vmax, colormap]);

  return (
    <div className={`space-y-1 ${className}`}>
      <canvas
        ref={ref}
        aria-label={label}
        className="block h-28 w-full rounded border border-[var(--border-subtle)] bg-black object-contain"
        style={{ imageRendering: "pixelated" }}
      />
      <div className="space-y-0.5" data-testid="scalar-colorbar">
        <div
          aria-hidden="true"
          className="h-1.5 w-full rounded-sm border border-[var(--border-subtle)]"
          style={{ background: colormapGradient(colormap) }}
        />
        <div className="flex items-center justify-between gap-1 font-mono text-[9px] leading-none text-[var(--text-muted)] tabular-nums">
          <span data-testid="scalar-colorbar-vmin">{formatScaleBound(vmin)}</span>
          <span data-testid="scalar-colorbar-vmax">{formatScaleBound(vmax)}</span>
        </div>
      </div>
      <p className="truncate text-center text-[10px] text-[var(--text-muted)]">{label}</p>
    </div>
  );
}

function ExecutedGraphSvg({
  graph,
  layers = [],
  selectedLayer = "",
  controlsEnabled = false,
  onSelectLayer,
}: {
  graph: ExecutedGraphPayload;
  layers?: ExplorerLayerSummary[];
  selectedLayer?: string;
  controlsEnabled?: boolean;
  onSelectLayer?: (layerName: string) => void;
}) {
  const [showMermaid, setShowMermaid] = useState(false);
  const rawClipPrefix = useId();
  const clipPrefix = useMemo(() => rawClipPrefix.replace(/[^a-zA-Z0-9_-]/g, ""), [rawClipPrefix]);
  const reusedSet = useMemo(() => new Set(graph.reused_modules), [graph.reused_modules]);
  const inspectableMaps = useMemo(() => {
    const byNodeId = new Map<string, string>();
    const byLayerName = new Map<string, string>();
    for (const layer of layers) {
      if (layer.node_id) byNodeId.set(layer.node_id, layer.layer_name);
      if (layer.layer_name) byLayerName.set(layer.layer_name, layer.layer_name);
    }
    return { byNodeId, byLayerName };
  }, [layers]);

  const layout = useMemo(() => {
    const nodeById = new Map(graph.nodes.map((n) => [n.node_id, n]));
    const allIds = new Set<string>(graph.nodes.map((n) => n.node_id));
    const hasInputNode = graph.edges.some((e) => e.source === "input" && !nodeById.has("input"));
    const hasOutputNode = graph.edges.some((e) => e.target === "output" && !nodeById.has("output"));
    if (hasInputNode) allIds.add("input");
    if (hasOutputNode) allIds.add("output");

    // Derive topological layers strictly from graph.edges (cycle-safe relaxation).
    const layerOf = new Map<string, number>();
    for (const id of allIds) {
      layerOf.set(id, 0);
    }
    const maxIters = Math.max(1, allIds.size);
    for (let iter = 0; iter < maxIters; iter++) {
      let changed = false;
      for (const edge of graph.edges) {
        if (!allIds.has(edge.source) || !allIds.has(edge.target)) continue;
        if (edge.source === edge.target) continue;
        const srcLayer = layerOf.get(edge.source) ?? 0;
        const tgtLayer = layerOf.get(edge.target) ?? 0;
        if (srcLayer + 1 > tgtLayer) {
          layerOf.set(edge.target, srcLayer + 1);
          changed = true;
        }
      }
      if (!changed) break;
    }

    let maxModuleLayer = 0;
    for (const n of graph.nodes) {
      maxModuleLayer = Math.max(maxModuleLayer, layerOf.get(n.node_id) ?? 0);
    }
    if (hasOutputNode) {
      layerOf.set("output", Math.max(layerOf.get("output") ?? 0, maxModuleLayer + 1));
    }

    // Group nodes into columns by topological layer, preserving execution order.
    const columns = new Map<number, string[]>();
    const orderedIds = [
      ...(hasInputNode ? ["input"] : []),
      ...graph.nodes.map((n) => n.node_id),
      ...(hasOutputNode ? ["output"] : []),
    ];
    for (const id of orderedIds) {
      const col = layerOf.get(id) ?? 0;
      const list = columns.get(col) ?? [];
      list.push(id);
      columns.set(col, list);
    }

    const sortedColKeys = Array.from(columns.keys()).sort((a, b) => a - b);
    const colIndexMap = new Map<number, number>();
    sortedColKeys.forEach((k, idx) => colIndexMap.set(k, idx));

    const nodeW = 126;
    const nodeH = 54;
    const virtualW = 48;
    const virtualH = 30;
    const colGap = 22;
    const rowGap = 16;
    const padX = 10;
    const padY = 18;

    const maxRows = Math.max(1, ...Array.from(columns.values()).map((c) => c.length));
    const colWidths = sortedColKeys.map((k) => {
      const list = columns.get(k) ?? [];
      return list.every((id) => !nodeById.has(id)) ? virtualW : nodeW;
    });
    const colX: number[] = [];
    let cursorX = padX;
    for (const w of colWidths) {
      colX.push(cursorX);
      cursorX += w + colGap;
    }

    const contentH = maxRows * nodeH + Math.max(0, maxRows - 1) * rowGap;
    const totalH = Math.max(96, contentH + padY * 2);
    const totalW = Math.max(360, cursorX - colGap + padX);

    const rects = new Map<
      string,
      { id: string; x: number; y: number; w: number; h: number; isVirtual: boolean }
    >();
    for (const colKey of sortedColKeys) {
      const ci = colIndexMap.get(colKey) ?? 0;
      const list = columns.get(colKey) ?? [];
      const colH =
        list.reduce((acc, id) => acc + (nodeById.has(id) ? nodeH : virtualH), 0) +
        Math.max(0, list.length - 1) * rowGap;
      let cursorY = padY + (contentH - colH) / 2;
      const colW = colWidths[ci] ?? nodeW;
      for (const id of list) {
        const isVirtual = !nodeById.has(id);
        const w = isVirtual ? virtualW : nodeW;
        const h = isVirtual ? virtualH : nodeH;
        const x = (colX[ci] ?? padX) + (colW - w) / 2;
        rects.set(id, { id, x, y: cursorY, w, h, isVirtual });
        cursorY += h + rowGap;
      }
    }

    return { nodeById, rects, totalW, totalH };
  }, [graph]);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-1.5">
        <Badge variant="neutral" className="font-mono">
          {graph.trace_method}
        </Badge>
        <Badge variant={graph.fx_traceable ? "pass" : "warning"}>
          {graph.fx_traceable ? "torch.fx traceable" : "Dynamic control flow (hook trace)"}
        </Badge>
        {graph.reused_modules.length > 0 ? (
          <Badge
            variant="neutral"
            className="font-mono border-[var(--accent)]/60"
            data-testid="reused-modules-badge"
          >
            <span
              className="h-2 w-2 rounded-full border border-[var(--accent)] bg-[var(--accent)]/30"
              aria-hidden="true"
            />
            <span>Reused: {graph.reused_modules.join(", ")}</span>
          </Badge>
        ) : null}
        {graph.unexecuted_modules.length > 0 ? (
          <Badge variant="warning" className="font-mono">
            Unexecuted: {graph.unexecuted_modules.join(", ")}
          </Badge>
        ) : null}
        {graph.mermaid ? (
          <Button
            size="xs"
            variant="ghost"
            onClick={() => setShowMermaid((v) => !v)}
            className="ml-auto"
          >
            {showMermaid ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            Mermaid
          </Button>
        ) : null}
      </div>

      {controlsEnabled && layers.length > 0 && onSelectLayer ? (
        <p className="text-[11px] text-[var(--text-secondary)]" data-testid="graph-click-hint">
          Click any inspectable node (or press <kbd className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-1 font-mono text-[10px]">Enter</kbd> / <kbd className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-1 font-mono text-[10px]">Space</kbd>) to load its feature maps below.
        </p>
      ) : null}

      <div className="overflow-x-auto rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 p-3">
        <svg
          width={layout.totalW}
          height={layout.totalH}
          viewBox={`0 0 ${layout.totalW} ${layout.totalH}`}
          role="img"
          aria-label={`Executed computation graph for ${graph.model_name}`}
        >
          <defs>
            <marker
              id="graph-arrow"
              markerWidth="8"
              markerHeight="8"
              refX="7"
              refY="3"
              orient="auto"
            >
              <path d="M0,0 L0,6 L7,3 z" fill="var(--chart-axis)" />
            </marker>
          </defs>

          {/* Render directed edges strictly from graph.edges (never fabricated sequentially) */}
          {graph.edges.map((edge, idx) => {
            const src = layout.rects.get(edge.source);
            const tgt = layout.rects.get(edge.target);
            if (!src || !tgt) return null;
            const x1 = src.x + src.w;
            const y1 = src.y + src.h / 2;
            const x2 = tgt.x - 2;
            const y2 = tgt.y + tgt.h / 2;
            const dx = Math.max(12, Math.abs(x2 - x1) * 0.45);
            const d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2 - dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
            return (
              <path
                key={`edge-${edge.source}-${edge.target}-${idx}`}
                d={d}
                fill="none"
                stroke="var(--chart-axis)"
                strokeWidth="1.5"
                markerEnd="url(#graph-arrow)"
                data-edge-source={edge.source}
                data-edge-target={edge.target}
              >
                <title>
                  {edge.source} → {edge.target} ({formatShape(edge.tensor_shape)})
                </title>
              </path>
            );
          })}

          {/* Render virtual input/output pills and module nodes */}
          {Array.from(layout.rects.values()).map((rect) => {
            if (rect.isVirtual) {
              return (
                <g key={rect.id} data-node-id={rect.id} data-clickable="false">
                  <rect
                    x={rect.x}
                    y={rect.y}
                    width={rect.w}
                    height={rect.h}
                    rx={rect.h / 2}
                    fill="var(--bg-surface)"
                    stroke="var(--border-strong)"
                    strokeWidth="1"
                  />
                  <text
                    x={rect.x + rect.w / 2}
                    y={rect.y + rect.h / 2 + 3.5}
                    textAnchor="middle"
                    fontSize="10"
                    fontWeight="600"
                    fill="var(--text-secondary)"
                    className="font-mono"
                  >
                    {rect.id === "input" ? "Input" : "Output"}
                  </text>
                </g>
              );
            }
            const node = layout.nodeById.get(rect.id);
            if (!node) return null;
            const isReused = reusedSet.has(node.module_name);
            const inspectableLayer =
              controlsEnabled && onSelectLayer
                ? (inspectableMaps.byNodeId.get(node.node_id) ??
                  inspectableMaps.byLayerName.get(node.module_name) ??
                  null)
                : null;
            const isInteractive = inspectableLayer !== null;
            const isSelected = isInteractive && selectedLayer === inspectableLayer;
            const outShape = node.output_shapes[0] ? formatShape(node.output_shapes[0]) : "—";
            const titleLine = `#${node.execution_order} ${node.module_name}`;
            const typeLine = `${node.module_type}${isReused ? ` (call ${node.call_index})` : ""}`;
            const fullTooltip = isInteractive
              ? `${titleLine} · ${typeLine} · ${outShape} — Click to inspect feature maps`
              : `${titleLine} · ${typeLine} · ${outShape} — Not inspectable`;
            const clipId = `graph-node-clip-${clipPrefix}-${node.execution_order}-${node.call_index}`;
            return (
              <g
                key={node.node_id}
                data-node-id={node.node_id}
                data-clickable={isInteractive ? "true" : "false"}
                data-selected={isSelected ? "true" : "false"}
                role={isInteractive ? "button" : undefined}
                tabIndex={isInteractive ? 0 : undefined}
                aria-label={
                  isInteractive
                    ? `Inspect layer ${inspectableLayer} (${node.module_type})`
                    : undefined
                }
                aria-pressed={isInteractive ? isSelected : undefined}
                onClick={
                  isInteractive && onSelectLayer
                    ? () => onSelectLayer(inspectableLayer)
                    : undefined
                }
                onKeyDown={
                  isInteractive && onSelectLayer
                    ? (e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          onSelectLayer(inspectableLayer);
                        }
                      }
                    : undefined
                }
                className={
                  isInteractive
                    ? "group cursor-pointer focus-visible:outline-none"
                    : "cursor-default"
                }
              >
                <title>{fullTooltip}</title>
                <defs>
                  <clipPath id={clipId}>
                    <rect
                      x={rect.x + 3}
                      y={rect.y + 2}
                      width={Math.max(0, rect.w - 6)}
                      height={Math.max(0, rect.h - 4)}
                      rx="4"
                    />
                  </clipPath>
                </defs>
                <rect
                  x={rect.x}
                  y={rect.y}
                  width={rect.w}
                  height={rect.h}
                  rx="6"
                  fill={
                    isSelected
                      ? "var(--accent-muted)"
                      : isInteractive
                        ? "var(--bg-elevated)"
                        : "var(--bg-surface)"
                  }
                  stroke={
                    isSelected || isReused
                      ? "var(--accent)"
                      : isInteractive
                        ? "var(--border-strong)"
                        : "var(--border-subtle)"
                  }
                  strokeWidth={isSelected ? "2.5" : isReused ? "2" : "1"}
                  strokeDasharray={isInteractive ? undefined : "3 2"}
                  data-reused={isReused ? "true" : "false"}
                  className={
                    isInteractive
                      ? "transition-colors group-hover:fill-[var(--bg-hover)] group-hover:stroke-[var(--accent)] group-focus-visible:stroke-[var(--accent)] group-focus-visible:stroke-[2.5]"
                      : undefined
                  }
                />
                <g clipPath={`url(#${clipId})`}>
                  <text
                    x={rect.x + 6}
                    y={rect.y + 18}
                    fontSize="9.5"
                    fontWeight="600"
                    fill={
                      isSelected
                        ? "var(--accent-text)"
                        : isInteractive
                          ? "var(--text-primary)"
                          : "var(--text-muted)"
                    }
                    className="font-mono"
                    data-testid={`graph-node-label-${node.node_id}`}
                  >
                    {truncateGraphLabel(titleLine, 18)}
                  </text>
                  <text
                    x={rect.x + 6}
                    y={rect.y + 33}
                    fontSize="9.5"
                    fill={isInteractive ? "var(--text-secondary)" : "var(--text-muted)"}
                    data-testid={`graph-node-type-${node.node_id}`}
                  >
                    {truncateGraphLabel(typeLine, 21)}
                  </text>
                  <text
                    x={rect.x + 6}
                    y={rect.y + 46}
                    fontSize="9"
                    fill="var(--text-muted)"
                    className="font-mono"
                    data-testid={`graph-node-shape-${node.node_id}`}
                  >
                    {truncateGraphLabel(outShape, 20)}
                  </text>
                </g>
              </g>
            );
          })}
        </svg>
      </div>

      {showMermaid && graph.mermaid ? (
        <pre className="max-h-56 overflow-auto rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3 font-mono text-[11px] text-[var(--text-secondary)]">
          {graph.mermaid}
        </pre>
      ) : null}
    </div>
  );
}

function sliceRange(grid: number[][] | null | undefined, symmetric = false): [number, number] {
  if (!grid || grid.length === 0) return [0, 1];
  let lo = Number.POSITIVE_INFINITY;
  let hi = Number.NEGATIVE_INFINITY;
  for (const row of grid) {
    for (const v of row) {
      if (!Number.isFinite(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
  if (symmetric) {
    const abs = Math.max(Math.abs(lo), Math.abs(hi), 1e-6);
    return [-abs, abs];
  }
  if (lo === hi) return [lo - 0.5, hi + 0.5];
  return [lo, hi];
}

export function NeuralExplorerView({
  overview,
  status,
  hasImaging,
  datasetReloadToken = 0,
  onOpenLoadData,
  onWorkspaceUpdated,
}: NeuralExplorerViewProps) {
  const cases = overview.cases;
  const [selectedCaseId, setSelectedCaseId] = useState<string>(cases[0]?.case_id ?? "");
  const activeCase = useMemo(() => {
    if (cases.length === 0) return undefined;
    return cases.find((c) => c.case_id === selectedCaseId) ?? cases[0];
  }, [cases, selectedCaseId]);

  if (!hasImaging || !activeCase) {
    return (
      <div className="space-y-4">
        <div className="flex items-center gap-2">
          <h1 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
            Neural Explorer
          </h1>
          <Badge variant="neutral">Imaging unavailable</Badge>
        </div>
        <Card>
          <CardContent className="flex flex-col items-start gap-3 p-6">
            <div className="flex items-center gap-2 text-xs font-medium text-[var(--text-primary)]">
              <Cpu className="h-4 w-4 text-[var(--text-muted)]" />
              <span>No spatial imaging volumes in active session</span>
            </div>
            <p className="max-w-xl text-xs text-[var(--text-secondary)]">
              Neural Explorer requires spatial imaging cases. Load a DICOM study or switch to a
              synthetic imaging preset to inspect executed graphs, feature maps, and interventions.
            </p>
            <Button variant="default" size="sm" onClick={onOpenLoadData}>
              Load Imaging Data
            </Button>
          </CardContent>
        </Card>
      </div>
    );
  }

  const explorerKey = `${datasetReloadToken}:${activeCase.case_id}:${activeCase.intensity_unit ?? ""}:${activeCase.shape.join("x")}`;

  return (
    <NeuralExplorerCaseBody
      key={explorerKey}
      activeCase={activeCase}
      cases={cases}
      overview={overview}
      status={status}
      datasetReloadToken={datasetReloadToken}
      onSelectCase={setSelectedCaseId}
      onWorkspaceUpdated={onWorkspaceUpdated}
    />
  );
}

function NeuralExplorerCaseBody({
  activeCase,
  cases,
  overview,
  status,
  datasetReloadToken,
  onSelectCase,
  onWorkspaceUpdated,
}: {
  activeCase: CaseSummary;
  cases: CaseSummary[];
  overview: OverviewPayload;
  status: WorkspaceStatusPayload | null;
  datasetReloadToken: number;
  onSelectCase: (caseId: string) => void;
  onWorkspaceUpdated?: () => Promise<void>;
}) {
  const models: AvailableModel[] = status?.available_models ?? [];
  const effectiveCaseId = activeCase.case_id;
  const [selectedModelKey, setSelectedModelKey] = useState<string>(
    status?.active_model_key ?? models[0]?.key ?? "",
  );
  const [explorer, setExplorer] = useState<ExplorerOverviewPayload | null>(null);
  const [explorerError, setExplorerError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  // Layer feature maps
  const [selectedLayer, setSelectedLayer] = useState<string>("");
  const [sliceIndex, setSliceIndex] = useState<number>(0);
  const [layerMaps, setLayerMaps] = useState<ExplorerLayerMapsPayload | null>(null);
  const [layerError, setLayerError] = useState<string | null>(null);
  const [layerBusy, setLayerBusy] = useState(false);
  const layerReqSeqRef = useRef(0);
  const modelReqSeqRef = useRef(0);

  // Channel ablation
  const [ablateChannel, setAblateChannel] = useState<number>(0);
  const [ablateMode, setAblateMode] = useState<"zero" | "mean">("zero");
  const [ablateResult, setAblateResult] = useState<ExplorerAblationPayload | null>(null);
  const [ablateError, setAblateError] = useState<string | null>(null);
  const [ablateBusy, setAblateBusy] = useState(false);

  // Spherical occlusion
  const [occS, setOccS] = useState<number>(0);
  const [occR, setOccR] = useState<number>(16);
  const [occC, setOccC] = useState<number>(16);
  const [occRadius, setOccRadius] = useState<number>(3);
  const [occFill, setOccFill] = useState<number>(-1000);
  const [occResult, setOccResult] = useState<ExplorerOcclusionPayload | null>(null);
  const [occError, setOccError] = useState<string | null>(null);
  const [occBusy, setOccBusy] = useState(false);

  // Multimodal branch gating
  const [branchStates, setBranchStates] = useState<Record<string, boolean>>({});
  const [mmResult, setMmResult] = useState<ExplorerMultimodalProbePayload | null>(null);
  const [mmError, setMmError] = useState<string | null>(null);
  const [mmBusy, setMmBusy] = useState(false);

  useEffect(() => {
    if (status?.active_model_key && !selectedModelKey) {
      setSelectedModelKey(status.active_model_key);
    }
  }, [status?.active_model_key, selectedModelKey]);

  const applyExplorerPayload = (payload: ExplorerOverviewPayload) => {
    setExplorer(payload);
    setSelectedModelKey(payload.model_key);
    setSliceIndex(payload.slice_index);
    const firstLayer = payload.layers[0]?.layer_name ?? "";
    setSelectedLayer((prev) =>
      payload.layers.some((l) => l.layer_name === prev) ? prev : firstLayer,
    );
    const cs = payload.crop_shape;
    setOccS(payload.slice_index);
    setOccR(Math.floor((cs[1] ?? 1) / 2));
    setOccC(Math.floor((cs[2] ?? 1) / 2));
    if (payload.active_branches) {
      setBranchStates({ ...payload.active_branches });
    } else {
      setBranchStates({});
    }
    setLayerMaps(null);
    setAblateResult(null);
    setOccResult(null);
    setMmResult(null);
    setLayerError(null);
    setLayerBusy(false);
    setAblateError(null);
    setOccError(null);
    setMmError(null);
    layerReqSeqRef.current += 1;
  };

  useEffect(() => {
    const seq = ++modelReqSeqRef.current;
    setLoading(true);
    setExplorer(null);
    setExplorerError(null);
    setLayerMaps(null);
    setAblateResult(null);
    setOccResult(null);
    setMmResult(null);
    setLayerError(null);
    setLayerBusy(false);
    setAblateError(null);
    setOccError(null);
    setMmError(null);
    layerReqSeqRef.current += 1;
    fetchExplorerOverview(effectiveCaseId)
      .then((res) => {
        if (seq !== modelReqSeqRef.current) return;
        applyExplorerPayload(res);
        setLoading(false);
      })
      .catch((err) => {
        if (seq !== modelReqSeqRef.current) return;
        setExplorer(null);
        setExplorerError(err instanceof Error ? err.message : "Failed to load Neural Explorer.");
        setLoading(false);
      });
    return () => {
      modelReqSeqRef.current += 1;
    };
  }, [effectiveCaseId, datasetReloadToken]);

  const handleSwitchModel = async (modelKey: string) => {
    if (!effectiveCaseId || !modelKey) return;
    const prevModelKey = explorer?.model_key ?? status?.active_model_key ?? selectedModelKey;
    const seq = ++modelReqSeqRef.current;
    let applied = false;
    setSelectedModelKey(modelKey);
    setLoading(true);
    setExplorerError(null);
    try {
      const res = await runModelOnCase(modelKey, effectiveCaseId);
      if (seq !== modelReqSeqRef.current) return;
      applyExplorerPayload(res);
      applied = true;
      if (onWorkspaceUpdated) {
        await onWorkspaceUpdated();
      }
    } catch (err) {
      if (seq !== modelReqSeqRef.current) return;
      if (!applied) {
        setSelectedModelKey(prevModelKey);
      }
      setExplorerError(err instanceof Error ? err.message : "Failed to switch active model.");
    } finally {
      if (seq === modelReqSeqRef.current) {
        setLoading(false);
      }
    }
  };

  const handleLoadLayer = async (layerNameOverride?: string) => {
    const targetLayer = layerNameOverride ?? selectedLayer;
    if (!effectiveCaseId || !targetLayer) return;
    if (layerNameOverride !== undefined) {
      setSelectedLayer(targetLayer);
    }
    const seq = ++layerReqSeqRef.current;
    setLayerBusy(true);
    setLayerError(null);
    try {
      const res = await fetchExplorerLayer(effectiveCaseId, targetLayer, sliceIndex);
      if (seq !== layerReqSeqRef.current) return;
      setLayerMaps(res);
      setAblateChannel(0);
    } catch (err) {
      if (seq !== layerReqSeqRef.current) return;
      setLayerMaps(null);
      setLayerError(err instanceof Error ? err.message : "Failed to inspect layer feature maps.");
    } finally {
      if (seq === layerReqSeqRef.current) {
        setLayerBusy(false);
      }
    }
  };

  const handleAblate = async (chIdx?: number) => {
    const targetCh = chIdx ?? ablateChannel;
    if (!effectiveCaseId || !selectedLayer) return;
    setAblateBusy(true);
    setAblateError(null);
    try {
      const res = await ablateChannels({
        case_id: effectiveCaseId,
        layer_name: selectedLayer,
        channels: [targetCh],
        mode: ablateMode,
        slice: sliceIndex,
      });
      setAblateChannel(targetCh);
      setAblateResult(res);
    } catch (err) {
      setAblateError(err instanceof Error ? err.message : "Channel ablation failed.");
    } finally {
      setAblateBusy(false);
    }
  };

  const handleOcclude = async () => {
    if (!effectiveCaseId) return;
    setOccBusy(true);
    setOccError(null);
    try {
      const res = await occludeRegion({
        case_id: effectiveCaseId,
        s: occS,
        r: occR,
        c: occC,
        radius: occRadius,
        fill_value: occFill,
      });
      setOccResult(res);
    } catch (err) {
      setOccError(err instanceof Error ? err.message : "Occlusion intervention failed.");
    } finally {
      setOccBusy(false);
    }
  };

  const handleProbeMultimodal = async (nextBranches?: Record<string, boolean>) => {
    if (!effectiveCaseId) return;
    const payloadBranches = nextBranches ?? branchStates;
    setMmBusy(true);
    setMmError(null);
    try {
      const res = await multimodalProbe({
        case_id: effectiveCaseId,
        active_modalities: payloadBranches,
      });
      setMmResult(res);
      setBranchStates({ ...res.active_branches });
    } catch (err) {
      setMmError(err instanceof Error ? err.message : "Multimodal branch probe failed.");
    } finally {
      setMmBusy(false);
    }
  };

  const activeModelMeta = models.find((m) => m.key === (explorer?.model_key ?? selectedModelKey));
  const compatibleModels = models.filter(
    (m) => m.compatible_with_session !== false && !m.is_multimodal,
  );
  const canInspectActivations =
    activeModelMeta?.capabilities.includes("activations") ?? false;
  const isCompatible = explorer?.compatible_with_case ?? true;
  const controlsEnabled = Boolean(explorer && isCompatible && canInspectActivations);
  const activeCaseIdx = Math.max(
    0,
    cases.findIndex((c) => c.case_id === effectiveCaseId),
  );
  const activeCaseMods = Object.entries(activeCase.modalities_present ?? {})
    .filter(([, ok]) => ok)
    .map(([k]) => k.toUpperCase());
  const formatCaseOption = (c: CaseSummary) => {
    const mods = Object.entries(c.modalities_present ?? {})
      .filter(([, ok]) => ok)
      .map(([k]) => k.toUpperCase());
    const modSuffix = mods.length > 0 ? ` · ${mods.slice(0, 3).join("/")}` : "";
    return `${c.case_id}${modSuffix}`;
  };

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
              Neural Explorer
            </h1>
            {overview.is_synthetic_demo ? <Badge variant="neutral">SYNTHETIC DEMO</Badge> : null}
            {activeModelMeta?.is_demo_adapter ? (
              <Badge variant="warning">Demo Adapter · {activeModelMeta.weights_status}</Badge>
            ) : activeModelMeta ? (
              <Badge variant="neutral">{activeModelMeta.weights_status}</Badge>
            ) : null}
            {explorer?.was_cropped ? (
              <Badge variant="warning" className="font-mono">
                Cropped: {formatShape(explorer.crop_shape)}
              </Badge>
            ) : null}
          </div>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
            Live Python-executed graph tracing, layer feature maps, channel ablation, spherical
            occlusion, and multimodal branch gating.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {cases.length < 2 ? (
            <Select
              aria-label="Select imaging case"
              value={effectiveCaseId}
              onChange={(e) => onSelectCase(e.target.value)}
              className="w-40"
            >
              {cases.map((c) => (
                <option key={c.case_id} value={c.case_id}>
                  {c.case_id}
                </option>
              ))}
            </Select>
          ) : null}
          <Select
            aria-label="Select active model adapter"
            value={selectedModelKey}
            disabled={loading}
            onChange={(e) => void handleSwitchModel(e.target.value)}
            className="w-56"
            data-testid="neural-model-select"
          >
            {models.map((m) => (
              <option key={m.key} value={m.key}>
                {m.key} ({m.framework})
              </option>
            ))}
          </Select>
        </div>
      </div>

      {cases.length >= 2 ? (
        <div
          data-testid="neural-active-case-switcher"
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2"
        >
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--accent-text)]">
              Active Case
            </span>
            <Badge variant="neutral" className="font-mono tabular-nums">
              {activeCaseIdx + 1} / {cases.length}
            </Badge>
            <div className="flex items-center gap-1">
              <Button
                size="icon"
                variant="secondary"
                disabled={activeCaseIdx <= 0}
                onClick={() => {
                  const prev = cases[activeCaseIdx - 1];
                  if (prev) onSelectCase(prev.case_id);
                }}
                aria-label="Previous imaging case"
                title="Previous imaging case"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </Button>
              <Select
                aria-label="Select imaging case"
                value={effectiveCaseId}
                onChange={(e) => onSelectCase(e.target.value)}
                className="w-56 font-mono"
              >
                {cases.map((c) => (
                  <option key={c.case_id} value={c.case_id}>
                    {formatCaseOption(c)}
                  </option>
                ))}
              </Select>
              <Button
                size="icon"
                variant="secondary"
                disabled={activeCaseIdx >= cases.length - 1}
                onClick={() => {
                  const next = cases[activeCaseIdx + 1];
                  if (next) onSelectCase(next.case_id);
                }}
                aria-label="Next imaging case"
                title="Next imaging case"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </Button>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-[var(--text-secondary)]">
            {activeCaseMods.map((mod) => (
              <Badge key={mod} variant="neutral" className="text-[10px]">
                {mod}
              </Badge>
            ))}
            <span className="font-mono tabular-nums">{formatShape(activeCase.shape)}</span>
          </div>
        </div>
      ) : null}

      {/* Capability & demo warning banners */}
      {activeModelMeta ? (
        <div className="flex flex-wrap items-center gap-1.5" data-testid="neural-capabilities">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)] mr-1">
            Capabilities:
          </span>
          {activeModelMeta.capabilities.map((cap) => (
            <Badge key={cap} variant="neutral" className="font-mono">
              {cap}
            </Badge>
          ))}
          {activeModelMeta.checkpoint_sha256 ? (
            <Badge variant="neutral" className="font-mono">
              sha256: {activeModelMeta.checkpoint_sha256.slice(0, 12)}…
            </Badge>
          ) : null}
        </div>
      ) : null}

      {activeModelMeta?.is_demo_adapter && !overview.is_synthetic_demo ? (
        <div
          role="note"
          className="flex items-start gap-2 rounded-md border border-[var(--sem-warning-border)] bg-[var(--sem-warning-bg)] px-3 py-2 text-xs text-[var(--sem-warning-text)]"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>
            Active adapter <code>{activeModelMeta.key}</code> uses built-in demo weights (
            <code>{activeModelMeta.weights_status}</code>) on a non-synthetic study. Outputs are
            for software exploration only, not validated clinical predictions.
          </span>
        </div>
      ) : null}

      {explorerError ? (
        <div
          role="alert"
          className="rounded-md border border-[var(--sem-error-border)] bg-[var(--sem-error-bg)] px-3 py-2 text-xs text-[var(--sem-error-text)]"
        >
          {explorerError}
        </div>
      ) : null}

      {explorer && !isCompatible ? (
        <div
          role="alert"
          className="space-y-2 rounded-md border border-[var(--sem-warning-border)] bg-[var(--sem-warning-bg)] px-3.5 py-3 text-xs text-[var(--sem-warning-text)]"
        >
          <div className="flex items-center gap-2 font-semibold">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>Incompatible multimodal adapter for this case (zero compatible branches present).</span>
          </div>
          <p>
            Layer inspection, channel ablation, occlusion, and joint diagnosis outputs are disabled
            so missing modalities are never fabricated. Switch to a single-modality adapter:
          </p>
          <div className="flex flex-wrap gap-2">
            {compatibleModels.map((m) => (
              <Button
                key={m.key}
                size="sm"
                variant="secondary"
                disabled={loading}
                onClick={() => void handleSwitchModel(m.key)}
              >
                Switch to {m.key}
              </Button>
            ))}
          </div>
        </div>
      ) : null}

      {explorer && isCompatible && !canInspectActivations ? (
        <div
          role="note"
          className="rounded-md border border-[var(--sem-info-border)] bg-[var(--sem-info-bg)] px-3 py-2 text-xs text-[var(--sem-info-text)]"
        >
          Prediction-only adapter (<code>{explorer.model_key}</code>) lacks{" "}
          <code>activations</code> capability — executed graph tracing, feature maps, and channel
          ablation are honestly disabled (<code>CapabilityError</code>).
        </div>
      ) : null}

      {loading && !explorer ? (
        <Card>
          <CardContent className="flex items-center gap-2 p-6 text-xs text-[var(--text-secondary)]">
            <Loader2 className="h-4 w-4 animate-spin" />
            <span>Tracing model graph on {effectiveCaseId}…</span>
          </CardContent>
        </Card>
      ) : null}

      {/* Executed Graph */}
      {explorer?.executed_graph ? (
        <Card>
          <CardHeader>
            <CardTitle>Executed Computation Graph</CardTitle>
            <Badge variant="neutral" className="tabular-nums">
              {explorer.executed_graph.nodes.length} nodes · {explorer.executed_graph.edges.length} edges
            </Badge>
          </CardHeader>
          <CardContent>
            <ExecutedGraphSvg
              graph={explorer.executed_graph}
              layers={explorer.layers}
              selectedLayer={selectedLayer}
              controlsEnabled={controlsEnabled}
              onSelectLayer={(layerName) => {
                void handleLoadLayer(layerName);
              }}
            />
          </CardContent>
        </Card>
      ) : null}

      {/* Multimodal Branch Gating */}
      {explorer?.is_multimodal && explorer.branch_present ? (
        <Card data-testid="multimodal-gating-card">
          <CardHeader>
            <div className="flex flex-wrap items-center gap-2">
              <CardTitle>Multimodal Branch Gating</CardTitle>
              <Badge variant="neutral">Live Python probe</Badge>
            </div>
            {explorer.cls_probs && explorer.compatible_with_case ? (
              <Badge variant="neutral" className="font-mono tabular-nums">
                Joint probs: [{explorer.cls_probs.map((p) => formatDecimal(p, 3)).join(", ")}]
              </Badge>
            ) : null}
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
              {Object.keys(explorer.branch_present).map((branch) => {
                const present = Boolean(explorer.branch_present?.[branch]);
                const prov = explorer.branch_provenance?.[branch] ?? "unknown";
                const simulated = Boolean(explorer.branch_simulated?.[branch]);
                const checked = present ? Boolean(branchStates[branch]) : false;
                const norm =
                  mmResult?.branch_norms[branch] ?? explorer.branch_norms?.[branch] ?? null;
                return (
                  <div
                    key={branch}
                    className={`rounded-md border p-2.5 text-xs ${
                      !present
                        ? "border-dashed border-[var(--border-subtle)] bg-[var(--bg-canvas)]/40"
                        : checked
                          ? "border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40"
                          : "border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 opacity-85"
                    }`}
                  >
                    <label className="flex items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 font-mono font-medium">
                        <input
                          type="checkbox"
                          checked={checked}
                          disabled={!present || mmBusy}
                          onChange={(e) => {
                            const next = { ...branchStates, [branch]: e.target.checked };
                            setBranchStates(next);
                            void handleProbeMultimodal(next);
                          }}
                        />
                        {branch}
                      </span>
                      <Badge
                        variant={!present ? "warning" : "neutral"}
                        data-testid={`branch-status-badge-${branch}`}
                        className={
                          present && !checked
                            ? "border-dashed border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--text-muted)]"
                            : undefined
                        }
                      >
                        {!present ? "MISSING/UNAVAILABLE" : checked ? "PRESENT" : "GATED OFF"}
                      </Badge>
                    </label>
                    <div className="mt-1.5 flex flex-wrap items-center gap-1 text-[10px] text-[var(--text-muted)]">
                      <span className="font-mono">
                        {simulated ? "SYNTHETIC DUMMY BROADCAST TENSOR (demo=0.5)" : prov}
                      </span>
                    </div>
                    {norm != null ? (
                      <p className="mt-1 font-mono text-[10px] tabular-nums text-[var(--text-secondary)]">
                        L2 norm: {formatDecimal(norm, 3)}
                      </p>
                    ) : null}
                  </div>
                );
              })}
            </div>
            {mmError ? (
              <p role="alert" className="text-xs text-[var(--sem-error-text)]">
                {mmError}
              </p>
            ) : null}
            {mmResult ? (
              <div className="flex flex-wrap items-center gap-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/30 px-3 py-2 text-[11px] tabular-nums">
                <span>
                  Fusion L2 shift:{" "}
                  <strong className="font-mono">{formatDecimal(mmResult.fusion_l2_shift, 4)}</strong>
                </span>
                {mmResult.class1_prob_delta != null ? (
                  <span>
                    Δ Class-1 prob:{" "}
                    <strong className="font-mono">
                      {formatDecimal(mmResult.class1_prob_delta, 4)}
                    </strong>
                  </span>
                ) : null}
                {mmResult.seg_prob_delta != null ? (
                  <span>
                    Δ Mean seg prob:{" "}
                    <strong className="font-mono">
                      {formatDecimal(mmResult.seg_prob_delta, 4)}
                    </strong>
                  </span>
                ) : null}
              </div>
            ) : null}
          </CardContent>
        </Card>
      ) : null}

      {/* Layer Feature Maps & Channel Diagnostics */}
      <Card>
        <CardHeader className="flex-wrap">
          <div className="flex flex-wrap items-center gap-2">
            <Layers className="h-4 w-4 text-[var(--text-muted)]" />
            <CardTitle>Layer Feature Maps &amp; Channel Diagnostics</CardTitle>
            {layerMaps ? (
              <Badge
                variant="neutral"
                className="font-mono tabular-nums"
                data-testid="active-layer-maps-badge"
              >
                {layerMaps.layer_name}
                {layerMaps.slice_index != null ? ` · slice ${layerMaps.slice_index}` : ""}
              </Badge>
            ) : null}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Select
              aria-label="Select model layer"
              value={selectedLayer}
              onChange={(e) => setSelectedLayer(e.target.value)}
              disabled={!controlsEnabled || (explorer?.layers.length ?? 0) === 0}
              className="w-44"
            >
              {(explorer?.layers ?? []).map((l) => (
                <option key={l.node_id} value={l.layer_name}>
                  {l.layer_name} ({l.n_channels} ch)
                </option>
              ))}
            </Select>
            <label className="inline-flex items-center gap-1.5 text-[10px] text-[var(--text-muted)]">
              <span>Slice</span>
              <Input
                type="number"
                aria-label="Explorer slice index"
                min={0}
                max={explorer?.max_slice_index ?? 0}
                value={sliceIndex}
                onChange={(e) => setSliceIndex(Number(e.target.value))}
                disabled={!controlsEnabled}
                className="h-8 w-16 font-mono text-xs tabular-nums"
              />
            </label>
            <Button
              size="default"
              variant="secondary"
              disabled={!controlsEnabled || layerBusy || !selectedLayer}
              onClick={() => void handleLoadLayer()}
              data-testid="btn-load-layer-maps"
            >
              {layerBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
              Inspect Layer
            </Button>
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          {layerError ? (
            <p role="alert" className="text-xs text-[var(--sem-error-text)]">
              {layerError}
            </p>
          ) : null}
          {!layerMaps ? (
            <p className="text-xs text-[var(--text-secondary)]">
              Select a layer and click <strong>Inspect Layer</strong> to extract per-channel
              activation statistics and 2D feature map slices from Python.
            </p>
          ) : (
            <>
              <div className="grid gap-3 sm:grid-cols-2 md:grid-cols-4">
                {layerMaps.channels.map((ch) => (
                  <div
                    key={ch.channel_index}
                    className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/30 p-2 space-y-1.5"
                  >
                    <ScalarCanvas
                      grid={ch.slice_map}
                      label={`ch ${ch.channel_index}`}
                      vmin={layerMaps.global_min}
                      vmax={layerMaps.global_max}
                      colormap="viridis"
                    />
                    <div className="flex flex-wrap items-start justify-between gap-1 px-0.5 text-[10px]">
                      <div className="flex flex-col font-mono leading-tight text-[var(--text-secondary)] tabular-nums">
                        <span>μ={formatDecimal(ch.mean, 2)}</span>
                        <span>σ={formatDecimal(ch.std, 2)}</span>
                      </div>
                      {ch.is_dead ? (
                        <Badge variant="warning">Dead</Badge>
                      ) : ch.is_saturated ? (
                        <Badge variant="warning">Sat</Badge>
                      ) : null}
                    </div>
                    <Button
                      size="xs"
                      variant="ghost"
                      className="w-full"
                      disabled={!controlsEnabled || ablateBusy}
                      onClick={() => void handleAblate(ch.channel_index)}
                    >
                      Ablate ch {ch.channel_index}
                    </Button>
                  </div>
                ))}
              </div>

              <Table aria-label="Layer channel diagnostics" stickyHeader maxHeight="220px">
                <TableHeader>
                  <TableRow>
                    <TableHead>Channel</TableHead>
                    <TableHead className="text-right">Mean</TableHead>
                    <TableHead className="text-right">Std</TableHead>
                    <TableHead className="text-right">Zero Fraction</TableHead>
                    <TableHead>Status</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {layerMaps.channels.map((ch) => (
                    <TableRow key={ch.channel_index}>
                      <TableCell className="font-mono text-[11px] tabular-nums">
                        {ch.channel_index}
                      </TableCell>
                      <TableCell className="text-right font-mono text-[11px] tabular-nums">
                        {formatDecimal(ch.mean, 3)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-[11px] tabular-nums">
                        {formatDecimal(ch.std, 3)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-[11px] tabular-nums">
                        {formatPercent(ch.zero_fraction)}
                      </TableCell>
                      <TableCell>
                        {ch.is_dead ? (
                          <Badge variant="warning">Dead</Badge>
                        ) : ch.is_saturated ? (
                          <Badge variant="warning">Saturated</Badge>
                        ) : (
                          <Badge variant="neutral">Active</Badge>
                        )}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </>
          )}
        </CardContent>
      </Card>

      {/* Channel Ablation & Spherical Occlusion */}
      <div className="grid gap-4 xl:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Controlled Channel Ablation</CardTitle>
            <Badge variant="neutral">Single-case intervention</Badge>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex flex-wrap items-end gap-2">
              <label className="space-y-1 text-[10px] text-[var(--text-muted)]">
                <span className="block">Channel Index</span>
                <Input
                  type="number"
                  min={0}
                  value={ablateChannel}
                  onChange={(e) => setAblateChannel(Math.max(0, Number(e.target.value)))}
                  disabled={!controlsEnabled}
                  className="h-8 w-24 font-mono text-xs tabular-nums"
                />
              </label>
              <label className="space-y-1 text-[10px] text-[var(--text-muted)]">
                <span className="block">Mode</span>
                <Select
                  value={ablateMode}
                  onChange={(e) => setAblateMode(e.target.value as "zero" | "mean")}
                  disabled={!controlsEnabled}
                  className="w-28"
                >
                  <option value="zero">Zero</option>
                  <option value="mean">Mean</option>
                </Select>
              </label>
              <Button
                size="default"
                variant="secondary"
                disabled={!controlsEnabled || ablateBusy || !selectedLayer}
                onClick={() => void handleAblate()}
                data-testid="btn-run-ablation"
                className="shrink-0"
              >
                {ablateBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
                Run Ablation
              </Button>
            </div>
            {ablateError ? (
              <p role="alert" className="text-xs text-[var(--sem-error-text)]">
                {ablateError}
              </p>
            ) : null}
            {ablateResult ? (
              <div className="space-y-3">
                <div className="grid grid-cols-2 gap-2 text-[11px] tabular-nums sm:grid-cols-4">
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-2.5 py-1.5">
                    <p className="text-[10px] text-[var(--text-muted)]">Baseline</p>
                    <p className="font-mono font-medium">{formatDecimal(ablateResult.baseline_scalar, 4)}</p>
                  </div>
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-2.5 py-1.5">
                    <p className="text-[10px] text-[var(--text-muted)]">Ablated</p>
                    <p className="font-mono font-medium">{formatDecimal(ablateResult.intervened_scalar, 4)}</p>
                  </div>
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-2.5 py-1.5">
                    <p className="text-[10px] text-[var(--text-muted)]">Target Δ</p>
                    <p className="font-mono font-medium">{formatDecimal(ablateResult.target_delta, 4)}</p>
                  </div>
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-2.5 py-1.5">
                    <p className="text-[10px] text-[var(--text-muted)]">Δ vs Control</p>
                    <p className="font-mono font-medium">{formatDecimal(ablateResult.delta_vs_control, 4)}</p>
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-2">
                  <ScalarCanvas
                    grid={ablateResult.baseline_prob_slice}
                    label="Baseline prob"
                    vmin={0}
                    vmax={1}
                    colormap="viridis"
                  />
                  <ScalarCanvas
                    grid={ablateResult.intervened_prob_slice}
                    label="Ablated prob"
                    vmin={0}
                    vmax={1}
                    colormap="viridis"
                  />
                  <ScalarCanvas
                    grid={ablateResult.diff_slice}
                    label="Diff (Δ)"
                    vmin={sliceRange(ablateResult.diff_slice, true)[0]}
                    vmax={sliceRange(ablateResult.diff_slice, true)[1]}
                    colormap="rdbu"
                  />
                </div>
              </div>
            ) : null}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Spherical Occlusion Probe</CardTitle>
            <Badge variant="neutral" className="font-mono">
              Crop-space (s,r,c)
            </Badge>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex flex-wrap items-end gap-2">
              <label className="space-y-1 text-[10px] text-[var(--text-muted)]">
                <span className="block">s</span>
                <Input
                  type="number"
                  value={occS}
                  onChange={(e) => setOccS(Number(e.target.value))}
                  disabled={!controlsEnabled}
                  className="h-8 w-16 font-mono text-xs tabular-nums"
                />
              </label>
              <label className="space-y-1 text-[10px] text-[var(--text-muted)]">
                <span className="block">r</span>
                <Input
                  type="number"
                  value={occR}
                  onChange={(e) => setOccR(Number(e.target.value))}
                  disabled={!controlsEnabled}
                  className="h-8 w-16 font-mono text-xs tabular-nums"
                />
              </label>
              <label className="space-y-1 text-[10px] text-[var(--text-muted)]">
                <span className="block">c</span>
                <Input
                  type="number"
                  value={occC}
                  onChange={(e) => setOccC(Number(e.target.value))}
                  disabled={!controlsEnabled}
                  className="h-8 w-16 font-mono text-xs tabular-nums"
                />
              </label>
              <label className="space-y-1 text-[10px] text-[var(--text-muted)]">
                <span className="block">Radius</span>
                <Input
                  type="number"
                  min={1}
                  value={occRadius}
                  onChange={(e) => setOccRadius(Math.max(1, Number(e.target.value)))}
                  disabled={!controlsEnabled}
                  className="h-8 w-16 font-mono text-xs tabular-nums"
                />
              </label>
              <label className="space-y-1 text-[10px] text-[var(--text-muted)]">
                <span className="block">Fill</span>
                <Input
                  type="number"
                  value={occFill}
                  onChange={(e) => setOccFill(Number(e.target.value))}
                  disabled={!controlsEnabled}
                  className="h-8 w-24 font-mono text-xs tabular-nums"
                />
              </label>
              <Button
                size="default"
                variant="secondary"
                disabled={!controlsEnabled || occBusy}
                onClick={() => void handleOcclude()}
                data-testid="btn-run-occlusion"
                className="shrink-0"
              >
                {occBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
                Occlude
              </Button>
            </div>
            {occError ? (
              <p role="alert" className="text-xs text-[var(--sem-error-text)]">
                {occError}
              </p>
            ) : null}
            {occResult ? (
              <div className="space-y-3">
                <div className="grid grid-cols-3 gap-2 text-[11px] tabular-nums">
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-2.5 py-1.5">
                    <p className="text-[10px] text-[var(--text-muted)]">Baseline</p>
                    <p className="font-mono font-medium">{formatDecimal(occResult.baseline_scalar, 4)}</p>
                  </div>
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-2.5 py-1.5">
                    <p className="text-[10px] text-[var(--text-muted)]">Occluded</p>
                    <p className="font-mono font-medium">{formatDecimal(occResult.intervened_scalar, 4)}</p>
                  </div>
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-2.5 py-1.5">
                    <p className="text-[10px] text-[var(--text-muted)]">Target Δ</p>
                    <p className="font-mono font-medium">{formatDecimal(occResult.target_delta, 4)}</p>
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-2">
                  <ScalarCanvas
                    grid={occResult.occluded_input_slice}
                    label="Occluded input"
                    vmin={sliceRange(occResult.occluded_input_slice)[0]}
                    vmax={sliceRange(occResult.occluded_input_slice)[1]}
                    colormap="gray"
                  />
                  <ScalarCanvas
                    grid={occResult.intervened_prob_slice}
                    label="Intervened prob"
                    vmin={0}
                    vmax={1}
                    colormap="viridis"
                  />
                  <ScalarCanvas
                    grid={occResult.diff_slice}
                    label="Diff (Δ)"
                    vmin={sliceRange(occResult.diff_slice, true)[0]}
                    vmax={sliceRange(occResult.diff_slice, true)[1]}
                    colormap="rdbu"
                  />
                </div>
              </div>
            ) : null}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
