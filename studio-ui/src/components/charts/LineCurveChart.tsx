import { useId, useRef, useState } from "react";
import { formatDecimal } from "@/lib/format";
import { ChartFrame } from "./ChartFrame";
import {
  buildLinearTicks,
  buildLinearTicksWithZero,
  buildStepPath,
  CHART_COLORS,
  DEFAULT_CHART_PADDING,
  finiteBounds,
  formatTick,
  scaleLinear,
  useChartWidth,
} from "./chartUtils";

export interface LineCurveSeries {
  id: string;
  label: string;
  x: number[];
  y: number[];
  color?: string;
  dashed?: boolean;
  dashArray?: string;
  stepMode?: "linear" | "pre" | "post";
}

export interface LineCurveMarker {
  x: number;
  y: number;
  label: string;
  color?: string;
}

export interface LineCurveChartProps {
  title: string;
  description?: string;
  descriptionTitle?: string;
  xLabel: string;
  yLabel: string;
  series: LineCurveSeries[];
  xDomain?: [number, number];
  yDomain?: [number, number];
  diagonalRef?: boolean;
  diagonalRefLabel?: string;
  horizontalZero?: boolean;
  horizontalRef?: { value: number; label: string; dashArray?: string };
  markers?: LineCurveMarker[];
  verticalRef?: { value: number; label: string };
  clipNote?: string;
  emptyMessage?: string;
  height?: number;
}

export function LineCurveChart({
  title,
  description,
  descriptionTitle,
  xLabel,
  yLabel,
  series,
  xDomain,
  yDomain,
  diagonalRef = false,
  diagonalRefLabel,
  horizontalZero = false,
  horizontalRef,
  markers,
  verticalRef,
  clipNote,
  emptyMessage,
  height = 250,
}: LineCurveChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const clipId = `line-clip-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const width = useChartWidth(containerRef, 640);
  const pad = DEFAULT_CHART_PADDING;
  const plotW = Math.max(120, width - pad.left - pad.right);
  const plotH = Math.max(120, height - pad.top - pad.bottom);

  const [hovered, setHovered] = useState<{
    seriesId: string;
    pointIndex: number;
    seriesLabel: string;
    x: number;
    y: number;
  } | null>(null);

  const nonEmptySeries = series.filter((s) => s.x.length > 0 && s.y.length > 0);
  if (nonEmptySeries.length === 0) {
    return (
      <ChartFrame
        title={title}
        description={description}
        descriptionTitle={descriptionTitle}
        empty
        emptyMessage={emptyMessage}
      >
        {null}
      </ChartFrame>
    );
  }

  const allX = nonEmptySeries.flatMap((s) => s.x);
  const allY = nonEmptySeries.flatMap((s) => s.y);
  if (horizontalZero) allY.push(0);
  if (horizontalRef && Number.isFinite(horizontalRef.value)) allY.push(horizontalRef.value);
  if (verticalRef && Number.isFinite(verticalRef.value)) allX.push(verticalRef.value);

  const [xMin, xMax] = xDomain ?? finiteBounds(allX, 0, 1);
  const [yMin, yMax] = yDomain ?? finiteBounds(allY, 0, 1);

  const toX = (x: number) => scaleLinear(x, xMin, xMax, pad.left, pad.left + plotW);
  const toY = (y: number) => scaleLinear(y, yMin, yMax, pad.top + plotH, pad.top);

  const xTicks = buildLinearTicks(xMin, xMax, 6);
  const yTicks =
    horizontalZero && yMin <= 0 && yMax >= 0
      ? buildLinearTicksWithZero(yMin, yMax, 5)
      : buildLinearTicks(yMin, yMax, 5);

  const legend = [
    ...nonEmptySeries.map((s, idx) => ({
      label: s.label,
      color: s.color ?? CHART_COLORS[idx % CHART_COLORS.length] ?? "var(--chart-1)",
      dashed: s.dashed,
      dashArray: s.dashArray,
    })),
    ...(diagonalRef && diagonalRefLabel
      ? [{ label: diagonalRefLabel, color: "var(--chart-ref)", dashArray: "4 4" }]
      : []),
    ...(horizontalRef
      ? [{ label: horizontalRef.label, color: "var(--chart-ref)", dashArray: horizontalRef.dashArray ?? "4 4" }]
      : []),
  ];

  const effectiveDesc = [description, clipNote].filter(Boolean).join(" · ") || undefined;

  return (
    <ChartFrame
      title={title}
      description={effectiveDesc}
      descriptionTitle={descriptionTitle}
      width={width}
      height={height}
      containerRef={containerRef}
      legend={legend}
      readout={
        hovered ? (
          <span>
            <strong>{hovered.seriesLabel}</strong> — {xLabel}: {formatDecimal(hovered.x, 3)},{" "}
            {yLabel}: {formatDecimal(hovered.y, 3)}
          </span>
        ) : (
          <span className="text-[var(--text-muted)]">
            Hover or focus a point along the curve to inspect exact values.
          </span>
        )
      }
    >
      {/* Grid */}
      {yTicks.map((t) => (
        <g key={`y-${t}`}>
          <line
            x1={pad.left}
            x2={pad.left + plotW}
            y1={toY(t)}
            y2={toY(t)}
            stroke="var(--chart-grid)"
            strokeWidth="1"
          />
          <text
            x={pad.left - 8}
            y={toY(t) + 3.5}
            textAnchor="end"
            fill="var(--chart-axis)"
            fontSize="10"
            className="tabular-nums"
          >
            {formatTick(t, 2)}
          </text>
        </g>
      ))}
      {xTicks.map((t) => (
        <g key={`x-${t}`}>
          <line
            x1={toX(t)}
            x2={toX(t)}
            y1={pad.top}
            y2={pad.top + plotH}
            stroke="var(--chart-grid)"
            strokeWidth="1"
          />
          <text
            x={toX(t)}
            y={pad.top + plotH + 15}
            textAnchor="middle"
            fill="var(--chart-axis)"
            fontSize="10"
            className="tabular-nums"
          >
            {formatTick(t, 2)}
          </text>
        </g>
      ))}

      {/* Axes */}
      <line
        x1={pad.left}
        x2={pad.left}
        y1={pad.top}
        y2={pad.top + plotH}
        stroke="var(--chart-axis)"
        strokeWidth="1"
      />
      <line
        x1={pad.left}
        x2={pad.left + plotW}
        y1={pad.top + plotH}
        y2={pad.top + plotH}
        stroke="var(--chart-axis)"
        strokeWidth="1"
      />

      <text
        x={pad.left + plotW / 2}
        y={height - 6}
        textAnchor="middle"
        fill="var(--text-secondary)"
        fontSize="11"
      >
        {xLabel}
      </text>
      <text
        transform={`translate(14, ${pad.top + plotH / 2}) rotate(-90)`}
        textAnchor="middle"
        fill="var(--text-secondary)"
        fontSize="11"
      >
        {yLabel}
      </text>

      {diagonalRef ? (
        <line
          x1={toX(xMin)}
          y1={toY(yMin)}
          x2={toX(xMax)}
          y2={toY(yMax)}
          stroke="var(--chart-ref)"
          strokeWidth="1"
          strokeDasharray="4 4"
        />
      ) : null}

      {horizontalRef && Number.isFinite(horizontalRef.value) && horizontalRef.value >= yMin && horizontalRef.value <= yMax ? (
        <g data-testid="horizontal-ref-line">
          <line
            x1={pad.left}
            x2={pad.left + plotW}
            y1={toY(horizontalRef.value)}
            y2={toY(horizontalRef.value)}
            stroke="var(--chart-ref)"
            strokeWidth="1.25"
            strokeDasharray={horizontalRef.dashArray ?? "4 4"}
          />
          <text
            x={pad.left + plotW - 4}
            y={Math.max(pad.top + 11, toY(horizontalRef.value) - 4)}
            textAnchor="end"
            fill="var(--chart-ref)"
            fontSize="10"
          >
            {horizontalRef.label}
          </text>
        </g>
      ) : null}

      {horizontalZero && yMin <= 0 && yMax >= 0 ? (
        <line
          x1={pad.left}
          x2={pad.left + plotW}
          y1={toY(0)}
          y2={toY(0)}
          stroke="var(--chart-ref)"
          strokeWidth="1"
          strokeDasharray="3 3"
        />
      ) : null}

      {verticalRef && Number.isFinite(verticalRef.value) ? (
        <g>
          <line
            x1={toX(verticalRef.value)}
            x2={toX(verticalRef.value)}
            y1={pad.top}
            y2={pad.top + plotH}
            stroke="var(--chart-3)"
            strokeWidth="1.25"
            strokeDasharray="4 3"
          />
          <text
            x={
              toX(verticalRef.value) > pad.left + plotW * 0.72
                ? Math.max(pad.left + 4, toX(verticalRef.value) - 4)
                : Math.min(pad.left + plotW - 4, toX(verticalRef.value) + 4)
            }
            y={pad.top + 12}
            textAnchor={toX(verticalRef.value) > pad.left + plotW * 0.72 ? "end" : "start"}
            fill="var(--sem-warning-text)"
            fontSize="10"
          >
            {verticalRef.label}
          </text>
        </g>
      ) : null}

      <defs>
        <clipPath id={clipId}>
          <rect x={pad.left} y={pad.top} width={plotW} height={plotH} />
        </clipPath>
      </defs>

      {nonEmptySeries.map((s, idx) => {
        const color = s.color ?? CHART_COLORS[idx % CHART_COLORS.length] ?? "var(--chart-1)";
        const len = Math.min(s.x.length, s.y.length);
        const pts: Array<{ px: number; py: number; x: number; y: number; outOfBounds: boolean }> = [];
        for (let i = 0; i < len; i++) {
          const xv = s.x[i];
          const yv = s.y[i];
          if (typeof xv !== "number" || typeof yv !== "number" || !Number.isFinite(xv) || !Number.isFinite(yv)) {
            continue;
          }
          // Preserve unclipped coordinates so SVG clipPath cuts exiting slopes at true intercepts.
          pts.push({
            px: toX(xv),
            py: toY(yv),
            x: xv,
            y: yv,
            outOfBounds: yv < yMin || yv > yMax || xv < xMin || xv > xMax,
          });
        }
        const path =
          s.stepMode === "pre" || s.stepMode === "post"
            ? buildStepPath(
                pts.map((pt) => ({ x: pt.px, y: pt.py })),
                s.stepMode,
              )
            : pts
                .map((pt, pi) => `${pi === 0 ? "M" : "L"} ${pt.px.toFixed(2)} ${pt.py.toFixed(2)}`)
                .join(" ");
        const stride = pts.length > 35 ? Math.ceil(pts.length / 35) : 1;

        return (
          <g key={s.id} clipPath={`url(#${clipId})`} data-clip-group={s.id}>
            {path ? (
              <path
                d={path}
                fill="none"
                stroke={color}
                strokeWidth="2"
                strokeDasharray={s.dashArray ?? (s.dashed ? "5 3" : undefined)}
                data-step-mode={s.stepMode ?? "linear"}
              />
            ) : null}
            {pts.map((pt, pi) => {
              if (pt.outOfBounds) return null;
              if (pi !== 0 && pi !== pts.length - 1 && pi % stride !== 0) return null;
              const isHighlighted =
                hovered?.seriesId === s.id && hovered.pointIndex === pi;
              return (
                <circle
                  key={`lpt-${s.id}-${pi}`}
                  cx={pt.px}
                  cy={pt.py}
                  r={isHighlighted ? 5.5 : 4.5}
                  fill={isHighlighted ? color : "transparent"}
                  stroke={isHighlighted ? "var(--text-primary)" : "transparent"}
                  strokeWidth={isHighlighted ? 2 : 0}
                  tabIndex={0}
                  aria-label={`${s.label} (${formatDecimal(pt.x, 3)}, ${formatDecimal(pt.y, 3)})`}
                  className="cursor-pointer"
                  onMouseEnter={() =>
                    setHovered({ seriesId: s.id, pointIndex: pi, seriesLabel: s.label, x: pt.x, y: pt.y })
                  }
                  onFocus={() =>
                    setHovered({ seriesId: s.id, pointIndex: pi, seriesLabel: s.label, x: pt.x, y: pt.y })
                  }
                  onMouseLeave={() => setHovered(null)}
                  onBlur={() => setHovered(null)}
                />
              );
            })}
          </g>
        );
      })}

      {markers?.map((m, mi) => {
        if (!Number.isFinite(m.x) || !Number.isFinite(m.y)) return null;
        const mx = toX(m.x);
        const my = toY(m.y);
        const color = m.color ?? "var(--chart-3)";
        return (
          <g key={`mk-${mi}`}>
            <circle cx={mx} cy={my} r={4.5} fill={color} stroke="var(--bg-surface)" strokeWidth="1.5" />
            <text
              x={mx + (mx > pad.left + plotW * 0.72 ? -7 : 7)}
              y={my - 6}
              textAnchor={mx > pad.left + plotW * 0.72 ? "end" : "start"}
              fill="var(--text-primary)"
              fontSize="10"
              paintOrder="stroke"
              stroke="var(--bg-surface)"
              strokeWidth="3.5"
              strokeLinejoin="round"
            >
              {m.label}
            </text>
          </g>
        );
      })}
    </ChartFrame>
  );
}
