import { useState } from "react";
import { formatDecimal } from "@/lib/format";
import { ChartFrame } from "./ChartFrame";
import {
  buildLinearTicks,
  CHART_COLORS,
  DEFAULT_CHART_PADDING,
  finiteBounds,
  formatTick,
  scaleLinear,
} from "./chartUtils";

export interface LineCurveSeries {
  id: string;
  label: string;
  x: number[];
  y: number[];
  color?: string;
  dashed?: boolean;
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
  xLabel: string;
  yLabel: string;
  series: LineCurveSeries[];
  xDomain?: [number, number];
  yDomain?: [number, number];
  diagonalRef?: boolean;
  horizontalZero?: boolean;
  markers?: LineCurveMarker[];
  verticalRef?: { value: number; label: string };
  emptyMessage?: string;
}

export function LineCurveChart({
  title,
  description,
  xLabel,
  yLabel,
  series,
  xDomain,
  yDomain,
  diagonalRef = false,
  horizontalZero = false,
  markers,
  verticalRef,
  emptyMessage,
}: LineCurveChartProps) {
  const width = 640;
  const height = 270;
  const pad = DEFAULT_CHART_PADDING;
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const [hovered, setHovered] = useState<{
    seriesLabel: string;
    x: number;
    y: number;
  } | null>(null);

  const nonEmptySeries = series.filter((s) => s.x.length > 0 && s.y.length > 0);
  if (nonEmptySeries.length === 0) {
    return (
      <ChartFrame title={title} description={description} empty emptyMessage={emptyMessage}>
        {null}
      </ChartFrame>
    );
  }

  const allX = nonEmptySeries.flatMap((s) => s.x);
  const allY = nonEmptySeries.flatMap((s) => s.y);
  if (horizontalZero) allY.push(0);
  if (verticalRef && Number.isFinite(verticalRef.value)) allX.push(verticalRef.value);

  const [xMin, xMax] = xDomain ?? finiteBounds(allX, 0, 1);
  const [yMin, yMax] = yDomain ?? finiteBounds(allY, 0, 1);

  const toX = (x: number) => scaleLinear(x, xMin, xMax, pad.left, pad.left + plotW);
  const toY = (y: number) => scaleLinear(y, yMin, yMax, pad.top + plotH, pad.top);

  const xTicks = buildLinearTicks(xMin, xMax, 6);
  const yTicks = buildLinearTicks(yMin, yMax, 5);

  const legend = nonEmptySeries.map((s, idx) => ({
    label: s.label,
    color: s.color ?? CHART_COLORS[idx % CHART_COLORS.length] ?? "var(--chart-1)",
    dashed: s.dashed,
  }));

  return (
    <ChartFrame
      title={title}
      description={description}
      width={width}
      height={height}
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
            fontSize="9.5"
          >
            {verticalRef.label}
          </text>
        </g>
      ) : null}

      {nonEmptySeries.map((s, idx) => {
        const color = s.color ?? CHART_COLORS[idx % CHART_COLORS.length] ?? "var(--chart-1)";
        const len = Math.min(s.x.length, s.y.length);
        const pts: Array<{ px: number; py: number; x: number; y: number }> = [];
        for (let i = 0; i < len; i++) {
          const xv = s.x[i];
          const yv = s.y[i];
          if (typeof xv !== "number" || typeof yv !== "number" || !Number.isFinite(xv) || !Number.isFinite(yv)) {
            continue;
          }
          pts.push({ px: toX(xv), py: toY(yv), x: xv, y: yv });
        }
        const path = pts
          .map((pt, pi) => `${pi === 0 ? "M" : "L"} ${pt.px.toFixed(2)} ${pt.py.toFixed(2)}`)
          .join(" ");
        const stride = pts.length > 35 ? Math.ceil(pts.length / 35) : 1;

        return (
          <g key={s.id}>
            {path ? (
              <path
                d={path}
                fill="none"
                stroke={color}
                strokeWidth="2"
                strokeDasharray={s.dashed ? "5 3" : undefined}
              />
            ) : null}
            {pts.map((pt, pi) => {
              if (pi !== 0 && pi !== pts.length - 1 && pi % stride !== 0) return null;
              return (
                <circle
                  key={`lpt-${s.id}-${pi}`}
                  cx={pt.px}
                  cy={pt.py}
                  r={4.5}
                  fill="transparent"
                  stroke="transparent"
                  tabIndex={0}
                  aria-label={`${s.label} (${formatDecimal(pt.x, 3)}, ${formatDecimal(pt.y, 3)})`}
                  className="cursor-pointer focus:outline-none"
                  onMouseEnter={() => setHovered({ seriesLabel: s.label, x: pt.x, y: pt.y })}
                  onFocus={() => setHovered({ seriesLabel: s.label, x: pt.x, y: pt.y })}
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
              fontSize="9.5"
            >
              {m.label}
            </text>
          </g>
        );
      })}
    </ChartFrame>
  );
}
