import { useRef, useState } from "react";
import { formatDecimal } from "@/lib/format";
import { ChartFrame } from "./ChartFrame";
import {
  buildLinearTicks,
  buildStepBandPath,
  buildStepPath,
  CHART_COLORS,
  DEFAULT_CHART_PADDING,
  finiteBounds,
  formatTick,
  scaleLinear,
  useChartWidth,
} from "./chartUtils";

export interface StepCurveSeries {
  id: string;
  label: string;
  times: number[];
  values: number[];
  ciLow?: Array<number | null>;
  ciHigh?: Array<number | null>;
  censoredTimes?: number[];
  censoredValues?: number[];
  color?: string;
  dashed?: boolean;
  dashArray?: string;
}

export interface StepCurveChartProps {
  title: string;
  description?: string;
  xLabel: string;
  yLabel: string;
  series: StepCurveSeries[];
  yDomain?: [number, number];
  horizontalRef?: { value: number; label: string };
  verticalRef?: { value: number; label: string };
  emptyMessage?: string;
  height?: number;
}

export function StepCurveChart({
  title,
  description,
  xLabel,
  yLabel,
  series,
  yDomain = [0, 1],
  horizontalRef,
  verticalRef,
  emptyMessage,
  height = 250,
}: StepCurveChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const width = useChartWidth(containerRef, 640);
  const pad = DEFAULT_CHART_PADDING;
  const plotW = Math.max(120, width - pad.left - pad.right);
  const plotH = Math.max(120, height - pad.top - pad.bottom);

  const [hovered, setHovered] = useState<{
    seriesId: string;
    pointIndex: number;
    seriesLabel: string;
    time: number;
    value: number;
    ciLow?: number | null;
    ciHigh?: number | null;
    source: "hover" | "focus";
  } | null>(null);

  const nonEmptySeries = series.filter((s) => s.times.length > 0 && s.values.length > 0);
  if (nonEmptySeries.length === 0) {
    return (
      <ChartFrame title={title} description={description} empty emptyMessage={emptyMessage}>
        {null}
      </ChartFrame>
    );
  }

  const allTimes = nonEmptySeries.flatMap((s) => [...s.times, ...(s.censoredTimes ?? [])]);
  if (verticalRef && Number.isFinite(verticalRef.value)) allTimes.push(verticalRef.value);
  const [rawXMin, rawXMax] = finiteBounds(allTimes, 0, 1);
  const xMin = Math.min(0, rawXMin);
  const xMax = rawXMax <= xMin ? xMin + 1 : rawXMax;
  const [yMin, yMax] = yDomain;

  const toX = (x: number) => scaleLinear(x, xMin, xMax, pad.left, pad.left + plotW);
  const toY = (y: number) => scaleLinear(y, yMin, yMax, pad.top + plotH, pad.top);

  const xTicks = buildLinearTicks(xMin, xMax, 6);
  const yTicks = buildLinearTicks(yMin, yMax, 5);

  const legend = nonEmptySeries.map((s, idx) => ({
    label: s.label,
    color: s.color ?? CHART_COLORS[idx % CHART_COLORS.length] ?? "var(--chart-1)",
    dashed: s.dashed,
    dashArray: s.dashArray,
  }));

  return (
    <ChartFrame
      title={title}
      description={description}
      width={width}
      height={height}
      containerRef={containerRef}
      legend={legend}
      readout={
        hovered ? (
          <span>
            <strong>{hovered.seriesLabel}</strong> — {xLabel}: {formatDecimal(hovered.time, 2)},{" "}
            {yLabel}: {formatDecimal(hovered.value, 3)}
            {hovered.ciLow != null && hovered.ciHigh != null
              ? ` (CI [${formatDecimal(hovered.ciLow, 3)}, ${formatDecimal(hovered.ciHigh, 3)}])`
              : ""}
          </span>
        ) : (
          <span className="text-[var(--text-muted)]">
            Hover or focus a data point to inspect exact backend values.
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
            {formatTick(t, 1)}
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

      {/* Axis labels */}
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

      {/* Optional reference lines */}
      {horizontalRef && Number.isFinite(horizontalRef.value) ? (
        <g>
          <line
            x1={pad.left}
            x2={pad.left + plotW}
            y1={toY(horizontalRef.value)}
            y2={toY(horizontalRef.value)}
            stroke="var(--chart-ref)"
            strokeWidth="1"
            strokeDasharray="4 4"
          />
          <text
            x={pad.left + plotW - 4}
            y={toY(horizontalRef.value) - 4}
            textAnchor="end"
            fill="var(--chart-ref)"
            fontSize="10"
          >
            {horizontalRef.label}
          </text>
        </g>
      ) : null}
      {verticalRef && Number.isFinite(verticalRef.value) ? (
        <g>
          <line
            x1={toX(verticalRef.value)}
            x2={toX(verticalRef.value)}
            y1={pad.top}
            y2={pad.top + plotH}
            stroke="var(--chart-ref)"
            strokeWidth="1"
            strokeDasharray="4 4"
          />
          <text
            x={
              toX(verticalRef.value) > pad.left + plotW * 0.72
                ? Math.max(pad.left + 4, toX(verticalRef.value) - 4)
                : Math.min(pad.left + plotW - 4, toX(verticalRef.value) + 4)
            }
            y={pad.top + 11}
            textAnchor={toX(verticalRef.value) > pad.left + plotW * 0.72 ? "end" : "start"}
            fill="var(--chart-ref)"
            fontSize="10"
          >
            {verticalRef.label}
          </text>
        </g>
      ) : null}

      {/* CI bands */}
      {nonEmptySeries.map((s, idx) => {
        if (!s.ciLow || !s.ciHigh) return null;
        const len = Math.min(s.times.length, s.ciLow.length, s.ciHigh.length);
        const upperPts: Array<{ x: number; y: number }> = [];
        const lowerPts: Array<{ x: number; y: number }> = [];
        for (let i = 0; i < len; i++) {
          const t = s.times[i];
          const lo = s.ciLow[i];
          const hi = s.ciHigh[i];
          if (typeof t !== "number" || typeof lo !== "number" || typeof hi !== "number") continue;
          if (!Number.isFinite(t) || !Number.isFinite(lo) || !Number.isFinite(hi)) continue;
          upperPts.push({ x: toX(t), y: toY(Math.max(yMin, Math.min(yMax, hi))) });
          lowerPts.push({ x: toX(t), y: toY(Math.max(yMin, Math.min(yMax, lo))) });
        }
        const bandPath = buildStepBandPath(upperPts, lowerPts);
        if (!bandPath) return null;
        const color = s.color ?? CHART_COLORS[idx % CHART_COLORS.length] ?? "var(--chart-1)";
        return (
          <path
            key={`band-${s.id}`}
            d={bandPath}
            fill={color}
            fillOpacity={nonEmptySeries.length === 1 ? 0.16 : 0.1}
            stroke="none"
          />
        );
      })}

      {/* Curves, censor ticks, and interactive markers */}
      {nonEmptySeries.map((s, idx) => {
        const color = s.color ?? CHART_COLORS[idx % CHART_COLORS.length] ?? "var(--chart-1)";
        const len = Math.min(s.times.length, s.values.length);
        const pts: Array<{
          x: number;
          y: number;
          time: number;
          value: number;
          ciLow: number | null;
          ciHigh: number | null;
        }> = [];
        for (let i = 0; i < len; i++) {
          const t = s.times[i];
          const v = s.values[i];
          if (typeof t !== "number" || typeof v !== "number" || !Number.isFinite(t) || !Number.isFinite(v)) {
            continue;
          }
          pts.push({
            x: toX(t),
            y: toY(Math.max(yMin, Math.min(yMax, v))),
            time: t,
            value: v,
            ciLow: s.ciLow?.[i] ?? null,
            ciHigh: s.ciHigh?.[i] ?? null,
          });
        }
        const path = buildStepPath(pts);
        const stride = pts.length > 40 ? Math.ceil(pts.length / 40) : 1;

        return (
          <g key={s.id}>
            {path ? (
              <path
                d={path}
                fill="none"
                stroke={color}
                strokeWidth="2"
                strokeDasharray={s.dashArray ?? (s.dashed ? "5 3" : undefined)}
              />
            ) : null}

            {/* Censor ticks */}
            {s.censoredTimes && s.censoredValues
              ? s.censoredTimes.map((ct, ci) => {
                  const cv = s.censoredValues?.[ci];
                  if (typeof cv !== "number" || !Number.isFinite(ct) || !Number.isFinite(cv)) {
                    return null;
                  }
                  const cx = toX(ct);
                  const cy = toY(Math.max(yMin, Math.min(yMax, cv)));
                  return (
                    <line
                      key={`cens-${s.id}-${ci}`}
                      x1={cx}
                      x2={cx}
                      y1={cy - 4}
                      y2={cy + 4}
                      stroke={color}
                      strokeWidth="1.5"
                    />
                  );
                })
              : null}

            {/* Focusable/hoverable sample targets */}
            {pts.map((pt, pi) => {
              if (pi !== 0 && pi !== pts.length - 1 && pi % stride !== 0) return null;
              const isHighlighted =
                hovered?.seriesId === s.id && hovered.pointIndex === pi;
              return (
                <circle
                  key={`pt-${s.id}-${pi}`}
                  cx={pt.x}
                  cy={pt.y}
                  r={isHighlighted ? 5.5 : 4.5}
                  fill={isHighlighted ? color : "transparent"}
                  stroke={isHighlighted ? "var(--text-primary)" : "transparent"}
                  strokeWidth={isHighlighted ? 2 : 0}
                  tabIndex={0}
                  aria-label={`${s.label} at ${formatDecimal(pt.time, 2)}: ${formatDecimal(pt.value, 3)}`}
                  className="cursor-pointer"
                  onMouseEnter={() =>
                    setHovered({
                      seriesId: s.id,
                      pointIndex: pi,
                      seriesLabel: s.label,
                      time: pt.time,
                      value: pt.value,
                      ciLow: pt.ciLow,
                      ciHigh: pt.ciHigh,
                      source: "hover",
                    })
                  }
                  onFocus={() =>
                    setHovered({
                      seriesId: s.id,
                      pointIndex: pi,
                      seriesLabel: s.label,
                      time: pt.time,
                      value: pt.value,
                      ciLow: pt.ciLow,
                      ciHigh: pt.ciHigh,
                      source: "focus",
                    })
                  }
                  onMouseLeave={() => setHovered(null)}
                  onBlur={() => setHovered(null)}
                />
              );
            })}
          </g>
        );
      })}
    </ChartFrame>
  );
}
