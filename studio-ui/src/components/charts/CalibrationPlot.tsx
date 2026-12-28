import { useRef, useState } from "react";
import { formatCount, formatDecimal } from "@/lib/format";
import { ChartFrame } from "./ChartFrame";
import {
  buildLinearTicks,
  CHART_COLORS,
  DEFAULT_CHART_PADDING,
  formatTick,
  scaleLinear,
  useChartWidth,
} from "./chartUtils";

export interface CalibrationPoint {
  predicted: number | null;
  observed: number | null;
  count?: number;
}

export interface CalibrationSeries {
  id: string;
  label: string;
  points: CalibrationPoint[];
  color?: string;
  dashed?: boolean;
}

export interface CalibrationPlotProps {
  title: string;
  description?: string;
  xLabel?: string;
  yLabel?: string;
  series: CalibrationSeries[];
  emptyMessage?: string;
}

export function CalibrationPlot({
  title,
  description,
  xLabel = "Predicted probability",
  yLabel = "Observed frequency",
  series,
  emptyMessage = "No finite calibration bins available.",
}: CalibrationPlotProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const width = useChartWidth(containerRef, 560);
  const height = 250;
  const pad = DEFAULT_CHART_PADDING;
  const plotW = Math.max(120, width - pad.left - pad.right);
  const plotH = Math.max(120, height - pad.top - pad.bottom);

  const [hovered, setHovered] = useState<{
    seriesId: string;
    pointIndex: number;
    seriesLabel: string;
    predicted: number;
    observed: number;
    count?: number;
  } | null>(null);

  const validSeries = series
    .map((s) => ({
      ...s,
      validPoints: s.points.filter(
        (p): p is { predicted: number; observed: number; count?: number } =>
          typeof p.predicted === "number" &&
          Number.isFinite(p.predicted) &&
          typeof p.observed === "number" &&
          Number.isFinite(p.observed),
      ),
    }))
    .filter((s) => s.validPoints.length > 0);

  if (validSeries.length === 0) {
    return (
      <ChartFrame title={title} description={description} empty emptyMessage={emptyMessage}>
        {null}
      </ChartFrame>
    );
  }

  const toX = (x: number) => scaleLinear(x, 0, 1, pad.left, pad.left + plotW);
  const toY = (y: number) => scaleLinear(y, 0, 1, pad.top + plotH, pad.top);
  const ticks = buildLinearTicks(0, 1, 5);

  const legend = [
    { label: "Ideal (y = x)", color: "var(--chart-ref)", dashed: true },
    ...validSeries.map((s, idx) => ({
      label: s.label,
      color: s.color ?? CHART_COLORS[idx % CHART_COLORS.length] ?? "var(--chart-1)",
      dashed: s.dashed,
    })),
  ];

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
            <strong>{hovered.seriesLabel}</strong> — Predicted:{" "}
            {formatDecimal(hovered.predicted, 3)}, Observed: {formatDecimal(hovered.observed, 3)}
            {hovered.count != null ? ` (n=${formatCount(hovered.count)})` : ""}
          </span>
        ) : (
          <span className="text-[var(--text-muted)]">
            Hover or focus a calibration bin marker to inspect predicted vs. observed values.
          </span>
        )
      }
    >
      {ticks.map((t) => (
        <g key={`grid-${t}`}>
          <line
            x1={pad.left}
            x2={pad.left + plotW}
            y1={toY(t)}
            y2={toY(t)}
            stroke="var(--chart-grid)"
            strokeWidth="1"
          />
          <line
            x1={toX(t)}
            x2={toX(t)}
            y1={pad.top}
            y2={pad.top + plotH}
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

      {/* Identity diagonal y = x */}
      <line
        x1={toX(0)}
        y1={toY(0)}
        x2={toX(1)}
        y2={toY(1)}
        stroke="var(--chart-ref)"
        strokeWidth="1.25"
        strokeDasharray="5 4"
      />

      {validSeries.map((s, idx) => {
        const color = s.color ?? CHART_COLORS[idx % CHART_COLORS.length] ?? "var(--chart-1)";
        const sorted = [...s.validPoints].sort((a, b) => a.predicted - b.predicted);
        const path = sorted
          .map((p, pi) => `${pi === 0 ? "M" : "L"} ${toX(p.predicted).toFixed(2)} ${toY(p.observed).toFixed(2)}`)
          .join(" ");
        return (
          <g key={s.id}>
            {sorted.length >= 2 ? (
              <path
                d={path}
                fill="none"
                stroke={color}
                strokeWidth="2"
                strokeDasharray={s.dashed ? "4 3" : undefined}
              />
            ) : null}
            {sorted.map((p, pi) => {
              const isHighlighted =
                hovered?.seriesId === s.id && hovered.pointIndex === pi;
              return (
                <circle
                  key={`cpt-${s.id}-${pi}`}
                  cx={toX(p.predicted)}
                  cy={toY(p.observed)}
                  r={isHighlighted ? 6 : 4.5}
                  fill={color}
                  stroke={isHighlighted ? "var(--text-primary)" : "var(--bg-surface)"}
                  strokeWidth={isHighlighted ? 2.5 : 1.5}
                  tabIndex={0}
                  aria-label={`${s.label}: predicted ${formatDecimal(p.predicted, 3)}, observed ${formatDecimal(p.observed, 3)}`}
                  className="cursor-pointer"
                  onMouseEnter={() =>
                    setHovered({
                      seriesId: s.id,
                      pointIndex: pi,
                      seriesLabel: s.label,
                      predicted: p.predicted,
                      observed: p.observed,
                      count: p.count,
                    })
                  }
                  onFocus={() =>
                    setHovered({
                      seriesId: s.id,
                      pointIndex: pi,
                      seriesLabel: s.label,
                      predicted: p.predicted,
                      observed: p.observed,
                      count: p.count,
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
