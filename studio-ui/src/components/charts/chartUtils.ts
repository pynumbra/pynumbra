import { useEffect, useState, type RefObject } from "react";

export const CHART_COLORS = [
  "var(--chart-1)",
  "var(--chart-2)",
  "var(--chart-3)",
  "var(--chart-4)",
  "var(--chart-5)",
  "var(--chart-6)",
] as const;

export const CHART_DASH_PATTERNS: ReadonlyArray<string | undefined> = [
  undefined,
  "6 3",
  "2 3",
  "8 3 2 3",
  "10 3",
  "3 2 1 2",
];

export function useChartWidth(
  containerRef: RefObject<HTMLDivElement | null>,
  fallbackWidth = 640,
): number {
  const [width, setWidth] = useState(fallbackWidth);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => {
      const next = Math.round(el.getBoundingClientRect().width - 16);
      if (Number.isFinite(next) && next >= 260) {
        setWidth(next);
      }
    };
    update();
    if (typeof ResizeObserver === "undefined") {
      return;
    }
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, [containerRef]);

  return width;
}

export interface ChartPadding {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

export const DEFAULT_CHART_PADDING: ChartPadding = {
  top: 18,
  right: 22,
  bottom: 42,
  left: 54,
};

export function finiteBounds(values: Array<number | null | undefined>, fallbackMin = 0, fallbackMax = 1): [number, number] {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const v of values) {
    if (typeof v !== "number" || !Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return [fallbackMin, fallbackMax];
  }
  if (min === max) {
    const pad = min === 0 ? 1 : Math.abs(min) * 0.1;
    return [min - pad, max + pad];
  }
  return [min, max];
}

export function buildLinearTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max) || count < 2) {
    return [0, 1];
  }
  if (min === max) return [min];
  const step = (max - min) / (count - 1);
  const ticks: number[] = [];
  for (let i = 0; i < count; i++) {
    ticks.push(min + step * i);
  }
  return ticks;
}

export function buildLinearTicksWithZero(min: number, max: number, count = 5): number[] {
  const base = buildLinearTicks(min, max, count);
  if (!Number.isFinite(min) || !Number.isFinite(max) || min > 0 || max < 0 || min === max) {
    return base;
  }
  const span = max - min;
  const hasZero = base.some((t) => Math.abs(t) <= span * 1e-6);
  if (hasZero) return base.map((t) => (Math.abs(t) <= span * 1e-6 ? 0 : t));
  const filtered = base.filter((t) => Math.abs(t) >= span * 0.08);
  filtered.push(0);
  return filtered.sort((a, b) => a - b);
}

export function scaleLinear(
  value: number,
  domainMin: number,
  domainMax: number,
  rangeMin: number,
  rangeMax: number,
): number {
  if (domainMax === domainMin) return (rangeMin + rangeMax) / 2;
  const ratio = (value - domainMin) / (domainMax - domainMin);
  return rangeMin + ratio * (rangeMax - rangeMin);
}

export function formatTick(value: number, maxDigits = 2): string {
  if (!Number.isFinite(value)) return "";
  if (Math.abs(value) >= 100) return Math.round(value).toString();
  if (Math.abs(value) >= 10) return value.toFixed(1).replace(/\.0$/, "");
  if (Math.abs(value) === 0) return "0";
  return value.toFixed(maxDigits).replace(/\.?0+$/, "");
}

export function buildStepPath(
  points: Array<{ x: number; y: number }>,
  mode: "post" | "pre" = "post",
): string {
  if (points.length === 0) return "";
  const first = points[0];
  if (!first) return "";
  let d = `M ${first.x.toFixed(2)} ${first.y.toFixed(2)}`;
  for (let i = 1; i < points.length; i++) {
    const prev = points[i - 1];
    const curr = points[i];
    if (!prev || !curr) continue;
    if (mode === "pre") {
      d += ` L ${prev.x.toFixed(2)} ${curr.y.toFixed(2)} L ${curr.x.toFixed(2)} ${curr.y.toFixed(2)}`;
    } else {
      d += ` L ${curr.x.toFixed(2)} ${prev.y.toFixed(2)} L ${curr.x.toFixed(2)} ${curr.y.toFixed(2)}`;
    }
  }
  return d;
}

export function buildStepBandPath(
  upper: Array<{ x: number; y: number }>,
  lower: Array<{ x: number; y: number }>,
): string {
  if (upper.length < 2 || lower.length !== upper.length) return "";
  const firstU = upper[0];
  if (!firstU) return "";
  let d = `M ${firstU.x.toFixed(2)} ${firstU.y.toFixed(2)}`;
  for (let i = 1; i < upper.length; i++) {
    const prev = upper[i - 1];
    const curr = upper[i];
    if (!prev || !curr) continue;
    d += ` L ${curr.x.toFixed(2)} ${prev.y.toFixed(2)} L ${curr.x.toFixed(2)} ${curr.y.toFixed(2)}`;
  }
  for (let i = lower.length - 1; i >= 0; i--) {
    const curr = lower[i];
    if (!curr) continue;
    if (i === lower.length - 1) {
      d += ` L ${curr.x.toFixed(2)} ${curr.y.toFixed(2)}`;
    } else {
      const next = lower[i + 1];
      if (!next) continue;
      d += ` L ${next.x.toFixed(2)} ${curr.y.toFixed(2)} L ${curr.x.toFixed(2)} ${curr.y.toFixed(2)}`;
    }
  }
  return `${d} Z`;
}
