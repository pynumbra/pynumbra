import type { ReactNode, RefObject } from "react";

export interface ChartLegendItem {
  label: string;
  color: string;
  dashed?: boolean;
  dashArray?: string;
}

export interface ChartFrameProps {
  title: string;
  description?: string;
  descriptionTitle?: string;
  width?: number;
  height?: number;
  containerRef?: RefObject<HTMLDivElement | null>;
  legend?: ChartLegendItem[];
  readout?: ReactNode;
  children: ReactNode;
  empty?: boolean;
  emptyMessage?: string;
  className?: string;
}

export function ChartFrame({
  title,
  description,
  descriptionTitle,
  width = 640,
  height = 280,
  containerRef,
  legend,
  readout,
  children,
  empty = false,
  emptyMessage = "No curve data available.",
  className = "",
}: ChartFrameProps) {
  return (
    <figure className={`space-y-1.5 ${className}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <figcaption className="min-w-0">
          <span className="text-xs font-semibold text-[var(--text-primary)]">{title}</span>
          {description ? (
            <span
              className="ml-2 text-[11px] text-[var(--text-muted)]"
              title={descriptionTitle}
            >
              {description}
            </span>
          ) : null}
        </figcaption>
        {legend && legend.length > 0 ? (
          <div className="flex flex-wrap items-center gap-3 text-[11px] text-[var(--text-secondary)]">
            {legend.map((item) => (
              <span key={item.label} className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <svg width="20" height="6" aria-hidden="true" className="shrink-0">
                  <line
                    x1="0"
                    y1="3"
                    x2="20"
                    y2="3"
                    stroke={item.color}
                    strokeWidth="2"
                    strokeDasharray={item.dashArray ?? (item.dashed ? "4 3" : undefined)}
                  />
                </svg>
                <span>{item.label}</span>
              </span>
            ))}
          </div>
        ) : null}
      </div>

      {empty ? (
        <div className="flex h-40 items-center justify-center rounded-md border border-dashed border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 px-4 text-xs text-[var(--text-muted)]">
          {emptyMessage}
        </div>
      ) : (
        <div
          ref={containerRef}
          className="overflow-hidden rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 p-2"
        >
          <svg
            viewBox={`0 0 ${width} ${height}`}
            width="100%"
            height={height}
            role="img"
            aria-label={title}
            className="block w-full select-none"
            style={{ maxHeight: `${height}px` }}
          >
            <title>{title}</title>
            {description ? <desc>{description}</desc> : null}
            {children}
          </svg>
        </div>
      )}

      {readout ? (
        <div
          aria-live="polite"
          className="min-h-[1.25rem] text-[11px] text-[var(--text-secondary)] tabular-nums"
        >
          {readout}
        </div>
      ) : null}
    </figure>
  );
}
