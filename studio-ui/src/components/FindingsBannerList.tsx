import { AlertTriangle, Info, ShieldAlert } from "lucide-react";
import { findingBadgeVariant } from "@/lib/format";
import type { FindingItem } from "@/lib/types";
import { Badge } from "@/components/ui/badge";

export interface FindingsBannerListProps {
  findings: FindingItem[];
  emptyMessage?: string;
  compact?: boolean;
}

export function FindingsBannerList({
  findings,
  emptyMessage,
  compact = false,
}: FindingsBannerListProps) {
  if (findings.length === 0) {
    if (!emptyMessage) return null;
    return (
      <p className="text-xs text-[var(--text-secondary)]">{emptyMessage}</p>
    );
  }

  return (
    <ul className={compact ? "space-y-1.5" : "space-y-2"} aria-label="Findings">
      {findings.map((finding, idx) => {
        const variant = findingBadgeVariant(finding.severity);
        const borderClass =
          variant === "error"
            ? "border-[var(--sem-error-border)] bg-[var(--sem-error-bg)]"
            : variant === "warning"
              ? "border-[var(--sem-warning-border)] bg-[var(--sem-warning-bg)]"
              : "border-[var(--sem-info-border)] bg-[var(--sem-info-bg)]";
        const iconClass =
          variant === "error"
            ? "text-[var(--sem-error-text)]"
            : variant === "warning"
              ? "text-[var(--sem-warning-text)]"
              : "text-[var(--sem-info-text)]";
        return (
          <li
            key={`${finding.code}-${idx}`}
            className={`flex items-start gap-2.5 rounded-md border px-3 py-2 text-xs ${borderClass}`}
          >
            {variant === "error" ? (
              <ShieldAlert className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${iconClass}`} />
            ) : variant === "warning" ? (
              <AlertTriangle className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${iconClass}`} />
            ) : (
              <Info className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${iconClass}`} />
            )}
            <div className="min-w-0 flex-1 space-y-1">
              <div className="flex flex-wrap items-center gap-1.5">
                <Badge variant={variant} className="uppercase">
                  {finding.severity}
                </Badge>
                <span className="font-mono text-[10px] [overflow-wrap:anywhere] text-[var(--text-secondary)]">
                  {finding.code}
                </span>
                {finding.source ? (
                  <Badge variant="neutral">{finding.source}</Badge>
                ) : null}
              </div>
              <p className="break-words text-[11px] leading-relaxed text-[var(--text-primary)]">
                {finding.message}
              </p>
            </div>
          </li>
        );
      })}
    </ul>
  );
}
