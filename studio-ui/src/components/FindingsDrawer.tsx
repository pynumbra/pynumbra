import { countFindingsBySeverity } from "@/lib/format";
import type { FindingItem, FindingSeverity } from "@/lib/types";
import { Badge } from "./ui/badge";
import { Dialog } from "./ui/dialog";

export interface FindingsDrawerProps {
  open: boolean;
  onClose: () => void;
  findings: FindingItem[];
}

function severityBadgeVariant(
  severity: FindingSeverity,
): "info" | "warning" | "error" {
  switch (severity) {
    case "critical":
    case "error":
      return "error";
    case "warning":
      return "warning";
    case "info":
      return "info";
  }
}

export function FindingsDrawer({ open, onClose, findings }: FindingsDrawerProps) {
  const counts = countFindingsBySeverity(findings);

  return (
    <Dialog
      open={open}
      onClose={onClose}
      variant="drawer"
      title="Session Findings"
      description="Structured warnings, errors, and informational checks emitted by PyNumbra."
    >
      <div className="mb-4 flex flex-wrap items-center gap-2 border-b border-[var(--border-subtle)] pb-3">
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
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 p-6 text-center">
          <p className="text-xs font-medium text-[var(--text-primary)]">No findings reported</p>
          <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
            Active session emitted no warnings, errors, or informational notices.
          </p>
        </div>
      ) : (
        <ul className="space-y-2.5" data-testid="findings-list">
          {findings.map((finding, idx) => (
            <li
              key={`${finding.severity}-${finding.code}-${idx}`}
              className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3"
              data-severity={finding.severity}
            >
              <div className="flex items-center justify-between gap-2">
                <Badge variant={severityBadgeVariant(finding.severity)}>
                  {finding.severity.toUpperCase()}
                </Badge>
                {finding.source ? (
                  <span className="text-[10px] text-[var(--text-muted)]">{finding.source}</span>
                ) : null}
              </div>
              <p className="mt-1.5 font-mono text-[11px] text-[var(--text-secondary)] [overflow-wrap:anywhere]">
                {finding.code}
              </p>
              <p className="mt-1 text-xs text-[var(--text-primary)] leading-relaxed">
                {finding.message}
              </p>
            </li>
          ))}
        </ul>
      )}
    </Dialog>
  );
}
