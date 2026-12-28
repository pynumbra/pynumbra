import {
  AlertTriangle,
  Download,
  Info,
  Moon,
  Plus,
  Sun,
} from "lucide-react";
import { countFindingsBySeverity } from "@/lib/format";
import type { FindingItem, NavSectionId, WorkspaceStatusPayload } from "@/lib/types";
import { NAV_ITEMS } from "./Sidebar";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";

export interface TopBarProps {
  activeSection: NavSectionId;
  hasImaging: boolean;
  status: WorkspaceStatusPayload | null;
  findings: FindingItem[];
  theme: "dark" | "light";
  onToggleTheme: () => void;
  onOpenFindings: () => void;
  onOpenLoadData: () => void;
}

export function TopBar({
  activeSection,
  hasImaging,
  status,
  findings,
  theme,
  onToggleTheme,
  onOpenFindings,
  onOpenLoadData,
}: TopBarProps) {
  const sectionLabel =
    NAV_ITEMS.find((item) => item.id === activeSection)?.label ?? "Overview";

  const counts = countFindingsBySeverity(findings);
  const severeCount = counts.critical + counts.error;
  const hasWarnings = counts.warning > 0;
  const findingsVariant = severeCount > 0 ? "error" : hasWarnings ? "warning" : "neutral";

  const showActiveModel =
    hasImaging &&
    status !== null &&
    status.active_model_key !== null &&
    status.active_model_compatible !== false;

  return (
    <header className="flex h-11 shrink-0 items-center justify-between gap-3 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4">
      <div className="flex min-w-0 items-center gap-2 text-xs">
        <span className="hidden sm:inline text-[var(--text-muted)]">PyNumbra Studio</span>
        <span className="hidden sm:inline text-[var(--text-muted)]">/</span>
        <span className="truncate font-semibold text-[var(--text-primary)]">{sectionLabel}</span>
        {showActiveModel ? (
          <Badge variant="neutral" className="hidden md:inline-flex font-mono" data-testid="header-active-model">
            {status.active_model_key}
          </Badge>
        ) : (
          <Badge variant="neutral" className="hidden md:inline-flex" data-testid="header-session-badge">
            {hasImaging ? "No active model" : "Tabular mode"}
          </Badge>
        )}
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <button
          type="button"
          onClick={onOpenFindings}
          data-testid="findings-pill"
          className="inline-flex items-center cursor-pointer rounded-full focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
          aria-label={`Open findings drawer (${findings.length} findings)`}
        >
          <Badge variant={findingsVariant} className="tabular-nums hover:opacity-90">
            {severeCount > 0 || hasWarnings ? (
              <AlertTriangle className="h-3 w-3" />
            ) : (
              <Info className="h-3 w-3" />
            )}
            <span>
              {findings.length} {findings.length === 1 ? "finding" : "findings"}
            </span>
          </Badge>
        </button>

        <Badge variant="neutral" className="hidden lg:inline-flex">
          Research Use Only
        </Badge>

        <Button
          variant="default"
          size="default"
          onClick={onOpenLoadData}
          data-testid="btn-open-load-data"
        >
          <Plus className="h-3.5 w-3.5" />
          <span>Load Data</span>
        </Button>

        <Button
          variant="secondary"
          size="icon"
          onClick={onToggleTheme}
          aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
          title={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
        >
          {theme === "dark" ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
        </Button>

        <a
          href="/api/export/session.json"
          download="pynumbra-studio-session.json"
          className="inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 text-xs font-medium text-[var(--text-primary)] transition-colors hover:border-[var(--border-strong)] hover:bg-[var(--bg-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
        >
          <Download className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">Export JSON</span>
        </a>
      </div>
    </header>
  );
}
