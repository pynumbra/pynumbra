import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Cpu,
  GitBranch,
  Layers,
  LayoutDashboard,
  Lock,
  Search,
  ShieldCheck,
} from "lucide-react";
import type { ComponentType } from "react";
import type { NavSectionId } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Badge } from "./ui/badge";

export interface NavItemConfig {
  id: NavSectionId;
  label: string;
  icon: ComponentType<{ className?: string }>;
  imagingOnly?: boolean;
}

export const NAV_ITEMS: NavItemConfig[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "mpr", label: "3-View MPR", icon: Layers, imagingOnly: true },
  { id: "neural", label: "Neural Explorer", icon: Cpu, imagingOnly: true },
  { id: "cohort", label: "Cohort & Integrity", icon: ShieldCheck },
  { id: "analytics", label: "Survival & Analytics", icon: Activity },
  { id: "discovery", label: "Discovery & NLP", icon: Search },
  { id: "models", label: "Models & Provenance", icon: GitBranch },
];

export interface SidebarProps {
  activeSection: NavSectionId;
  onSelectSection: (section: NavSectionId) => void;
  collapsed: boolean;
  onToggleCollapsed: () => void;
  hasImaging: boolean;
}

export function Sidebar({
  activeSection,
  onSelectSection,
  collapsed,
  onToggleCollapsed,
  hasImaging,
}: SidebarProps) {
  return (
    <aside
      aria-label="Primary navigation"
      className={cn(
        "flex h-full shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] transition-[width] duration-150",
        collapsed ? "w-14" : "w-64",
      )}
    >
      <div
        className={cn(
          "flex h-11 items-center border-b border-[var(--border-subtle)] px-3",
          collapsed ? "justify-center" : "justify-between",
        )}
      >
        {!collapsed ? (
          <div className="flex items-center gap-2 min-w-0">
            <span className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded bg-[var(--accent-muted)] text-[11px] font-bold text-[var(--accent-text)]">
              P
            </span>
            <span className="truncate text-xs font-semibold tracking-tight text-[var(--text-primary)]">
              PyNumbra Studio
            </span>
          </div>
        ) : (
          <span
            className="inline-flex h-6 w-6 items-center justify-center rounded bg-[var(--accent-muted)] text-[11px] font-bold text-[var(--accent-text)]"
            title="PyNumbra Studio"
          >
            P
          </span>
        )}
      </div>

      <nav className="flex-1 space-y-0.5 overflow-y-auto p-2">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activeSection === item.id;
          const isDimmed = Boolean(item.imagingOnly && !hasImaging);
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectSection(item.id)}
              title={
                collapsed
                  ? isDimmed
                    ? `${item.label} (no imaging volumes)`
                    : item.label
                  : undefined
              }
              aria-current={isActive ? "page" : undefined}
              data-unavailable={isDimmed ? "true" : "false"}
              className={cn(
                "flex w-full items-center gap-2 rounded-md px-2 py-2 text-left text-xs transition-colors cursor-pointer",
                collapsed && "justify-center px-0",
                isActive
                  ? "bg-[var(--accent-muted)] text-[var(--accent-text)] font-medium"
                  : isDimmed
                    ? "text-[var(--text-muted)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-secondary)]"
                    : "text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]",
              )}
            >
              <Icon className="h-4 w-4 shrink-0" />
              {!collapsed ? (
                <>
                  <span className="min-w-0 flex-1 whitespace-nowrap">{item.label}</span>
                  {isDimmed ? (
                    <Badge
                      variant="neutral"
                      className="inline-flex shrink-0 items-center gap-1 px-1.5 py-0 text-[10px]"
                    >
                      <Lock className="h-2.5 w-2.5 shrink-0" aria-hidden="true" />
                      <span>No imaging</span>
                    </Badge>
                  ) : null}
                </>
              ) : null}
            </button>
          );
        })}
      </nav>

      <div className="border-t border-[var(--border-subtle)] p-2">
        <button
          type="button"
          onClick={onToggleCollapsed}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          className={cn(
            "flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-[11px] text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)] cursor-pointer",
            collapsed && "justify-center px-0",
          )}
        >
          {collapsed ? (
            <ChevronRight className="h-3.5 w-3.5" />
          ) : (
            <>
              <ChevronLeft className="h-3.5 w-3.5" />
              <span>Collapse</span>
            </>
          )}
        </button>
      </div>
    </aside>
  );
}
