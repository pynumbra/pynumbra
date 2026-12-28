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
  defaultUnavailableBadge?: string;
  defaultUnavailableReason?: string;
}

export interface SectionAvailability {
  available: boolean;
  badge?: string;
  reason?: string;
}

export const NAV_ITEMS: NavItemConfig[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  {
    id: "mpr",
    label: "3-View MPR",
    icon: Layers,
    imagingOnly: true,
    defaultUnavailableBadge: "No imaging",
    defaultUnavailableReason: "no imaging volumes in active session",
  },
  {
    id: "neural",
    label: "Neural Explorer",
    icon: Cpu,
    imagingOnly: true,
    defaultUnavailableBadge: "No imaging",
    defaultUnavailableReason: "no imaging volumes in active session",
  },
  {
    id: "cohort",
    label: "Cohort & Integrity",
    icon: ShieldCheck,
    defaultUnavailableBadge: "No cohort",
    defaultUnavailableReason: "no cohort evaluation or tabular integrity data in active session",
  },
  {
    id: "analytics",
    label: "Survival & Analytics",
    icon: Activity,
    defaultUnavailableBadge: "No data",
    defaultUnavailableReason: "no survival, calibration, decision-curve, or dose analytics in active session",
  },
  {
    id: "discovery",
    label: "Discovery & NLP",
    icon: Search,
    defaultUnavailableBadge: "No discovery",
    defaultUnavailableReason: "no failure discovery, PCA, intervention, or NLP audit data in active session",
  },
  {
    id: "models",
    label: "Models & Provenance",
    icon: GitBranch,
    defaultUnavailableBadge: "No data",
    defaultUnavailableReason: "no model metadata, comparisons, or manifests in active session",
  },
];

export interface SidebarProps {
  activeSection: NavSectionId;
  onSelectSection: (section: NavSectionId) => void;
  collapsed: boolean;
  onToggleCollapsed: () => void;
  hasImaging: boolean;
  availability?: Partial<Record<NavSectionId, SectionAvailability>>;
}

export function Sidebar({
  activeSection,
  onSelectSection,
  collapsed,
  onToggleCollapsed,
  hasImaging,
  availability,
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
          const explicit = availability?.[item.id];
          const isAvailable =
            explicit !== undefined
              ? explicit.available
              : !(item.imagingOnly && !hasImaging);
          const isDimmed = !isAvailable;
          const badgeLabel = isDimmed
            ? (explicit?.badge ?? item.defaultUnavailableBadge ?? "No data")
            : undefined;
          const reasonText = isDimmed
            ? (explicit?.reason ?? item.defaultUnavailableReason ?? "no data in active session")
            : undefined;
          const tooltipText = isDimmed
            ? `${item.label} — ${reasonText} (click to view empty state)`
            : collapsed
              ? item.label
              : undefined;

          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectSection(item.id)}
              aria-label={collapsed ? item.label : undefined}
              title={tooltipText}
              aria-current={isActive ? "page" : undefined}
              data-unavailable={isDimmed ? "true" : "false"}
              data-availability-badge={badgeLabel}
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
              <Icon className={cn("h-4 w-4 shrink-0", isDimmed && !isActive && "opacity-60")} />
              {!collapsed ? (
                <>
                  <span className="min-w-0 flex-1 whitespace-nowrap">{item.label}</span>
                  {badgeLabel ? (
                    <Badge
                      variant="neutral"
                      className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap px-1.5 py-0 text-[10px]"
                    >
                      <Lock className="h-2.5 w-2.5 shrink-0" aria-hidden="true" />
                      <span>{badgeLabel}</span>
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
