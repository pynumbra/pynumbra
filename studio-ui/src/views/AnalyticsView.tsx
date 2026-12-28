import { useRef, useState, type KeyboardEvent } from "react";
import { Badge } from "@/components/ui/badge";
import type { AnalyticsPayload, FindingItem, TabularPayload } from "@/lib/types";
import { AnalyticsOverviewTab } from "./analytics/OverviewTab";
import { SurvivalTab } from "./analytics/SurvivalTab";
import { MultiSiteTab } from "./analytics/MultiSiteTab";
import { DecisionCurvesTab } from "./analytics/DecisionCurvesTab";
import { ClassificationDoseTab } from "./analytics/ClassificationDoseTab";

type AnalyticsTabId = "overview" | "survival" | "multisite" | "dca" | "classification";

const ANALYTICS_TABS: Array<{ id: AnalyticsTabId; label: string }> = [
  { id: "overview", label: "Overview" },
  { id: "survival", label: "Survival & KM" },
  { id: "multisite", label: "Multi-Site & Recalibration" },
  { id: "dca", label: "Decision Curves" },
  { id: "classification", label: "Classification, Calibration & Dose/DVH" },
];

export interface AnalyticsViewProps {
  analytics: AnalyticsPayload | null;
  tabular: TabularPayload | null;
  findings: FindingItem[];
  isSyntheticDemo?: boolean;
}

export function AnalyticsView({
  analytics,
  tabular,
  findings,
  isSyntheticDemo = false,
}: AnalyticsViewProps) {
  const [activeTab, setActiveTab] = useState<AnalyticsTabId>("overview");
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const analyticsFindings = findings.filter(
    (f) =>
      f.code.includes("skipped") ||
      (f.source ?? "").startsWith("Analytics") ||
      f.source === "Tabular Cohort",
  );

  const onTabKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    let nextIndex = -1;
    if (event.key === "ArrowRight") {
      nextIndex = (index + 1) % ANALYTICS_TABS.length;
    } else if (event.key === "ArrowLeft") {
      nextIndex = (index - 1 + ANALYTICS_TABS.length) % ANALYTICS_TABS.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = ANALYTICS_TABS.length - 1;
    }
    if (nextIndex !== -1) {
      event.preventDefault();
      const targetTab = ANALYTICS_TABS[nextIndex];
      if (targetTab) {
        setActiveTab(targetTab.id);
        tabRefs.current[nextIndex]?.focus();
      }
    }
  };

  return (
    <div className="space-y-4">
      <div>
        <div className="flex flex-wrap items-center gap-2">
          <h1 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
            Survival &amp; Analytics
          </h1>
          {isSyntheticDemo ? (
            <Badge variant="neutral" data-testid="analytics-synthetic-demo-badge">
              SYNTHETIC DEMO
            </Badge>
          ) : null}
        </div>
        <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
          Backend-computed Kaplan–Meier curves, multi-site survival &amp; LSO recalibration,
          separate binary and survival decision curves, calibration reliability, and dose/DVH
          metrics.
        </p>
      </div>

      {/* Accessible 5-tab bar */}
      <div
        role="tablist"
        aria-label="Analytics sections"
        className="flex flex-wrap gap-1 border-b border-[var(--border-subtle)] pb-2"
      >
        {ANALYTICS_TABS.map((tab, index) => {
          const isActive = tab.id === activeTab;
          return (
            <button
              key={tab.id}
              ref={(el) => {
                tabRefs.current[index] = el;
              }}
              id={`analytics-tab-${tab.id}`}
              type="button"
              role="tab"
              aria-selected={isActive}
              aria-controls={`analytics-panel-${tab.id}`}
              tabIndex={isActive ? 0 : -1}
              onClick={() => setActiveTab(tab.id)}
              onKeyDown={(e) => onTabKeyDown(e, index)}
              className={`rounded-md border px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                isActive
                  ? "border-[var(--accent)] bg-[var(--accent-muted)] text-[var(--accent-text)]"
                  : "border-transparent text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      <div
        id={`analytics-panel-${activeTab}`}
        role="tabpanel"
        aria-labelledby={`analytics-tab-${activeTab}`}
      >
        {activeTab === "overview" ? (
          <AnalyticsOverviewTab
            analytics={analytics}
            tabular={tabular}
            findings={analyticsFindings}
          />
        ) : null}
        {activeTab === "survival" ? (
          <SurvivalTab analytics={analytics} findings={analyticsFindings} />
        ) : null}
        {activeTab === "multisite" ? (
          <MultiSiteTab analytics={analytics} tabular={tabular} findings={analyticsFindings} />
        ) : null}
        {activeTab === "dca" ? (
          <DecisionCurvesTab
            analytics={analytics}
            tabular={tabular}
            findings={analyticsFindings}
          />
        ) : null}
        {activeTab === "classification" ? <ClassificationDoseTab analytics={analytics} /> : null}
      </div>
    </div>
  );
}
