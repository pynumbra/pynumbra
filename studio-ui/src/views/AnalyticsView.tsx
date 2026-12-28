import { useState } from "react";
import { Badge } from "@/components/ui/badge";
import { SegmentedControl } from "@/components/ui/segmented-control";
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
  { id: "classification", label: "Classification & Dose" },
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

  const analyticsFindings = findings.filter(
    (f) =>
      f.code.includes("skipped") ||
      (f.source ?? "").startsWith("Analytics") ||
      f.source === "Tabular Cohort",
  );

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
      <div className="flex flex-wrap items-center border-b border-[var(--border-subtle)] pb-3">
        <SegmentedControl<AnalyticsTabId>
          mode="tablist"
          ariaLabel="Analytics sections"
          value={activeTab}
          onValueChange={setActiveTab}
          className="h-auto min-h-8 flex-wrap"
          options={ANALYTICS_TABS.map((tab) => ({
            value: tab.id,
            id: `analytics-tab-${tab.id}`,
            label: tab.label,
            ariaControls: `analytics-panel-${tab.id}`,
          }))}
        />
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
