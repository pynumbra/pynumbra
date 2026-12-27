import { useCallback, useEffect, useState } from "react";
import { fetchAllStudioData } from "@/lib/api";
import type { FindingItem, NavSectionId, StudioAppData } from "@/lib/types";
import { FindingsDrawer } from "@/components/FindingsDrawer";
import { LoadDataModal } from "@/components/LoadDataModal";
import { Sidebar } from "@/components/Sidebar";
import { TopBar } from "@/components/TopBar";
import { AnalyticsView } from "@/views/AnalyticsView";
import { CohortView } from "@/views/CohortView";
import { OverviewView } from "@/views/OverviewView";
import { SectionFallbackView } from "@/views/SectionFallbackView";

type ThemeMode = "dark" | "light";

function getInitialTheme(): ThemeMode {
  try {
    const stored = window.localStorage.getItem("pynumbra-studio-theme");
    if (stored === "light" || stored === "dark") return stored;
  } catch {
    // Ignore storage access restrictions
  }
  return "dark";
}

export default function App() {
  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [activeSection, setActiveSection] = useState<NavSectionId>("overview");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [findingsOpen, setFindingsOpen] = useState(false);
  const [loadDataOpen, setLoadDataOpen] = useState(false);
  const [data, setData] = useState<StudioAppData | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [refreshToken, setRefreshToken] = useState(0);

  useEffect(() => {
    const root = document.documentElement;
    root.classList.remove("dark", "light");
    root.classList.add(theme);
    root.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem("pynumbra-studio-theme", theme);
    } catch {
      // Ignore storage access restrictions
    }
  }, [theme]);

  const reloadWorkspace = useCallback(async (extraFindings: FindingItem[] = []) => {
    setErrorMsg(null);
    try {
      const next = await fetchAllStudioData(extraFindings);
      setData(next);
      setRefreshToken((n) => n + 1);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load workspace state.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void reloadWorkspace();
  }, [reloadWorkspace]);

  const hasImaging =
    data !== null
      ? (data.overview.has_imaging ?? data.overview.n_cases > 0)
      : false;

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <Sidebar
        activeSection={activeSection}
        onSelectSection={setActiveSection}
        collapsed={sidebarCollapsed}
        onToggleCollapsed={() => setSidebarCollapsed((c) => !c)}
        hasImaging={hasImaging}
      />

      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        <TopBar
          activeSection={activeSection}
          hasImaging={hasImaging}
          status={data?.status ?? null}
          findings={data?.findings ?? []}
          theme={theme}
          onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
          onOpenFindings={() => setFindingsOpen(true)}
          onOpenLoadData={() => setLoadDataOpen(true)}
        />

        <main className="flex-1 overflow-y-auto p-5">
          {loading ? (
            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6 text-xs text-[var(--text-secondary)]">
              Loading PyNumbra Studio workspace…
            </div>
          ) : errorMsg ? (
            <div
              role="alert"
              className="rounded-lg border border-[var(--sem-error-border)] bg-[var(--sem-error-bg)] p-4 text-xs text-[var(--sem-error-text)]"
            >
              {errorMsg}
            </div>
          ) : data ? (
            activeSection === "overview" ? (
              <OverviewView
                overview={data.overview}
                status={data.status}
                tabular={data.tabular}
                findings={data.findings}
                onOpenFindings={() => setFindingsOpen(true)}
                onOpenLoadData={() => setLoadDataOpen(true)}
              />
            ) : activeSection === "cohort" ? (
              <CohortView
                overview={data.overview}
                cohort={data.cohort}
                tabular={data.tabular}
              />
            ) : activeSection === "analytics" ? (
              <AnalyticsView
                analytics={data.analytics}
                tabular={data.tabular}
                findings={data.findings}
              />
            ) : (
              <SectionFallbackView
                section={activeSection}
                hasImaging={hasImaging}
                refreshToken={refreshToken}
                onOpenLoadData={() => setLoadDataOpen(true)}
              />
            )
          ) : null}
        </main>
      </div>

      <FindingsDrawer
        open={findingsOpen}
        onClose={() => setFindingsOpen(false)}
        findings={data?.findings ?? []}
      />

      <LoadDataModal
        open={loadDataOpen}
        onClose={() => setLoadDataOpen(false)}
        status={data?.status ?? null}
        onWorkspaceUpdated={reloadWorkspace}
      />
    </div>
  );
}
