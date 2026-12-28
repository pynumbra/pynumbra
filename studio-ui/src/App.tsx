import { Loader2, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { fetchAllStudioData } from "@/lib/api";
import type { FindingItem, NavSectionId, StudioAppData } from "@/lib/types";
import { FindingsDrawer } from "@/components/FindingsDrawer";
import { LoadDataModal } from "@/components/LoadDataModal";
import { Sidebar } from "@/components/Sidebar";
import { TopBar } from "@/components/TopBar";
import { Button } from "@/components/ui/button";
import { AnalyticsView } from "@/views/AnalyticsView";
import { CohortView } from "@/views/CohortView";
import { DiscoveryNlpView } from "@/views/DiscoveryNlpView";
import { ModelsProvenanceView } from "@/views/ModelsProvenanceView";
import { MprView } from "@/views/MprView";
import { NeuralExplorerView } from "@/views/NeuralExplorerView";
import { OverviewView } from "@/views/OverviewView";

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
  const [datasetReloadToken, setDatasetReloadToken] = useState(0);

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

  const reloadWorkspace = useCallback(
    async (
      extraFindings: FindingItem[] = [],
      options?: { isDatasetReload?: boolean },
    ) => {
      setLoading((prev) => prev || data === null);
      setErrorMsg(null);
      try {
        const next = await fetchAllStudioData(extraFindings);
        setData(next);
        setRefreshToken((n) => n + 1);
        if (options?.isDatasetReload) {
          setDatasetReloadToken((n) => n + 1);
        }
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Failed to load workspace state.");
      } finally {
        setLoading(false);
      }
    },
    [data],
  );

  useEffect(() => {
    let active = true;
    setLoading(true);
    setErrorMsg(null);
    fetchAllStudioData()
      .then((next) => {
        if (!active) return;
        setData(next);
        setRefreshToken((n) => n + 1);
        setLoading(false);
      })
      .catch((err) => {
        if (!active) return;
        setErrorMsg(err instanceof Error ? err.message : "Failed to load workspace state.");
        setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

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
            <div
              role="status"
              className="flex flex-col gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6 text-xs text-[var(--text-secondary)]"
            >
              <div className="flex items-center gap-2">
                <Loader2 className="h-4 w-4 animate-spin text-[var(--accent-text)]" />
                <span>Loading PyNumbra Studio workspace…</span>
              </div>
              <div className="grid gap-2 sm:grid-cols-3">
                <div className="h-14 animate-pulse rounded-md bg-[var(--bg-elevated)]" />
                <div className="h-14 animate-pulse rounded-md bg-[var(--bg-elevated)]" />
                <div className="h-14 animate-pulse rounded-md bg-[var(--bg-elevated)]" />
              </div>
            </div>
          ) : errorMsg ? (
            <div
              role="alert"
              className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--sem-error-border)] bg-[var(--sem-error-bg)] p-4 text-xs text-[var(--sem-error-text)]"
            >
              <span>{errorMsg}</span>
              <Button
                size="sm"
                variant="secondary"
                onClick={() => void reloadWorkspace()}
                data-testid="btn-retry-workspace"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                Retry
              </Button>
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
            ) : activeSection === "mpr" ? (
              <MprView
                overview={data.overview}
                status={data.status}
                hasImaging={hasImaging}
                refreshToken={refreshToken}
                onOpenLoadData={() => setLoadDataOpen(true)}
              />
            ) : activeSection === "neural" ? (
              <NeuralExplorerView
                overview={data.overview}
                status={data.status}
                hasImaging={hasImaging}
                datasetReloadToken={datasetReloadToken}
                onOpenLoadData={() => setLoadDataOpen(true)}
                onWorkspaceUpdated={() => reloadWorkspace()}
              />
            ) : activeSection === "cohort" ? (
              <CohortView
                overview={data.overview}
                cohort={data.cohort}
                tabular={data.tabular}
                activeModelCompatible={data.status.active_model_compatible !== false}
                onWorkspaceUpdated={() => reloadWorkspace()}
              />
            ) : activeSection === "analytics" ? (
              <AnalyticsView
                analytics={data.analytics}
                tabular={data.tabular}
                findings={data.findings}
                isSyntheticDemo={data.overview.is_synthetic_demo}
              />
            ) : activeSection === "discovery" ? (
              <DiscoveryNlpView
                overview={data.overview}
                refreshToken={refreshToken}
              />
            ) : (
              <ModelsProvenanceView
                overview={data.overview}
                status={data.status}
                manifests={data.manifests}
                hasImaging={hasImaging}
                datasetReloadToken={datasetReloadToken}
                onWorkspaceUpdated={() => reloadWorkspace()}
                onDatasetReload={() => reloadWorkspace([], { isDatasetReload: true })}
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
        onWorkspaceUpdated={(extraFindings) =>
          reloadWorkspace(extraFindings, { isDatasetReload: true })
        }
      />
    </div>
  );
}
