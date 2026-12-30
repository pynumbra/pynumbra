import { Loader2, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchAllStudioData } from "@/lib/api";
import type { AnalyticsPayload, FindingItem, NavSectionId, StudioAppData } from "@/lib/types";
import { FindingsDrawer } from "@/components/FindingsDrawer";
import { LoadDataModal } from "@/components/LoadDataModal";
import { Sidebar, type SectionAvailability } from "@/components/Sidebar";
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

function hasNonEmptyAnalytics(analytics: AnalyticsPayload | null): boolean {
  if (!analytics) return false;
  return Object.values(analytics).some((value) => {
    if (value == null || value === false) return false;
    if (Array.isArray(value)) return value.length > 0;
    if (typeof value === "object") return Object.keys(value as Record<string, unknown>).length > 0;
    return Boolean(value);
  });
}

function deriveSectionAvailability(
  data: StudioAppData | null,
  hasImaging: boolean,
): Record<NavSectionId, SectionAvailability> | undefined {
  if (!data) return undefined;
  const { overview, cohort, tabular, analytics, manifests } = data;
  const hasCohortData = Boolean(
    overview.has_cohort ||
      overview.has_tabular ||
      cohort !== null ||
      tabular !== null ||
      overview.n_cases >= 2,
  );
  const hasAnalyticsData = Boolean(overview.has_analytics || hasNonEmptyAnalytics(analytics));
  const hasDiscoverySignal =
    data.discovery !== undefined
      ? Boolean(
          data.discovery?.failure_discovery ||
            (data.discovery?.representation_points?.length ?? 0) > 0,
        )
      : Boolean(overview.has_discovery);
  const hasNlpSignal =
    data.nlp !== undefined ? data.nlp !== null : Boolean(overview.has_nlp);
  const hasDiscoveryData = Boolean(
    hasDiscoverySignal || hasNlpSignal || overview.has_interventions,
  );
  const hasModelsData = Boolean(
    overview.model_spec !== null ||
      overview.has_comparison ||
      overview.n_manifests > 0 ||
      overview.n_case_manifests > 0 ||
      manifests.length > 0,
  );

  return {
    overview: { available: true },
    mpr: hasImaging
      ? { available: true }
      : {
          available: false,
          badge: "No imaging",
          reason: "no spatial imaging volumes in active session",
        },
    neural: hasImaging
      ? { available: true }
      : {
          available: false,
          badge: "No imaging",
          reason: "no spatial imaging volumes in active session",
        },
    cohort: hasCohortData
      ? { available: true }
      : {
          available: false,
          badge: "No cohort",
          reason: "no cohort evaluation or tabular integrity data in active session",
        },
    analytics: hasAnalyticsData
      ? { available: true }
      : {
          available: false,
          badge: "No data",
          reason: "no survival, calibration, decision-curve, or dose analytics in active session",
        },
    discovery: hasDiscoveryData
      ? { available: true }
      : {
          available: false,
          badge: "No discovery",
          reason: "no failure discovery, PCA, intervention, or clinical NLP audit data in active session",
        },
    models: hasModelsData
      ? { available: true }
      : {
          available: false,
          badge: "No data",
          reason: "no model metadata, comparisons, or manifests in active session",
        },
  };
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
  const reloadSeqRef = useRef(0);
  const dataRef = useRef<StudioAppData | null>(null);
  const pendingDatasetReloadRef = useRef(false);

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
    ): Promise<boolean> => {
      const seq = ++reloadSeqRef.current;
      if (options?.isDatasetReload) {
        pendingDatasetReloadRef.current = true;
      }
      setLoading((prev) => prev || dataRef.current === null);
      setErrorMsg(null);
      try {
        const next = await fetchAllStudioData(extraFindings);
        if (seq !== reloadSeqRef.current) return false;
        const shouldBumpDatasetToken = pendingDatasetReloadRef.current;
        pendingDatasetReloadRef.current = false;
        dataRef.current = next;
        setData(next);
        setRefreshToken((n) => n + 1);
        if (shouldBumpDatasetToken) {
          setDatasetReloadToken((n) => n + 1);
        }
        return shouldBumpDatasetToken;
      } catch (err) {
        if (seq !== reloadSeqRef.current) return false;
        setErrorMsg(err instanceof Error ? err.message : "Failed to load workspace state.");
        return false;
      } finally {
        if (seq === reloadSeqRef.current) {
          setLoading(false);
        }
      }
    },
    [],
  );

  const handleWorkspaceUpdated = useCallback(async () => {
    await reloadWorkspace();
  }, [reloadWorkspace]);

  const handleDatasetReload = useCallback(async () => {
    return reloadWorkspace([], { isDatasetReload: true });
  }, [reloadWorkspace]);

  useEffect(() => {
    const seq = ++reloadSeqRef.current;
    setLoading(true);
    setErrorMsg(null);
    fetchAllStudioData()
      .then((next) => {
        if (seq !== reloadSeqRef.current) return;
        dataRef.current = next;
        setData(next);
        setRefreshToken((n) => n + 1);
        setLoading(false);
      })
      .catch((err) => {
        if (seq !== reloadSeqRef.current) return;
        setErrorMsg(err instanceof Error ? err.message : "Failed to load workspace state.");
        setLoading(false);
      });
    return () => {
      reloadSeqRef.current += 1;
      pendingDatasetReloadRef.current = false;
    };
  }, []);

  const hasImaging =
    data !== null
      ? (data.overview.has_imaging ?? data.overview.n_cases > 0)
      : false;

  const sectionAvailability = useMemo(
    () => deriveSectionAvailability(data, hasImaging),
    [data, hasImaging],
  );

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <Sidebar
        activeSection={activeSection}
        onSelectSection={setActiveSection}
        collapsed={sidebarCollapsed}
        onToggleCollapsed={() => setSidebarCollapsed((c) => !c)}
        hasImaging={hasImaging}
        availability={sectionAvailability}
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
                cohortAvailable={sectionAvailability?.cohort.available}
                discoveryAvailable={sectionAvailability?.discovery.available}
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
                onWorkspaceUpdated={handleWorkspaceUpdated}
              />
            ) : activeSection === "cohort" ? (
              <CohortView
                key={datasetReloadToken}
                overview={data.overview}
                cohort={data.cohort}
                tabular={data.tabular}
                imagingAudit={data.imagingAudit ?? null}
                activeModelCompatible={data.status.active_model_compatible !== false}
                onWorkspaceUpdated={handleWorkspaceUpdated}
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
                onWorkspaceUpdated={handleWorkspaceUpdated}
                onDatasetReload={handleDatasetReload}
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
        onWorkspaceUpdated={async (extraFindings) => {
          await reloadWorkspace(extraFindings, { isDatasetReload: true });
        }}
      />
    </div>
  );
}
