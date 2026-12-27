import type {
  AnalyticsPayload,
  BrowseResponse,
  CohortPayload,
  FindingItem,
  FindingSeverity,
  InspectCsvResponse,
  LoadTabularRequest,
  OverviewPayload,
  ScanDicomResponse,
  StudioAppData,
  TabularPayload,
  WorkspaceStatusPayload,
} from "./types";

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    body = null;
  }
  if (!res.ok) {
    const errMsg =
      body && typeof body === "object" && "error" in body && typeof body.error === "string"
        ? body.error
        : `Request failed (HTTP ${res.status}).`;
    throw new ApiError(res.status, errMsg);
  }
  return body as T;
}

function postJson<T>(url: string, payload: unknown): Promise<T> {
  return requestJson<T>(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchOverview(): Promise<OverviewPayload> {
  return requestJson<OverviewPayload>("/api/overview");
}

export function fetchWorkspaceStatus(): Promise<WorkspaceStatusPayload> {
  return requestJson<WorkspaceStatusPayload>("/api/workspace/status");
}

export function fetchTabular(): Promise<TabularPayload | null> {
  return requestJson<TabularPayload | null>("/api/tabular");
}

export function fetchCohort(): Promise<CohortPayload | null> {
  return requestJson<CohortPayload | null>("/api/cohort");
}

export function fetchAnalytics(): Promise<AnalyticsPayload | null> {
  return requestJson<AnalyticsPayload | null>("/api/analytics");
}

export function fetchManifests(): Promise<Array<Record<string, unknown>>> {
  return requestJson<Array<Record<string, unknown>>>("/api/manifests");
}

export function fetchSectionPayload(endpoint: string): Promise<unknown> {
  return requestJson<unknown>(endpoint);
}

export function switchPreset(preset: string): Promise<WorkspaceStatusPayload> {
  return postJson<WorkspaceStatusPayload>("/api/workspace/preset", { preset });
}

export function inspectCsv(path: string): Promise<InspectCsvResponse> {
  return postJson<InspectCsvResponse>("/api/workspace/inspect-csv", { path });
}

export function loadTabularCohort(req: LoadTabularRequest): Promise<OverviewPayload> {
  return postJson<OverviewPayload>("/api/workspace/load-tabular", req);
}

export function scanDicom(path: string, recursive: boolean): Promise<ScanDicomResponse> {
  return postJson<ScanDicomResponse>("/api/workspace/scan-dicom", { path, recursive });
}

export function loadDicom(payload: {
  path: string;
  ct_series: string | null;
  rtstruct_series: string | null;
  rtdose_series: string | null;
  seg_series: string | null;
  case_id: string;
  recursive: boolean;
  append: boolean;
  patient_id: string | null;
}): Promise<OverviewPayload> {
  return postJson<OverviewPayload>("/api/workspace/load-dicom", payload);
}

export function loadSessionDir(path: string): Promise<OverviewPayload> {
  return postJson<OverviewPayload>("/api/workspace/load-session", { path });
}

export function saveSessionDir(path: string): Promise<{ saved_path: string }> {
  return postJson<{ saved_path: string }>("/api/workspace/save-session", { path });
}

export function browseDirectory(path?: string): Promise<BrowseResponse> {
  const qs = path && path.trim() ? `?path=${encodeURIComponent(path.trim())}` : "";
  return requestJson<BrowseResponse>(`/api/workspace/browse${qs}`);
}

const VALID_SEVERITIES = new Set<FindingSeverity>(["info", "warning", "error", "critical"]);

function extractFindingsFromValue(raw: unknown, source: string, out: FindingItem[]): void {
  if (!Array.isArray(raw)) return;
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const rec = item as Record<string, unknown>;
    const message = typeof rec.message === "string" ? rec.message : "";
    const code = typeof rec.code === "string" ? rec.code : "finding";
    const sevRaw = typeof rec.severity === "string" ? rec.severity.toLowerCase() : "info";
    const severity: FindingSeverity = VALID_SEVERITIES.has(sevRaw as FindingSeverity)
      ? (sevRaw as FindingSeverity)
      : "info";
    if (!message && !code) continue;
    out.push({ code, severity, message, source });
  }
}

export function collectSessionFindings(
  overview: OverviewPayload,
  tabular: TabularPayload | null,
  cohort: CohortPayload | Record<string, unknown> | null,
  analytics: AnalyticsPayload | Record<string, unknown> | null,
  manifests: Array<Record<string, unknown>>,
): FindingItem[] {
  const collected: FindingItem[] = [];
  extractFindingsFromValue(overview.findings, "Workspace", collected);
  if (tabular) {
    extractFindingsFromValue(tabular.findings, "Tabular Cohort", collected);
    const audit = tabular.cohort_audit;
    if (audit && typeof audit === "object") {
      extractFindingsFromValue(audit.findings, "Cohort Audit", collected);
    }
  }
  if (cohort) {
    extractFindingsFromValue(cohort.findings, "Cohort Evaluation", collected);
  }
  if (analytics) {
    for (const key of [
      "kaplan_meier",
      "decision_curve",
      "dose_evaluation",
      "survival",
      "classification",
      "classification_curves",
      "classification_ci",
      "calibration",
      "site_survival",
      "survival_dca",
      "survival_recalibration",
      "external_validation",
      "competing_risks",
    ]) {
      const sub = analytics[key];
      if (sub && typeof sub === "object") {
        extractFindingsFromValue(
          (sub as Record<string, unknown>).findings,
          `Analytics (${key})`,
          collected,
        );
      }
    }
    const endpoints = analytics.survival_endpoints;
    if (endpoints && typeof endpoints === "object") {
      for (const [epKey, epVal] of Object.entries(endpoints as Record<string, unknown>)) {
        if (!epVal || typeof epVal !== "object") continue;
        const epKm = (epVal as Record<string, unknown>).kaplan_meier;
        if (epKm && typeof epKm === "object") {
          extractFindingsFromValue(
            (epKm as Record<string, unknown>).findings,
            `Analytics (survival_endpoints.${epKey}.kaplan_meier)`,
            collected,
          );
        }
      }
    }
  }
  for (const manifest of manifests) {
    const wf = typeof manifest.workflow === "string" ? manifest.workflow : "Manifest";
    extractFindingsFromValue(manifest.findings, `Run (${wf})`, collected);
  }

  // Deduplicate by severity + code + message while preserving order.
  const seen = new Set<string>();
  const deduped: FindingItem[] = [];
  for (const f of collected) {
    const key = `${f.severity}::${f.code}::${f.message}`;
    if (seen.has(key)) continue;
    seen.add(key);
    deduped.push(f);
  }

  const rank: Record<FindingSeverity, number> = {
    critical: 0,
    error: 1,
    warning: 2,
    info: 3,
  };
  return deduped.sort((a, b) => rank[a.severity] - rank[b.severity]);
}

export async function fetchAllStudioData(
  extraFindings: FindingItem[] = [],
): Promise<StudioAppData> {
  const [overview, status, tabular, cohort, analytics, manifests] = await Promise.all([
    fetchOverview(),
    fetchWorkspaceStatus(),
    fetchTabular(),
    fetchCohort(),
    fetchAnalytics(),
    fetchManifests(),
  ]);
  const mergedOverview: OverviewPayload = extraFindings.length
    ? { ...overview, findings: [...(overview.findings ?? []), ...extraFindings] }
    : overview;
  const findings = collectSessionFindings(mergedOverview, tabular, cohort, analytics, manifests);
  return {
    overview: mergedOverview,
    status,
    tabular,
    cohort,
    analytics,
    manifests,
    findings,
  };
}
