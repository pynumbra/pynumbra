import type {
  AnalyticsPayload,
  BrowseResponse,
  CohortAuditPayload,
  CohortPayload,
  ComparisonPayload,
  DicomBatchLoadRequest,
  DicomBatchLoadResponse,
  DiscoveryPayload,
  EvaluateCohortResponse,
  ExecutedGraphPayload,
  ExplorerAblationPayload,
  ExplorerLayerMapsPayload,
  ExplorerMultimodalProbePayload,
  ExplorerOcclusionPayload,
  ExplorerOverviewPayload,
  ExportSlicerResponse,
  FindingItem,
  FindingSeverity,
  InspectCsvResponse,
  InterventionsPayload,
  LoadTabularRequest,
  NlpPayload,
  OverviewPayload,
  ScanDicomResponse,
  SlicePayload,
  StudioAppData,
  TabularPayload,
  VoxelPayload,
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

async function requestJson<T>(
  url: string,
  init?: RequestInit & { signal?: AbortSignal },
): Promise<T> {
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

export function fetchImagingAudit(): Promise<CohortAuditPayload | null> {
  return requestJson<CohortAuditPayload | null>("/api/imaging-audit");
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

export function loadDicomBatch(payload: DicomBatchLoadRequest): Promise<DicomBatchLoadResponse> {
  return postJson<DicomBatchLoadResponse>("/api/workspace/load-dicom-batch", payload);
}

export function loadSessionDir(path: string): Promise<OverviewPayload> {
  return postJson<OverviewPayload>("/api/workspace/load-session", { path });
}

export function saveSessionDir(path: string): Promise<{ saved_path: string }> {
  return postJson<{ saved_path: string }>("/api/workspace/save-session", { path });
}

export function browseDirectory(
  path?: string,
  options?: { includeFiles?: boolean },
): Promise<BrowseResponse> {
  const params = new URLSearchParams();
  if (path && path.trim()) params.set("path", path.trim());
  if (options?.includeFiles) params.set("include_files", "1");
  const qs = params.toString();
  return requestJson<BrowseResponse>(`/api/workspace/browse${qs ? `?${qs}` : ""}`);
}

export function fetchSlice(
  caseId: string,
  plane: "axial" | "coronal" | "sagittal",
  options?: {
    index?: number;
    overlay?: string | null;
    mask?: string | null;
    signal?: AbortSignal;
  },
): Promise<SlicePayload> {
  const params = new URLSearchParams({ plane });
  if (options?.index != null) params.set("index", String(options.index));
  if (options?.overlay != null) params.set("overlay", options.overlay);
  if (options?.mask) params.set("mask", options.mask);
  return requestJson<SlicePayload>(
    `/api/cases/${encodeURIComponent(caseId)}/slice?${params.toString()}`,
    options?.signal ? { signal: options.signal } : undefined,
  );
}

export function fetchVoxel(
  caseId: string,
  s: number,
  r: number,
  c: number,
  maskKey?: string | null,
  signal?: AbortSignal,
): Promise<VoxelPayload> {
  const params = new URLSearchParams({ s: String(s), r: String(r), c: String(c) });
  if (maskKey) params.set("mask", maskKey);
  return requestJson<VoxelPayload>(
    `/api/cases/${encodeURIComponent(caseId)}/voxel?${params.toString()}`,
    signal ? { signal } : undefined,
  );
}

export function fetchGraph(): Promise<ExecutedGraphPayload | null> {
  return requestJson<ExecutedGraphPayload | null>("/api/graph");
}

export function fetchInterventions(): Promise<InterventionsPayload | null> {
  return requestJson<InterventionsPayload | null>("/api/interventions");
}

export function fetchDiscovery(): Promise<DiscoveryPayload | null> {
  return requestJson<DiscoveryPayload | null>("/api/discovery");
}

export function fetchNlp(): Promise<NlpPayload | null> {
  return requestJson<NlpPayload | null>("/api/nlp");
}

export function fetchComparison(): Promise<ComparisonPayload | null> {
  return requestJson<ComparisonPayload | null>("/api/comparison");
}

export function fetchExplorerOverview(caseId?: string): Promise<ExplorerOverviewPayload> {
  const qs = caseId ? `?case_id=${encodeURIComponent(caseId)}` : "";
  return requestJson<ExplorerOverviewPayload>(`/api/explorer/overview${qs}`);
}

export function fetchExplorerLayer(
  caseId: string,
  layer: string,
  sliceIndex?: number,
): Promise<ExplorerLayerMapsPayload> {
  const params = new URLSearchParams({ case_id: caseId, layer });
  if (sliceIndex != null) params.set("slice", String(sliceIndex));
  return requestJson<ExplorerLayerMapsPayload>(`/api/explorer/layer?${params.toString()}`);
}

export function ablateChannels(payload: {
  case_id: string;
  layer_name: string;
  channels: number[];
  mode: "zero" | "mean";
  slice?: number;
}): Promise<ExplorerAblationPayload> {
  return postJson<ExplorerAblationPayload>("/api/explorer/ablate-channels", payload);
}

export function occludeRegion(payload: {
  case_id: string;
  s: number;
  r: number;
  c: number;
  radius: number;
  fill_value: number;
}): Promise<ExplorerOcclusionPayload> {
  return postJson<ExplorerOcclusionPayload>("/api/explorer/occlude", payload);
}

export function multimodalProbe(payload: {
  case_id: string;
  active_modalities: Record<string, boolean>;
}): Promise<ExplorerMultimodalProbePayload> {
  return postJson<ExplorerMultimodalProbePayload>("/api/explorer/multimodal-probe", payload);
}

export function runModelOnCase(
  modelKey: string,
  caseId?: string,
): Promise<ExplorerOverviewPayload> {
  return postJson<ExplorerOverviewPayload>("/api/workspace/run-model", {
    model_key: modelKey,
    case_id: caseId ?? null,
  });
}

export function compareModels(
  modelA: string,
  modelB: string,
  caseId?: string,
): Promise<ComparisonPayload> {
  return postJson<ComparisonPayload>("/api/workspace/compare-models", {
    model_a: modelA,
    model_b: modelB,
    case_id: caseId ?? null,
  });
}

export function evaluateCohort(payload?: {
  case_ids?: string[] | null;
  threshold?: number;
}): Promise<EvaluateCohortResponse> {
  return postJson<EvaluateCohortResponse>("/api/workspace/evaluate", {
    case_ids: payload?.case_ids ?? null,
    threshold: payload?.threshold ?? 0.5,
  });
}

export function exportSlicer(payload: {
  case_id: string;
  output_dir: string;
  overwrite?: boolean;
}): Promise<ExportSlicerResponse> {
  return postJson<ExportSlicerResponse>("/api/workspace/export-slicer", {
    case_id: payload.case_id,
    output_dir: payload.output_dir,
    overwrite: payload.overwrite ?? false,
  });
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
  imagingAudit?: CohortAuditPayload | null,
): FindingItem[] {
  const collected: FindingItem[] = [];
  extractFindingsFromValue(overview.findings, "Workspace", collected);
  if (imagingAudit && typeof imagingAudit === "object") {
    extractFindingsFromValue(imagingAudit.findings, "Imaging Cohort Audit", collected);
  }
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
  const [overview, status, tabular, cohort, imagingAudit, analytics, manifests, discovery, nlp] =
    await Promise.all([
      fetchOverview(),
      fetchWorkspaceStatus(),
      fetchTabular(),
      fetchCohort(),
      fetchImagingAudit().catch(() => null),
      fetchAnalytics(),
      fetchManifests(),
      fetchDiscovery().catch(() => undefined),
      fetchNlp().catch(() => undefined),
    ]);
  const mergedOverview: OverviewPayload = extraFindings.length
    ? { ...overview, findings: [...(overview.findings ?? []), ...extraFindings] }
    : overview;
  const findings = collectSessionFindings(
    mergedOverview,
    tabular,
    cohort,
    analytics,
    manifests,
    imagingAudit,
  );
  return {
    overview: mergedOverview,
    status,
    tabular,
    cohort,
    imagingAudit,
    analytics,
    discovery,
    nlp,
    manifests,
    findings,
  };
}
