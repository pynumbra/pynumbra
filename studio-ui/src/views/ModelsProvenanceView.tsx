import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Download,
  HardDrive,
  Loader2,
  Play,
  Save,
} from "lucide-react";
import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import {
  compareModels,
  evaluateCohort,
  exportSlicer,
  fetchComparison,
  loadSessionDir,
  runModelOnCase,
  saveSessionDir,
} from "@/lib/api";
import { folderBasename, formatCount, formatDecimal } from "@/lib/format";
import type {
  AvailableModel,
  ComparisonPayload,
  EvaluateCohortResponse,
  FindingItem,
  OverviewPayload,
  WorkspaceStatusPayload,
} from "@/lib/types";
import { FindingsBannerList } from "@/components/FindingsBannerList";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

export interface ModelsProvenanceViewProps {
  overview: OverviewPayload;
  status: WorkspaceStatusPayload | null;
  manifests: Array<Record<string, unknown>>;
  hasImaging: boolean;
  datasetReloadToken?: number;
  onWorkspaceUpdated: () => Promise<void>;
  onDatasetReload?: () => Promise<boolean | void>;
}

function pluralizeItems(n: number): string {
  return `${formatCount(n)} ${n === 1 ? "item" : "items"}`;
}

function findMatchingModelKey(models: AvailableModel[], keyOrName: string | undefined): string | null {
  if (!keyOrName) return null;
  const byKey = models.find((m) => m.key === keyOrName);
  if (byKey) return byKey.key;
  const byName = models.find((m) => m.name === keyOrName);
  return byName ? byName.key : null;
}

function shareCompareContract(a: AvailableModel, b: AvailableModel): boolean {
  if (a.is_multimodal !== b.is_multimodal) return false;
  if (a.output_names.length > 0 && b.output_names.length > 0) {
    return a.output_names.some((name) => b.output_names.includes(name));
  }
  return true;
}

function findCompatiblePair(
  group: AvailableModel[],
  preferredKey?: string | null,
): [string, string] | null {
  if (group.length < 2) return null;
  const preferred = preferredKey ? group.find((m) => m.key === preferredKey) : undefined;
  const ordered = preferred
    ? [preferred, ...group.filter((m) => m.key !== preferred.key)]
    : group;
  for (let i = 0; i < ordered.length; i++) {
    const first = ordered[i]!;
    for (let j = i + 1; j < ordered.length; j++) {
      const second = ordered[j]!;
      if (shareCompareContract(first, second)) {
        return [first.key, second.key];
      }
    }
  }
  return null;
}

function resolveDefaultCompareModels(
  models: AvailableModel[],
  comparison: ComparisonPayload | null,
  activeModelKey?: string | null,
): [string, string] {
  if (models.length === 0) return ["", ""];
  const matchA = comparison
    ? (findMatchingModelKey(models, comparison.model_a_key) ??
      findMatchingModelKey(models, comparison.model_a_name))
    : null;
  const matchB = comparison
    ? (findMatchingModelKey(models, comparison.model_b_key) ??
      findMatchingModelKey(models, comparison.model_b_name))
    : null;
  if (matchA && matchB) return [matchA, matchB];

  const compatActivations = models.filter(
    (m) =>
      m.compatible_with_session !== false &&
      (m.capabilities.includes("activations") || m.framework === "pytorch"),
  );
  const compatAll = models.filter((m) => m.compatible_with_session !== false);

  // Group activations/PyTorch candidates by input contract (is_multimodal),
  // preferring the active model's contract group when it yields a compatible pair.
  const activeMeta = activeModelKey
    ? compatActivations.find((m) => m.key === activeModelKey)
    : undefined;
  const singleMod = compatActivations.filter((m) => !m.is_multimodal);
  const multiMod = compatActivations.filter((m) => m.is_multimodal);

  const orderedGroups: Array<{ group: AvailableModel[]; preferred?: string | null }> = [];
  if (activeMeta) {
    orderedGroups.push({
      group: activeMeta.is_multimodal ? multiMod : singleMod,
      preferred: activeMeta.key,
    });
  }
  orderedGroups.push({ group: singleMod, preferred: activeModelKey });
  orderedGroups.push({ group: multiMod, preferred: activeModelKey });
  orderedGroups.push({ group: compatAll.filter((m) => !m.is_multimodal), preferred: activeModelKey });
  orderedGroups.push({ group: compatAll.filter((m) => m.is_multimodal), preferred: activeModelKey });

  for (const { group, preferred } of orderedGroups) {
    const pair = findCompatiblePair(group, preferred);
    if (pair) return pair;
  }

  const fallbackPool = compatActivations.length > 0 ? compatActivations : compatAll.length > 0 ? compatAll : models;
  const defaultA = matchA ?? fallbackPool[0]?.key ?? models[0]?.key ?? "";
  const defaultB =
    matchB ?? fallbackPool[1]?.key ?? fallbackPool[0]?.key ?? models[1]?.key ?? models[0]?.key ?? "";
  return [defaultA, defaultB];
}

function matchesComparisonModel(
  models: AvailableModel[],
  selectedKey: string,
  cmpKey: string | undefined,
  cmpName: string,
): boolean {
  if (!selectedKey) return false;
  if (cmpKey) return selectedKey === cmpKey;
  if (selectedKey === cmpName) return true;
  const meta = models.find((m) => m.key === selectedKey);
  return meta != null && meta.name === cmpName;
}

function collapseComparisonFindings(findings: FindingItem[]): FindingItem[] {
  const subsampled = findings.filter((f) => f.code === "cka_spatial_subsampled");
  if (subsampled.length <= 1) return findings;
  const layers: string[] = [];
  const seen = new Set<string>();
  for (const f of subsampled) {
    const match =
      f.message.match(/Subsampled\s+([^\s]+)\s+to\b/i) ??
      f.message.match(/layer\s+['"]?([A-Za-z0-9_.\-#]+)['"]?/i);
    const layerName = match?.[1]?.replace(/[,.;:]+$/, "");
    if (layerName && !seen.has(layerName)) {
      seen.add(layerName);
      layers.push(layerName);
    }
  }
  const summary: FindingItem = {
    code: "cka_spatial_subsampled",
    severity: subsampled[0]!.severity,
    source: subsampled[0]!.source,
    message:
      layers.length > 0
        ? `Spatial CKA subsampling applied across ${subsampled.length} layers (${layers.join(", ")}).`
        : `Spatial CKA subsampling applied across ${subsampled.length} layers.`,
  };
  const out: FindingItem[] = [];
  let inserted = false;
  for (const f of findings) {
    if (f.code === "cka_spatial_subsampled") {
      if (!inserted) {
        out.push(summary);
        inserted = true;
      }
    } else {
      out.push(f);
    }
  }
  return out;
}

export function ModelsProvenanceView({
  overview,
  status,
  manifests,
  hasImaging,
  datasetReloadToken = 0,
  onWorkspaceUpdated,
  onDatasetReload,
}: ModelsProvenanceViewProps) {
  const models = useMemo<AvailableModel[]>(
    () => status?.available_models ?? [],
    [status?.available_models],
  );
  const activeModelKey = status?.active_model_key ?? null;
  const presetKey = status?.preset_key ?? "";
  const cases = overview.cases;

  const [initialModelA, initialModelB] = resolveDefaultCompareModels(models, null, activeModelKey);
  const [modelA, setModelA] = useState<string>(initialModelA);
  const [modelB, setModelB] = useState<string>(initialModelB);
  const userPickedModelsRef = useRef(false);
  const userRanCompareRef = useRef(false);
  const prevDatasetReloadTokenRef = useRef(datasetReloadToken);
  const skipSessionMsgResetForTokenRef = useRef<number | null>(null);
  const [compCaseId, setCompCaseId] = useState<string>(cases[0]?.case_id ?? "");
  const [comparison, setComparison] = useState<ComparisonPayload | null>(null);
  const [compLoading, setCompLoading] = useState(false);
  const [compBusy, setCompBusy] = useState(false);
  const [compError, setCompError] = useState<string | null>(null);
  const [localReloadToken, setLocalReloadToken] = useState(0);

  const [switchBusyKey, setSwitchBusyKey] = useState<string | null>(null);
  const [switchError, setSwitchError] = useState<string | null>(null);

  const [evalThreshold, setEvalThreshold] = useState("0.5");
  const [evalBusy, setEvalBusy] = useState(false);
  const [evalError, setEvalError] = useState<string | null>(null);
  const [evalResult, setEvalResult] = useState<EvaluateCohortResponse | null>(null);

  const [expandedManifests, setExpandedManifests] = useState<Record<number, boolean>>({});
  const [showAllRawJson, setShowAllRawJson] = useState(false);

  const [sessionPath, setSessionPath] = useState("");
  const [sessionBusy, setSessionBusy] = useState<"save" | "load" | null>(null);
  const [sessionMsg, setSessionMsg] = useState<string | null>(null);
  const [sessionError, setSessionError] = useState<string | null>(null);

  const [slicerCaseId, setSlicerCaseId] = useState(cases[0]?.case_id ?? "");
  const [slicerOutDir, setSlicerOutDir] = useState("");
  const [slicerOverwrite, setSlicerOverwrite] = useState(false);
  const [slicerBusy, setSlicerBusy] = useState(false);
  const [slicerMsg, setSlicerMsg] = useState<string | null>(null);
  const [slicerError, setSlicerError] = useState<string | null>(null);

  // Clear transient notices and expanded manifest state on dataset/session reload.
  useEffect(() => {
    if (prevDatasetReloadTokenRef.current === datasetReloadToken) return;
    prevDatasetReloadTokenRef.current = datasetReloadToken;
    setSwitchError(null);
    setEvalError(null);
    setEvalResult(null);
    const preserveSessionMsg =
      skipSessionMsgResetForTokenRef.current === datasetReloadToken;
    skipSessionMsgResetForTokenRef.current = null;
    if (!preserveSessionMsg) {
      setSessionMsg(null);
    }
    setSessionError(null);
    setSlicerMsg(null);
    setSlicerError(null);
    setExpandedManifests({});
    setShowAllRawJson(false);
  }, [datasetReloadToken]);

  // Fetch cached comparison only on mount, preset_key change, or dataset/session reload
  // so in-place Set Active / Evaluate Cohort refreshes never overwrite live comparisons.
  useEffect(() => {
    let cancelled = false;
    userRanCompareRef.current = false;
    userPickedModelsRef.current = false;
    setComparison(null);
    setCompError(null);
    setCompLoading(true);
    fetchComparison()
      .then((res) => {
        if (cancelled || userRanCompareRef.current) return;
        setComparison(res ?? null);
        setCompLoading(false);
      })
      .catch(() => {
        if (cancelled) return;
        setComparison(null);
        setCompLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [presetKey, datasetReloadToken, localReloadToken]);

  // Reconcile default dropdown keys when models, active model, or cached comparison update.
  useEffect(() => {
    if (models.length === 0) return;
    const [defA, defB] = resolveDefaultCompareModels(models, comparison, activeModelKey);
    if (!models.some((m) => m.key === modelA)) {
      setModelA(defA);
    }
    if (!models.some((m) => m.key === modelB)) {
      setModelB(defB);
    }
    if (!userPickedModelsRef.current && comparison) {
      const matchA =
        findMatchingModelKey(models, comparison.model_a_key) ??
        findMatchingModelKey(models, comparison.model_a_name);
      const matchB =
        findMatchingModelKey(models, comparison.model_b_key) ??
        findMatchingModelKey(models, comparison.model_b_name);
      if (matchA && matchB && (modelA !== matchA || modelB !== matchB)) {
        setModelA(matchA);
        setModelB(matchB);
      }
    }
  }, [models, comparison, activeModelKey, modelA, modelB]);

  useEffect(() => {
    if (cases.length > 0 && !cases.some((c) => c.case_id === compCaseId)) {
      setCompCaseId(cases[0]?.case_id ?? "");
    }
    if (cases.length > 0 && !cases.some((c) => c.case_id === slicerCaseId)) {
      setSlicerCaseId(cases[0]?.case_id ?? "");
    }
  }, [cases, compCaseId, slicerCaseId]);

  const handleSetActive = async (key: string) => {
    setSwitchBusyKey(key);
    setSwitchError(null);
    try {
      await runModelOnCase(key, cases[0]?.case_id);
      await onWorkspaceUpdated();
    } catch (err) {
      setSwitchError(err instanceof Error ? err.message : "Failed to switch active adapter.");
    } finally {
      setSwitchBusyKey(null);
    }
  };

  const handleCompare = async () => {
    if (!modelA || !modelB) return;
    setCompBusy(true);
    setCompError(null);
    try {
      const res = await compareModels(modelA, modelB, compCaseId || undefined);
      userRanCompareRef.current = true;
      userPickedModelsRef.current = true;
      setComparison(res);
    } catch (err) {
      setCompError(err instanceof Error ? err.message : "Checkpoint comparison failed.");
    } finally {
      setCompBusy(false);
    }
  };

  const handleEvaluate = async () => {
    const thr = Number(evalThreshold);
    if (!Number.isFinite(thr) || thr < 0 || thr > 1) {
      setEvalError("Threshold must be a number between 0 and 1.");
      return;
    }
    setEvalBusy(true);
    setEvalError(null);
    try {
      const res = await evaluateCohort({ threshold: thr });
      setEvalResult(res);
      await onWorkspaceUpdated();
    } catch (err) {
      setEvalError(err instanceof Error ? err.message : "Cohort evaluation failed.");
    } finally {
      setEvalBusy(false);
    }
  };

  const handleSaveSession = async () => {
    if (!sessionPath.trim()) {
      setSessionError("Enter a directory path to save session.json and arrays.");
      return;
    }
    setSessionBusy("save");
    setSessionError(null);
    setSessionMsg(null);
    skipSessionMsgResetForTokenRef.current = null;
    try {
      const res = await saveSessionDir(sessionPath.trim());
      const base = folderBasename(res.saved_path);
      setSessionMsg(`Saved session to folder "${base || "output"}".`);
    } catch (err) {
      setSessionError(err instanceof Error ? err.message : "Failed to save session.");
    } finally {
      setSessionBusy(null);
    }
  };

  const handleLoadSession = async () => {
    if (!sessionPath.trim()) {
      setSessionError("Enter a directory path containing session.json.");
      return;
    }
    setSessionBusy("load");
    setSessionError(null);
    setSessionMsg(null);
    try {
      await loadSessionDir(sessionPath.trim());
      if (onDatasetReload) {
        skipSessionMsgResetForTokenRef.current = datasetReloadToken + 1;
        const bumped = await onDatasetReload();
        if (bumped === false) {
          skipSessionMsgResetForTokenRef.current = null;
        }
      } else {
        setLocalReloadToken((n) => n + 1);
        await onWorkspaceUpdated();
      }
      setSessionMsg("Loaded session from disk.");
    } catch (err) {
      skipSessionMsgResetForTokenRef.current = null;
      setSessionError(err instanceof Error ? err.message : "Failed to load session.");
    } finally {
      setSessionBusy(null);
    }
  };

  const handleExportSlicer = async () => {
    if (!slicerCaseId || !slicerOutDir.trim()) {
      setSlicerError("Select a case and enter an output directory.");
      return;
    }
    setSlicerBusy(true);
    setSlicerError(null);
    setSlicerMsg(null);
    try {
      const res = await exportSlicer({
        case_id: slicerCaseId,
        output_dir: slicerOutDir.trim(),
        overwrite: slicerOverwrite,
      });
      setSlicerMsg(
        `Exported 3D Slicer bundle for ${res.case_id ?? slicerCaseId} (overwrite=${String(slicerOverwrite)}).`,
      );
    } catch (err) {
      setSlicerError(err instanceof Error ? err.message : "3D Slicer export failed.");
    } finally {
      setSlicerBusy(false);
    }
  };

  const canExportSlicer = status?.can_export_slicer ?? false;
  const ckaEntries = comparison ? Object.entries(comparison.layer_cka).sort(([a], [b]) => a.localeCompare(b)) : [];
  const displayFindings = comparison ? collapseComparisonFindings(comparison.findings) : [];
  const isComparisonMismatch =
    comparison !== null &&
    (!matchesComparisonModel(models, modelA, comparison.model_a_key, comparison.model_a_name) ||
      !matchesComparisonModel(models, modelB, comparison.model_b_key, comparison.model_b_name));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
              Models &amp; Provenance
            </h1>
            {overview.is_synthetic_demo ? <Badge variant="neutral">SYNTHETIC DEMO</Badge> : null}
            <Badge variant="neutral" className="tabular-nums">
              Run manifests: {pluralizeItems(manifests.length)}
            </Badge>
            <Badge variant="neutral" className="tabular-nums">
              Case manifests: {pluralizeItems(overview.n_case_manifests)}
            </Badge>
          </div>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
            Registered adapters, live checkpoint comparison (prediction diff &amp; debiased linear
            CKA), cohort evaluation, deterministic RunManifest provenance, and session persistence.
          </p>
        </div>
      </div>

      {/* Registered Adapters */}
      <Card>
        <CardHeader>
          <CardTitle>Registered Model Adapters</CardTitle>
          <Badge variant="neutral" className="tabular-nums">
            {pluralizeItems(models.length)}
          </Badge>
        </CardHeader>
        <CardContent className="space-y-3">
          {switchError ? (
            <p role="alert" className="text-xs text-[var(--sem-error-text)]">
              {switchError}
            </p>
          ) : null}
          {models.length === 0 ? (
            <p className="text-xs text-[var(--text-secondary)]">
              No model adapters registered in this workspace.
            </p>
          ) : (
            <Table aria-label="Registered model adapters">
              <TableHeader>
                <TableRow>
                  <TableHead>Adapter Key</TableHead>
                  <TableHead>Framework</TableHead>
                  <TableHead>Status &amp; Provenance</TableHead>
                  <TableHead>Capabilities</TableHead>
                  <TableHead>Checkpoint SHA-256</TableHead>
                  <TableHead className="text-right">Action</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {models.map((m) => {
                  const isActive = status?.active_model_key === m.key;
                  const compat = m.compatible_with_session !== false;
                  return (
                    <TableRow key={m.key}>
                      <TableCell className="font-mono text-[11px] font-medium">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span>{m.key}</span>
                          {isActive ? <Badge variant="pass">Active</Badge> : null}
                          {!compat ? <Badge variant="warning">Incompatible</Badge> : null}
                        </div>
                      </TableCell>
                      <TableCell className="font-mono text-[11px]">{m.framework}</TableCell>
                      <TableCell>
                        <div className="flex flex-wrap gap-1">
                          <Badge variant={m.is_demo_adapter ? "warning" : "neutral"}>
                            {m.is_demo_adapter ? "Demo Adapter" : "External"}
                          </Badge>
                          <Badge variant="neutral" className="font-mono">
                            {m.weights_status}
                          </Badge>
                        </div>
                      </TableCell>
                      <TableCell>
                        <div className="flex flex-wrap gap-1">
                          {m.capabilities.map((cap) => (
                            <Badge key={cap} variant="neutral" className="font-mono">
                              {cap}
                            </Badge>
                          ))}
                        </div>
                      </TableCell>
                      <TableCell
                        className="font-mono text-[10px] text-[var(--text-muted)]"
                        title={m.checkpoint_sha256 ?? "Not recorded"}
                      >
                        {m.checkpoint_sha256 ? `${m.checkpoint_sha256.slice(0, 12)}…` : "—"}
                      </TableCell>
                      <TableCell className="text-right">
                        <Button
                          size="sm"
                          variant={isActive ? "ghost" : "secondary"}
                          disabled={isActive || !hasImaging || switchBusyKey !== null}
                          onClick={() => void handleSetActive(m.key)}
                        >
                          {switchBusyKey === m.key ? (
                            <Loader2 className="h-3 w-3 animate-spin" />
                          ) : null}
                          {isActive ? "Active" : "Set Active"}
                        </Button>
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      {/* Checkpoint Comparison & Live Evaluation */}
      <div className="grid items-start gap-4 xl:grid-cols-3">
        <Card className="xl:col-span-2">
          <CardHeader>
            <CardTitle>Checkpoint-vs-Checkpoint Comparison</CardTitle>
            <Badge variant="neutral">Prediction diff &amp; debiased linear CKA</Badge>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex flex-wrap items-end gap-2">
              <label className="space-y-1 text-[10px] text-[var(--text-muted)]">
                <span className="block">Model A</span>
                <Select
                  aria-label="Compare model A"
                  value={modelA}
                  onChange={(e) => {
                    userPickedModelsRef.current = true;
                    setModelA(e.target.value);
                  }}
                  className="w-48"
                  disabled={models.length === 0}
                >
                  {models.map((m) => (
                    <option key={m.key} value={m.key}>
                      {m.key}
                    </option>
                  ))}
                </Select>
              </label>
              <label className="space-y-1 text-[10px] text-[var(--text-muted)]">
                <span className="block">Model B</span>
                <Select
                  aria-label="Compare model B"
                  value={modelB}
                  onChange={(e) => {
                    userPickedModelsRef.current = true;
                    setModelB(e.target.value);
                  }}
                  className="w-48"
                  disabled={models.length === 0}
                >
                  {models.map((m) => (
                    <option key={m.key} value={m.key}>
                      {m.key}
                    </option>
                  ))}
                </Select>
              </label>
              <label className="space-y-1 text-[10px] text-[var(--text-muted)]">
                <span className="block">Case</span>
                <Select
                  aria-label="Comparison case"
                  value={compCaseId}
                  onChange={(e) => setCompCaseId(e.target.value)}
                  className="w-36"
                  disabled={!hasImaging}
                >
                  {cases.length === 0 ? <option value="">(None)</option> : null}
                  {cases.map((c) => (
                    <option key={c.case_id} value={c.case_id}>
                      {c.case_id}
                    </option>
                  ))}
                </Select>
              </label>
              <Button
                size="default"
                variant="secondary"
                disabled={compBusy || !hasImaging || !modelA || !modelB}
                onClick={() => void handleCompare()}
                data-testid="btn-compare-models"
                className="shrink-0"
              >
                {compBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                Compare Checkpoints
              </Button>
            </div>

            {compError ? (
              <p role="alert" className="text-xs text-[var(--sem-error-text)]">
                {compError}
              </p>
            ) : null}

            {isComparisonMismatch && comparison ? (
              <div
                role="status"
                data-testid="comparison-mismatch-banner"
                className="flex items-start gap-2 rounded-md border border-[var(--sem-warning-border)] bg-[var(--sem-warning-bg)] px-3 py-2 text-xs text-[var(--sem-warning-text)]"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                <span>
                  Displayed comparison: <code className="font-mono">{comparison.model_a_name}</code>{" "}
                  vs <code className="font-mono">{comparison.model_b_name}</code> — click{" "}
                  <strong>Compare Checkpoints</strong> to refresh
                </span>
              </div>
            ) : null}

            {compLoading && !comparison ? (
              <div
                role="status"
                data-testid="comparison-loading"
                className="flex items-center gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2 text-xs text-[var(--text-secondary)]"
              >
                <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--accent-text)]" />
                <span>Loading cached checkpoint comparison…</span>
              </div>
            ) : !comparison ? (
              <p className="text-xs text-[var(--text-secondary)]">
                {hasImaging
                  ? "Select two compatible adapters and click Compare Checkpoints to compute prediction overlap and per-layer CKA."
                  : "Checkpoint comparison requires spatial imaging volumes."}
              </p>
            ) : (
              <div className="space-y-3">
                <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4 text-[11px] tabular-nums">
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-2.5 py-1.5">
                    <p className="text-[10px] text-[var(--text-muted)]">Pred Dice</p>
                    <p className="font-mono font-semibold">{formatDecimal(comparison.prediction_dice, 4)}</p>
                  </div>
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-2.5 py-1.5">
                    <p className="text-[10px] text-[var(--text-muted)]">Max |Δ Pred|</p>
                    <p className="font-mono font-semibold">{formatDecimal(comparison.prediction_max_abs_diff, 5)}</p>
                  </div>
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-2.5 py-1.5">
                    <p className="text-[10px] text-[var(--text-muted)]">Mean |Δ Pred|</p>
                    <p className="font-mono font-semibold">{formatDecimal(comparison.prediction_mean_abs_diff, 5)}</p>
                  </div>
                  <div className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-2.5 py-1.5">
                    <p className="text-[10px] text-[var(--text-muted)]">Target Δ</p>
                    <p className="font-mono font-semibold">{formatDecimal(comparison.target_delta, 5)}</p>
                  </div>
                </div>

                {ckaEntries.length > 0 ? (
                  <div className="space-y-2">
                    <h4 className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                      Per-Layer Debiased Linear CKA ({comparison.model_a_name} vs {comparison.model_b_name})
                    </h4>
                    <div className="space-y-1.5">
                      {ckaEntries.map(([layer, val]) => {
                        const pct = Math.max(0, Math.min(100, (Number.isFinite(val) ? val : 0) * 100));
                        return (
                          <div key={layer} className="flex items-center gap-3 text-[11px] tabular-nums">
                            <span className="w-36 truncate font-mono text-[var(--text-secondary)]">
                              {layer}
                            </span>
                            <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-[var(--bg-canvas)] border border-[var(--border-subtle)]">
                              <div
                                className="h-full rounded-full"
                                style={{ width: `${pct}%`, backgroundColor: "var(--chart-1)" }}
                              />
                            </div>
                            <span className="w-16 text-right font-mono text-[var(--text-primary)]">
                              {formatDecimal(val, 4)}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ) : null}

                {displayFindings.length > 0 ? (
                  <FindingsBannerList findings={displayFindings} compact />
                ) : null}
              </div>
            )}
          </CardContent>
        </Card>

        {/* Live Cohort Evaluation */}
        <Card>
          <CardHeader>
            <CardTitle>Live Cohort Evaluation</CardTitle>
            <Badge variant="neutral">{hasImaging ? "Ready" : "No imaging"}</Badge>
          </CardHeader>
          <CardContent className="space-y-3">
            <p className="text-[11px] text-[var(--text-secondary)]">
              Runs the active adapter across all imaging cases and appends a deterministic{" "}
              <code>RunManifest</code> recording <code>evaluation_scope</code> and SHA-256 digests.
            </p>
            <div className="flex items-end gap-2">
              <label className="space-y-1 text-[10px] text-[var(--text-muted)]">
                <span className="block">Threshold</span>
                <Input
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  value={evalThreshold}
                  onChange={(e) => setEvalThreshold(e.target.value)}
                  disabled={!hasImaging}
                  className="h-8 w-24 font-mono text-xs tabular-nums"
                />
              </label>
              <Button
                size="sm"
                variant="default"
                disabled={evalBusy || !hasImaging || status?.active_model_compatible === false}
                onClick={() => void handleEvaluate()}
                data-testid="btn-models-evaluate"
              >
                {evalBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
                Evaluate Cohort
              </Button>
            </div>
            {evalError ? (
              <p role="alert" className="text-xs text-[var(--sem-error-text)]">
                {evalError}
              </p>
            ) : null}
            {evalResult ? (
              <div className="space-y-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 p-2.5 text-[11px] tabular-nums">
                <div className="flex items-center gap-2">
                  <Badge variant="neutral" className="font-mono">
                    scope: {evalResult.evaluation_scope}
                  </Badge>
                </div>
                <p className="text-[var(--text-secondary)]">
                  Full: {formatCount(evalResult.n_evaluated_full)} · Cropped:{" "}
                  {formatCount(evalResult.n_evaluated_cropped)} · Missing ref:{" "}
                  {formatCount(evalResult.n_missing_reference)}
                </p>
              </div>
            ) : null}
          </CardContent>
        </Card>
      </div>

      {/* Deterministic RunManifests Table */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <CardTitle>Run Manifests</CardTitle>
            <Badge variant="neutral" className="tabular-nums">
              {pluralizeItems(manifests.length)}
            </Badge>
          </div>
          {manifests.length > 0 ? (
            <Button
              size="sm"
              variant="ghost"
              onClick={() => setShowAllRawJson((v) => !v)}
            >
              {showAllRawJson ? "Hide Raw JSON" : "Toggle Raw JSON"}
            </Button>
          ) : null}
        </CardHeader>
        <CardContent className="space-y-3">
          {manifests.length === 0 ? (
            <p className="text-xs text-[var(--text-secondary)]">
              No RunManifest records emitted in this session yet.
            </p>
          ) : (
            <Table aria-label="Run manifests" stickyHeader maxHeight="320px">
              <TableHeader>
                <TableRow>
                  <TableHead>Run ID</TableHead>
                  <TableHead>Workflow</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead>Cache Key</TableHead>
                  <TableHead>Model / Scope</TableHead>
                  <TableHead className="text-right">Findings</TableHead>
                  <TableHead className="text-right">JSON</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {manifests.map((mf, idx) => {
                  const runId = String(mf.run_id ?? `run_${idx}`);
                  const workflow = String(mf.workflow ?? "—");
                  const mfStatus = String(mf.status ?? "—");
                  const cacheKey = typeof mf.cache_key === "string" ? mf.cache_key : null;
                  const modelObj = (mf.model ?? null) as Record<string, unknown> | null;
                  const modelName = typeof modelObj?.name === "string" ? modelObj.name : "—";
                  const outputsObj = (mf.outputs ?? null) as Record<string, unknown> | null;
                  const scope =
                    typeof outputsObj?.evaluation_scope === "string"
                      ? outputsObj.evaluation_scope
                      : null;
                  const mfFindings = Array.isArray(mf.findings) ? mf.findings : [];
                  const isOpen = Boolean(expandedManifests[idx]);
                  return (
                    <Fragment key={`${runId}-${idx}`}>
                      <TableRow>
                        <TableCell className="font-mono text-[11px] font-medium">{runId}</TableCell>
                        <TableCell className="font-mono text-[11px]">{workflow}</TableCell>
                        <TableCell>
                          <Badge variant={mfStatus === "completed" ? "pass" : "neutral"}>
                            {mfStatus}
                          </Badge>
                        </TableCell>
                        <TableCell
                          className="font-mono text-[10px] text-[var(--text-muted)]"
                          title={cacheKey ?? undefined}
                        >
                          {cacheKey ? `${cacheKey.slice(0, 12)}…` : "—"}
                        </TableCell>
                        <TableCell className="font-mono text-[11px]">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span>{modelName}</span>
                            {scope ? (
                              <>
                                {" "}
                                <Badge variant="neutral" className="font-mono">
                                  {scope}
                                </Badge>
                              </>
                            ) : null}
                          </div>
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {formatCount(mfFindings.length)}
                        </TableCell>
                        <TableCell className="text-right">
                          <Button
                            size="sm"
                            variant="ghost"
                            onClick={() =>
                              setExpandedManifests((prev) => ({ ...prev, [idx]: !isOpen }))
                            }
                          >
                            {isOpen ? (
                              <ChevronDown className="h-3.5 w-3.5" />
                            ) : (
                              <ChevronRight className="h-3.5 w-3.5" />
                            )}
                            {isOpen ? "Hide" : "JSON"}
                          </Button>
                        </TableCell>
                      </TableRow>
                      {isOpen ? (
                        <TableRow>
                          <TableCell colSpan={7}>
                            <pre className="max-h-72 overflow-auto rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3 font-mono text-[10px] leading-relaxed text-[var(--text-secondary)]">
                              {JSON.stringify(mf, null, 2)}
                            </pre>
                          </TableCell>
                        </TableRow>
                      ) : null}
                    </Fragment>
                  );
                })}
              </TableBody>
            </Table>
          )}
          {showAllRawJson && manifests.length > 0 ? (
            <pre className="max-h-96 overflow-auto rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3 font-mono text-[10px] leading-relaxed text-[var(--text-secondary)]">
              {JSON.stringify(manifests, null, 2)}
            </pre>
          ) : null}
        </CardContent>
      </Card>

      {/* Session Save/Load & 3D Slicer Export */}
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <HardDrive className="h-4 w-4 text-[var(--text-muted)]" />
              <CardTitle>Session Persistence (Local Disk)</CardTitle>
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex flex-wrap gap-2 sm:flex-nowrap">
              <Input
                aria-label="Session directory path"
                value={sessionPath}
                onChange={(e) => setSessionPath(e.target.value)}
                placeholder="/path/to/studio_session"
              />
              <Button
                size="sm"
                variant="secondary"
                disabled={sessionBusy !== null}
                onClick={() => void handleSaveSession()}
              >
                {sessionBusy === "save" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Save className="h-3.5 w-3.5" />
                )}
                Save
              </Button>
              <Button
                size="sm"
                variant="default"
                disabled={sessionBusy !== null}
                onClick={() => void handleLoadSession()}
              >
                {sessionBusy === "load" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                Load
              </Button>
            </div>
            {sessionError ? (
              <p role="alert" className="text-xs text-[var(--sem-error-text)]">
                {sessionError}
              </p>
            ) : null}
            {sessionMsg ? (
              <p role="status" className="text-xs text-[var(--sem-pass-text)]">
                {sessionMsg}
              </p>
            ) : null}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>3D Slicer Bundle Export</CardTitle>
            <Badge variant={canExportSlicer && hasImaging ? "neutral" : "warning"}>
              {canExportSlicer && hasImaging ? "Available" : "Unavailable"}
            </Badge>
          </CardHeader>
          <CardContent className="space-y-3">
            {!canExportSlicer || !hasImaging ? (
              <p className="text-xs text-[var(--text-secondary)]">
                {!hasImaging
                  ? "No imaging volumes in active session to export."
                  : "3D Slicer export is disabled in this server instance (requires pynumbra studio with [nifti])."}
              </p>
            ) : (
              <>
                <div className="flex flex-wrap gap-2 sm:flex-nowrap">
                  <Select
                    aria-label="Slicer export case"
                    value={slicerCaseId}
                    onChange={(e) => setSlicerCaseId(e.target.value)}
                    className="w-36 shrink-0"
                  >
                    {cases.map((c) => (
                      <option key={c.case_id} value={c.case_id}>
                        {c.case_id}
                      </option>
                    ))}
                  </Select>
                  <Input
                    aria-label="Slicer export directory"
                    value={slicerOutDir}
                    onChange={(e) => setSlicerOutDir(e.target.value)}
                    placeholder="/path/to/slicer_bundle"
                  />
                  <Button
                    size="default"
                    variant="secondary"
                    disabled={slicerBusy}
                    onClick={() => void handleExportSlicer()}
                    data-testid="btn-models-export-slicer"
                  >
                    {slicerBusy ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Download className="h-3.5 w-3.5" />
                    )}
                    Export
                  </Button>
                </div>
                <label className="inline-flex items-center gap-2 text-[11px] text-[var(--text-secondary)]">
                  <input
                    type="checkbox"
                    checked={slicerOverwrite}
                    onChange={(e) => setSlicerOverwrite(e.target.checked)}
                  />
                  <span>Overwrite existing files (default: false)</span>
                </label>
                {slicerError ? (
                  <p role="alert" className="text-xs text-[var(--sem-error-text)]">
                    {slicerError}
                  </p>
                ) : null}
                {slicerMsg ? (
                  <p role="status" className="text-xs text-[var(--sem-pass-text)]">
                    {slicerMsg}
                  </p>
                ) : null}
              </>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
