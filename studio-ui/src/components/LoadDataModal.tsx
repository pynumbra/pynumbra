import {
  Check,
  FileText,
  FolderOpen,
  HardDrive,
  Layers,
  Loader2,
  Save,
  Sparkles,
  Table as TableIcon,
} from "lucide-react";
import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import {
  browseDirectory,
  inspectCsv,
  loadDicom,
  loadDicomBatch,
  loadSessionDir,
  loadTabularCohort,
  saveSessionDir,
  scanDicom,
  switchPreset,
} from "@/lib/api";
import { folderBasename, formatDims } from "@/lib/format";
import type {
  BrowseResponse,
  CsvSuggestedMapping,
  DicomBatchCaseSpec,
  DicomBatchLoadResponse,
  DicomCaseGroup,
  DicomSeriesItem,
  FindingItem,
  InspectCsvResponse,
  ScanDicomResponse,
  WorkspaceStatusPayload,
} from "@/lib/types";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Dialog } from "./ui/dialog";
import { Input, Select } from "./ui/input";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "./ui/table";

export type LoadDataTab = "presets" | "csv" | "dicom" | "session";

export interface LoadDataModalProps {
  open: boolean;
  onClose: () => void;
  status: WorkspaceStatusPayload | null;
  onWorkspaceUpdated: (extraFindings?: FindingItem[]) => Promise<void>;
  initialTab?: LoadDataTab;
}

const COLUMN_MAPPING_FIELDS: Array<{
  key: keyof CsvSuggestedMapping;
  label: string;
  placeholder: string;
}> = [
  { key: "patient_col", label: "Patient ID", placeholder: "e.g. patient_id" },
  { key: "time_col", label: "Survival Time", placeholder: "e.g. os_months" },
  { key: "event_col", label: "Event Indicator", placeholder: "e.g. os_event" },
  { key: "label_col", label: "Binary Label", placeholder: "e.g. label" },
  { key: "score_col", label: "Risk / Score", placeholder: "e.g. score" },
  { key: "subgroup_col", label: "Subgroup", placeholder: "e.g. stage" },
  { key: "site_col", label: "Site / Institution", placeholder: "e.g. site" },
];

const EMPTY_MAPPING: CsvSuggestedMapping = {
  time_col: null,
  event_col: null,
  label_col: null,
  score_col: null,
  subgroup_col: null,
  site_col: null,
  patient_col: null,
};

const ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

function validateNonPhiId(label: string, value: string): string | null {
  const trimmed = value.trim();
  if (!trimmed) return null;
  if (!ID_PATTERN.test(trimmed)) {
    return `${label} must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ (pseudonymous ID, no spaces or PHI characters).`;
  }
  return null;
}

function seriesFromListByModalities(
  list: DicomSeriesItem[],
  modalities: string[],
): DicomSeriesItem[] {
  return list.filter((s) => modalities.includes((s.modality ?? "").toUpperCase()));
}

function parseOptionalPositiveNumber(raw: string): {
  valid: boolean;
  value: number | null;
  error?: string;
} {
  const trimmed = raw.trim();
  if (!trimmed) return { valid: true, value: null };
  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed) || parsed <= 0) {
    return {
      valid: false,
      value: null,
      error: "Survival horizon must be a finite positive number (or leave blank).",
    };
  }
  return { valid: true, value: parsed };
}

function seriesListFromScan(
  scan: ScanDicomResponse,
  key: "ct_series" | "rtstruct_series" | "rtdose_series" | "seg_series",
  fallbackModalities: string[],
): DicomSeriesItem[] {
  const explicit = scan[key];
  if (Array.isArray(explicit) && explicit.length > 0) return explicit;
  if (Array.isArray(scan.series)) {
    return scan.series.filter((s) =>
      fallbackModalities.includes((s.modality ?? "").toUpperCase()),
    );
  }
  return [];
}

function rtplanListFromScan(scan: ScanDicomResponse): DicomSeriesItem[] {
  if (Array.isArray(scan.series)) {
    return scan.series.filter((s) => (s.modality ?? "").toUpperCase() === "RTPLAN");
  }
  return [];
}

function seriesOptionLabel(s: DicomSeriesItem): string {
  const mod = (s.modality ?? "UNK").toUpperCase();
  const dims = s.rows != null && s.columns != null ? formatDims(s.rows, s.columns) : "";
  const instCount = s.n_instances ?? s.num_instances;
  const count = typeof instCount === "number" ? `${instCount} ${instCount === 1 ? "instance" : "instances"}` : "";
  const extra = s.label ? ` · ${s.label}` : "";
  return [mod, s.series_key ?? "", dims, count].filter(Boolean).join(" · ") + extra;
}

function tabularHintType(path: string): "JSON" | "CSV" | null {
  const low = path.trim().toLowerCase();
  if (low.endsWith(".json")) return "JSON";
  if (low.endsWith(".csv")) return "CSV";
  return null;
}

function normalizeHintPath(value: string): string {
  const trimmed = value.trim();
  if (trimmed.length > 1) return trimmed.replace(/[/\\]+$/, "");
  return trimmed;
}

export function LoadDataModal({
  open,
  onClose,
  status,
  onWorkspaceUpdated,
  initialTab = "presets",
}: LoadDataModalProps) {
  const [tab, setTab] = useState<LoadDataTab>(initialTab);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const [activeAction, setActiveAction] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [noticeMsg, setNoticeMsg] = useState<string | null>(null);

  // CSV state
  const [csvPath, setCsvPath] = useState("");
  const [csvFormat, setCsvFormat] = useState<"auto" | "csv" | "cbioportal">("auto");
  const [csvInspect, setCsvInspect] = useState<InspectCsvResponse | null>(null);
  const [csvMapping, setCsvMapping] = useState<CsvSuggestedMapping>({ ...EMPTY_MAPPING });
  const [showManualMapping, setShowManualMapping] = useState(false);
  const [timeUnit, setTimeUnit] = useState("months");
  const [survivalHorizon, setSurvivalHorizon] = useState("");

  // DICOM state
  const [dicomPath, setDicomPath] = useState("");
  const [dicomRecursive, setDicomRecursive] = useState(true);
  const [dicomScan, setDicomScan] = useState<ScanDicomResponse | null>(null);
  const [focusedCaseId, setFocusedCaseId] = useState<string | null>(null);
  const [selectedCaseIds, setSelectedCaseIds] = useState<string[]>([]);
  const [batchSummary, setBatchSummary] = useState<DicomBatchLoadResponse | null>(null);
  const [pickCt, setPickCt] = useState("");
  const [pickRt, setPickRt] = useState("");
  const [pickDose, setPickDose] = useState("");
  const [pickSeg, setPickSeg] = useState("");
  const [dicomCaseId, setDicomCaseId] = useState("DICOM_CASE_01");
  const [dicomPatientId, setDicomPatientId] = useState("");
  const [dicomAppend, setDicomAppend] = useState(false);

  // Session state
  const [sessionPath, setSessionPath] = useState("");

  // Directory browser state
  const [browserTarget, setBrowserTarget] = useState<"csv" | "dicom" | "session" | null>(null);
  const [browseData, setBrowseData] = useState<BrowseResponse | null>(null);

  const isBusy = activeAction !== null;
  const isJsonSelected =
    csvFormat === "cbioportal" ||
    (csvFormat === "auto" && csvPath.trim().toLowerCase().endsWith(".json"));

  const updateCsvPath = (next: string) => {
    setCsvPath(next);
    if (next !== csvPath) {
      setCsvInspect(null);
      setCsvMapping({ ...EMPTY_MAPPING });
      setErrorMsg(null);
      setNoticeMsg(null);
    }
  };

  const applyFocusedCase = (grp: DicomCaseGroup) => {
    setFocusedCaseId(grp.case_id);
    setPickCt(grp.recommended_series.ct_series ?? "");
    setPickRt(grp.recommended_series.rtstruct_series ?? "");
    setPickDose(grp.recommended_series.rtdose_series ?? "");
    setPickSeg(grp.recommended_series.seg_series ?? "");
    setDicomCaseId(grp.case_id);
    setDicomPatientId(grp.patient_id);
  };

  const clearFocusedCase = () => {
    setFocusedCaseId(null);
    setPickCt("");
    setPickRt("");
    setPickDose("");
    setPickSeg("");
    setDicomCaseId("DICOM_CASE_01");
    setDicomPatientId("");
  };

  const updateDicomPath = (next: string) => {
    setDicomPath(next);
    if (next !== dicomPath) {
      setDicomScan(null);
      setSelectedCaseIds([]);
      setBatchSummary(null);
      clearFocusedCase();
    }
  };

  useEffect(() => {
    setTab(initialTab);
    if (open) {
      setErrorMsg(null);
      setNoticeMsg(null);
      setActiveAction(null);
    }
  }, [open, initialTab]);

  const handleSelectPreset = async (presetKey: string) => {
    setActiveAction(`preset:${presetKey}`);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      await switchPreset(presetKey);
      await onWorkspaceUpdated();
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to switch preset.");
    } finally {
      setActiveAction(null);
    }
  };

  const handleInspectCsv = async () => {
    if (isJsonSelected) return;
    if (!csvPath.trim()) {
      setErrorMsg("Enter a local .csv file path to inspect.");
      return;
    }
    setActiveAction("inspect-csv");
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const result = await inspectCsv(csvPath.trim());
      setCsvInspect(result);
      setCsvMapping({
        time_col: result.suggested_mapping.time_col ?? null,
        event_col: result.suggested_mapping.event_col ?? null,
        label_col: result.suggested_mapping.label_col ?? null,
        score_col: result.suggested_mapping.score_col ?? null,
        subgroup_col: result.suggested_mapping.subgroup_col ?? null,
        site_col: result.suggested_mapping.site_col ?? null,
        patient_col: result.suggested_mapping.patient_col ?? null,
      });
      setNoticeMsg(
        `Detected ${result.headers.length} columns${result.row_count_capped ? " (preview capped at 5 rows)" : ""}.`,
      );
    } catch (err) {
      setCsvInspect(null);
      setErrorMsg(err instanceof Error ? err.message : "Failed to inspect CSV file.");
    } finally {
      setActiveAction(null);
    }
  };

  const handleLoadTabular = async () => {
    const trimmedPath = csvPath.trim();
    if (!trimmedPath) {
      setErrorMsg("Enter a local tabular cohort file path.");
      return;
    }
    const horizonCheck = parseOptionalPositiveNumber(survivalHorizon);
    if (!horizonCheck.valid) {
      setErrorMsg(horizonCheck.error ?? "Invalid survival horizon.");
      return;
    }
    setActiveAction("load-csv");
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const ov = await loadTabularCohort({
        path: trimmedPath,
        format: csvFormat,
        time_col: csvMapping.time_col?.trim() || null,
        event_col: csvMapping.event_col?.trim() || null,
        label_col: csvMapping.label_col?.trim() || null,
        score_col: csvMapping.score_col?.trim() || null,
        subgroup_col: csvMapping.subgroup_col?.trim() || null,
        site_col: csvMapping.site_col?.trim() || null,
        patient_col: csvMapping.patient_col?.trim() || null,
        time_unit: timeUnit.trim() || "months",
        survival_horizon: horizonCheck.value,
      });
      await onWorkspaceUpdated(ov.findings ?? []);
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load tabular cohort.");
    } finally {
      setActiveAction(null);
    }
  };

  const handleOpenBrowse = async (
    target: "csv" | "dicom" | "session",
    startPath?: string,
  ) => {
    setActiveAction(`browse:${target}`);
    setErrorMsg(null);
    try {
      const data = await browseDirectory(startPath, {
        includeFiles: target === "csv",
      });
      setBrowseData(data);
      setBrowserTarget(target);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Unable to browse directory.");
    } finally {
      setActiveAction(null);
    }
  };

  const handleScanDicom = async () => {
    if (!dicomPath.trim()) {
      setErrorMsg("Enter a local DICOM folder path.");
      return;
    }
    setActiveAction("scan-dicom");
    setErrorMsg(null);
    setNoticeMsg(null);
    setBatchSummary(null);
    try {
      const scan = await scanDicom(dicomPath.trim(), dicomRecursive);
      setDicomScan(scan);
      const scannedCases = Array.isArray(scan.cases) ? scan.cases : [];
      if (scannedCases.length > 0) {
        const firstLoadable = scannedCases.find((c) => c.loadable) ?? scannedCases[0];
        if (firstLoadable) {
          applyFocusedCase(firstLoadable);
          setSelectedCaseIds(firstLoadable.loadable ? [firstLoadable.case_id] : []);
        }
        const loadableCount = scannedCases.filter((c) => c.loadable).length;
        const label = folderBasename(scan.directory_name || scan.directory || dicomPath);
        setNoticeMsg(
          `Scanned ${label || "folder"}: ${scannedCases.length} ${scannedCases.length === 1 ? "case" : "cases"} (${loadableCount} loadable)`,
        );
      } else {
        setFocusedCaseId(null);
        setSelectedCaseIds([]);
        const cts = seriesListFromScan(scan, "ct_series", ["CT", "MR", "PT", "PET", "CBCT"]);
        const rts = seriesListFromScan(scan, "rtstruct_series", ["RTSTRUCT"]);
        const doses = seriesListFromScan(scan, "rtdose_series", ["RTDOSE"]);
        const segs = seriesListFromScan(scan, "seg_series", ["SEG"]);
        const plans = rtplanListFromScan(scan);
        setPickCt(cts[0]?.series_key ?? "");
        setPickRt(rts[0]?.series_key ?? "");
        setPickDose(doses[0]?.series_key ?? "");
        setPickSeg(segs[0]?.series_key ?? "");
        const label = folderBasename(scan.directory_name || scan.directory || dicomPath);
        setNoticeMsg(
          `Scanned ${label || "folder"}: ${cts.length} MR/CT/PT · ${rts.length} RTSTRUCT · ${doses.length} RTDOSE · ${plans.length} RTPLAN · ${segs.length} SEG`,
        );
      }
    } catch (err) {
      setDicomScan(null);
      setFocusedCaseId(null);
      setSelectedCaseIds([]);
      setErrorMsg(err instanceof Error ? err.message : "Failed to scan DICOM directory.");
    } finally {
      setActiveAction(null);
    }
  };

  const buildBatchSpecFromGroup = (grp: DicomCaseGroup): DicomBatchCaseSpec => ({
    case_id: grp.case_id,
    patient_id: grp.patient_id,
    ct_series: grp.recommended_series.ct_series,
    rtstruct_series: grp.recommended_series.rtstruct_series ?? "none",
    rtdose_series: grp.recommended_series.rtdose_series ?? "none",
    seg_series: grp.recommended_series.seg_series ?? "none",
  });

  const executeBatchLoad = async (targets: DicomCaseGroup[], actionKey: string) => {
    if (!dicomPath.trim()) {
      setErrorMsg("Enter a local DICOM folder path.");
      return;
    }
    if (targets.length === 0) {
      setErrorMsg("Select at least one discovered case to load.");
      return;
    }
    setActiveAction(actionKey);
    setErrorMsg(null);
    setNoticeMsg(null);
    setBatchSummary(null);
    try {
      const specs = targets.map(buildBatchSpecFromGroup);
      const res = await loadDicomBatch({
        path: dicomPath.trim(),
        cases: specs,
        recursive: dicomRecursive,
        append: dicomAppend,
      });
      setBatchSummary(res);
      const summaryFinding: FindingItem[] = [
        ...(res.overview.findings ?? []),
        ...(res.n_skipped > 0
          ? [
              {
                code: "dicom_batch_partial_skip",
                severity: "warning" as const,
                message: `Batch DICOM load imported ${res.n_loaded} of ${res.n_requested} case(s); skipped ${res.n_skipped}.`,
              },
            ]
          : []),
      ];
      await onWorkspaceUpdated(summaryFinding);
      if (res.n_skipped === 0) {
        onClose();
      } else {
        setNoticeMsg(
          `Loaded ${res.n_loaded} of ${res.n_requested} cases · Skipped ${res.n_skipped}. Review per-case reasons below.`,
        );
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Batch DICOM load failed.");
    } finally {
      setActiveAction(null);
    }
  };

  const handleLoadDicom = async () => {
    if (!dicomPath.trim()) {
      setErrorMsg("Enter a local DICOM folder path.");
      return;
    }
    const scannedCases = Array.isArray(dicomScan?.cases) ? dicomScan.cases : [];
    if (scannedCases.length > 0 && selectedCaseIds.length === 0) {
      setErrorMsg("Select at least one loadable case to load.");
      return;
    }
    if (scannedCases.length > 0 && selectedCaseIds.length >= 2) {
      const selectedGroups = scannedCases.filter((c) => selectedCaseIds.includes(c.case_id));
      await executeBatchLoad(selectedGroups, "load-dicom");
      return;
    }

    const cidErr = validateNonPhiId("Case ID", dicomCaseId);
    if (cidErr) {
      setErrorMsg(cidErr);
      return;
    }
    const pidErr = validateNonPhiId("Patient ID", dicomPatientId);
    if (pidErr) {
      setErrorMsg(pidErr);
      return;
    }

    const activeGroup =
      scannedCases.length > 0
        ? (scannedCases.find((c) => c.case_id === selectedCaseIds[0]) ?? null)
        : null;
    if (scannedCases.length > 0 && (!activeGroup || !activeGroup.loadable)) {
      setErrorMsg("Select a loadable CT/MR/PT case to load.");
      return;
    }
    const allowedSeriesKeys = activeGroup
      ? new Set(activeGroup.series.map((s) => s.series_key ?? "").filter(Boolean))
      : null;
    const resolveForActiveGroup = (raw: string, fallback: string | null): string | null => {
      const trimmed = raw.trim();
      if (!activeGroup) return trimmed || fallback;
      if (!trimmed) return fallback;
      if (trimmed.toLowerCase() === "none") return "none";
      return allowedSeriesKeys?.has(trimmed) ? trimmed : fallback;
    };

    setActiveAction("load-dicom");
    setErrorMsg(null);
    setNoticeMsg(null);
    setBatchSummary(null);
    try {
      const ov = await loadDicom({
        path: dicomPath.trim(),
        ct_series: resolveForActiveGroup(pickCt, activeGroup?.recommended_series.ct_series ?? null),
        rtstruct_series: activeGroup
          ? resolveForActiveGroup(pickRt, "none")
          : pickRt.trim() || null,
        rtdose_series: activeGroup
          ? resolveForActiveGroup(pickDose, "none")
          : pickDose.trim() || null,
        seg_series: activeGroup
          ? resolveForActiveGroup(pickSeg, "none")
          : pickSeg.trim() || null,
        case_id: dicomCaseId.trim() || activeGroup?.case_id || "DICOM_CASE_01",
        recursive: dicomRecursive,
        append: dicomAppend,
        patient_id: dicomPatientId.trim() || activeGroup?.patient_id || null,
      });
      await onWorkspaceUpdated(ov.findings ?? []);
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load DICOM study.");
    } finally {
      setActiveAction(null);
    }
  };

  const handleLoadAllCases = async () => {
    const scannedCases = Array.isArray(dicomScan?.cases) ? dicomScan.cases : [];
    const loadable = scannedCases.filter((c) => c.loadable);
    if (loadable.length === 0) {
      setErrorMsg("No loadable CT/MR/PT cases were discovered in this folder.");
      return;
    }
    setSelectedCaseIds(loadable.map((c) => c.case_id));
    await executeBatchLoad(loadable, "load-all-dicom");
  };

  const handleLoadSession = async () => {
    if (!sessionPath.trim()) {
      setErrorMsg("Enter a local session directory containing session.json.");
      return;
    }
    setActiveAction("load-session");
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const ov = await loadSessionDir(sessionPath.trim());
      await onWorkspaceUpdated(ov.findings ?? []);
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load session.");
    } finally {
      setActiveAction(null);
    }
  };

  const handleSaveSession = async () => {
    if (!sessionPath.trim()) {
      setErrorMsg("Enter a target directory to save the current session.");
      return;
    }
    setActiveAction("save-session");
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const res = await saveSessionDir(sessionPath.trim());
      const base = folderBasename(res.saved_path);
      setNoticeMsg(`Session saved to folder "${base || "output"}".`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to save session.");
    } finally {
      setActiveAction(null);
    }
  };

  const tabs: Array<{ id: LoadDataTab; label: string; icon: typeof Sparkles }> = [
    { id: "presets", label: "Presets", icon: Sparkles },
    { id: "csv", label: "CSV Cohort", icon: TableIcon },
    { id: "dicom", label: "DICOM Scanner", icon: Layers },
    { id: "session", label: "Session Save/Load", icon: HardDrive },
  ];

  const selectTab = (nextId: LoadDataTab) => {
    setTab(nextId);
    setErrorMsg(null);
    setNoticeMsg(null);
    setBrowserTarget(null);
  };

  const onTabKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    let nextIndex = -1;
    if (event.key === "ArrowRight") {
      nextIndex = (index + 1) % tabs.length;
    } else if (event.key === "ArrowLeft") {
      nextIndex = (index - 1 + tabs.length) % tabs.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = tabs.length - 1;
    }
    if (nextIndex !== -1) {
      event.preventDefault();
      const targetTab = tabs[nextIndex];
      if (targetTab) {
        selectTab(targetTab.id);
        tabRefs.current[nextIndex]?.focus();
      }
    }
  };

  const scannedCases: DicomCaseGroup[] = Array.isArray(dicomScan?.cases) ? dicomScan.cases : [];
  const loadableCases = scannedCases.filter((c) => c.loadable);
  const focusedCase =
    scannedCases.length > 0
      ? selectedCaseIds.length === 1
        ? (scannedCases.find((c) => c.case_id === selectedCaseIds[0]) ?? null)
        : selectedCaseIds.length >= 2
          ? (scannedCases.find((c) => c.case_id === focusedCaseId) ??
            scannedCases.find((c) => c.case_id === selectedCaseIds[0]) ??
            null)
          : null
      : null;
  const maxBatchCases = dicomScan?.max_batch_cases ?? status?.max_batch_cases ?? 20;
  const memoryNote =
    dicomScan?.memory_note ??
    status?.memory_note ??
    `Sessions hold loaded 3D volumes in memory; batch loading is capped at ${maxBatchCases} cases per request.`;

  const ctOptions = focusedCase
    ? seriesFromListByModalities(focusedCase.series, ["CT", "MR", "PT", "PET", "CBCT"])
    : dicomScan
      ? seriesListFromScan(dicomScan, "ct_series", ["CT", "MR", "PT", "PET", "CBCT"])
      : [];
  const rtOptions = focusedCase
    ? seriesFromListByModalities(focusedCase.series, ["RTSTRUCT"])
    : dicomScan
      ? seriesListFromScan(dicomScan, "rtstruct_series", ["RTSTRUCT"])
      : [];
  const doseOptions = focusedCase
    ? seriesFromListByModalities(focusedCase.series, ["RTDOSE"])
    : dicomScan
      ? seriesListFromScan(dicomScan, "rtdose_series", ["RTDOSE"])
      : [];
  const segOptions = focusedCase
    ? seriesFromListByModalities(focusedCase.series, ["SEG"])
    : dicomScan
      ? seriesListFromScan(dicomScan, "seg_series", ["SEG"])
      : [];
  const rtplanOptions = focusedCase
    ? seriesFromListByModalities(focusedCase.series, ["RTPLAN"])
    : dicomScan
      ? rtplanListFromScan(dicomScan)
      : [];

  const isMultiSelect = scannedCases.length > 0 && selectedCaseIds.length >= 2;
  const toggleCaseSelection = (grp: DicomCaseGroup) => {
    if (!grp.loadable) return;
    const next = selectedCaseIds.includes(grp.case_id)
      ? selectedCaseIds.filter((id) => id !== grp.case_id)
      : [...selectedCaseIds, grp.case_id];
    setSelectedCaseIds(next);
    if (next.length === 0) {
      clearFocusedCase();
    } else if (next.length === 1) {
      const only = scannedCases.find((c) => c.case_id === next[0]);
      if (only) applyFocusedCase(only);
    } else if (!focusedCaseId || !next.includes(focusedCaseId)) {
      const firstChecked = scannedCases.find((c) => c.case_id === next[0]);
      if (firstChecked) applyFocusedCase(firstChecked);
    }
  };

  let stickyFooter: ReactNode = null;
  if (tab === "csv") {
    stickyFooter = (
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] text-[var(--text-muted)]">
          {isJsonSelected
            ? "cBioPortal JSON auto-maps schema on load."
            : "Map columns or load directly with auto-detection."}
        </span>
        <Button
          variant="default"
          disabled={isBusy || (status !== null && !status.can_load_tabular)}
          onClick={() => void handleLoadTabular()}
          data-testid="btn-load-csv"
        >
          {activeAction === "load-csv" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
          Load Cohort
        </Button>
      </div>
    );
  } else if (tab === "dicom") {
    const loadLabel = isMultiSelect
      ? `Load ${selectedCaseIds.length} Cases`
      : "Load DICOM Study";
    stickyFooter = (
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-[11px] text-[var(--text-muted)]">
          {dicomAppend
            ? "Append mode: keeps existing loaded cases."
            : "Replace mode: replaces active session."}
        </span>
        <div className="flex flex-wrap items-center gap-2">
          {loadableCases.length >= 2 ? (
            <Button
              variant="secondary"
              disabled={isBusy || (status !== null && !status.can_scan_dicom)}
              onClick={() => void handleLoadAllCases()}
              data-testid="btn-load-all-dicom"
            >
              {activeAction === "load-all-dicom" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : null}
              Load All Cases ({Math.min(loadableCases.length, maxBatchCases)})
            </Button>
          ) : null}
          <Button
            variant="default"
            disabled={
              isBusy ||
              (status !== null && !status.can_scan_dicom) ||
              (scannedCases.length > 0 && selectedCaseIds.length === 0)
            }
            onClick={() => void handleLoadDicom()}
            data-testid="btn-load-dicom"
          >
            {activeAction === "load-dicom" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : null}
            {loadLabel}
          </Button>
        </div>
      </div>
    );
  } else if (tab === "session") {
    stickyFooter = (
      <div className="flex justify-end gap-2">
        <Button
          variant="secondary"
          disabled={isBusy}
          onClick={() => void handleSaveSession()}
          data-testid="btn-save-session"
        >
          {activeAction === "save-session" ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Save className="h-3.5 w-3.5" />
          )}
          Save Session
        </Button>
        <Button
          variant="default"
          disabled={isBusy}
          onClick={() => void handleLoadSession()}
          data-testid="btn-load-session"
        >
          {activeAction === "load-session" ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : null}
          Load Session
        </Button>
      </div>
    );
  }

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Load Data"
      description="Switch built-in synthetic phantoms, inspect and load CSV cohorts, scan local DICOM folders, or manage saved sessions."
      footer={stickyFooter}
    >
      <div
        className="mb-4 flex flex-wrap gap-1 border-b border-[var(--border-subtle)] pb-2"
        role="tablist"
        aria-label="Load data sources"
      >
        {tabs.map((item, index) => {
          const Icon = item.icon;
          const active = tab === item.id;
          return (
            <button
              key={item.id}
              ref={(el) => {
                tabRefs.current[index] = el;
              }}
              id={`load-data-tab-${item.id}`}
              type="button"
              role="tab"
              aria-selected={active}
              aria-controls={`load-data-panel-${item.id}`}
              tabIndex={active ? 0 : -1}
              data-autofocus={active ? "" : undefined}
              onClick={() => selectTab(item.id)}
              onKeyDown={(e) => onTabKeyDown(e, index)}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                active
                  ? "bg-[var(--accent-muted)] text-[var(--accent-text)]"
                  : "text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              <span>{item.label}</span>
            </button>
          );
        })}
      </div>

      <div
        id={`load-data-panel-${tab}`}
        role="tabpanel"
        aria-labelledby={`load-data-tab-${tab}`}
      >

      {errorMsg ? (
        <div
          role="alert"
          className="mb-3 rounded-md border border-[var(--sem-error-border)] bg-[var(--sem-error-bg)] px-3 py-2 text-xs text-[var(--sem-error-text)]"
        >
          {errorMsg}
        </div>
      ) : null}

      {noticeMsg ? (
        <div className="mb-3 rounded-md border border-[var(--sem-pass-border)] bg-[var(--sem-pass-bg)] px-3 py-2 text-xs text-[var(--sem-pass-text)]">
          {noticeMsg}
        </div>
      ) : null}

      {tab === "presets" ? (
        <div className="grid gap-3 sm:grid-cols-2">
          {(status?.available_presets ?? []).map((preset) => {
            const isCurrent = status?.preset_key === preset.key;
            const isLoadingThis = activeAction === `preset:${preset.key}`;
            return (
              <div
                key={preset.key}
                className={`flex flex-col justify-between rounded-lg border p-3.5 ${
                  isCurrent
                    ? "border-[var(--accent)] bg-[var(--accent-muted)]/40"
                    : "border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40"
                }`}
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-[var(--text-primary)]">
                      {preset.label}
                    </span>
                    <Badge variant="neutral">{isCurrent ? "Active" : "Synthetic"}</Badge>
                  </div>
                  <p className="mt-1.5 text-[11px] text-[var(--text-secondary)]">
                    {preset.description}
                  </p>
                </div>
                <div className="mt-3">
                  <Button
                    variant={isCurrent ? "secondary" : "default"}
                    size="sm"
                    disabled={isBusy}
                    onClick={() => void handleSelectPreset(preset.key)}
                  >
                    {isLoadingThis ? <Loader2 className="h-3 w-3 animate-spin" /> : null}
                    {isCurrent ? "Reload Preset" : "Load Preset"}
                  </Button>
                </div>
              </div>
            );
          })}
        </div>
      ) : null}

      {tab === "csv" ? (
        <div className="space-y-4">
          {status && !status.can_load_tabular ? (
            <div className="rounded-md border border-[var(--sem-warning-border)] bg-[var(--sem-warning-bg)] px-3 py-2 text-xs text-[var(--sem-warning-text)]">
              Full tabular cohort loading is unavailable in this server instance (launch via{" "}
              <code>pynumbra studio</code>). Read-only CSV inspection remains available.
            </div>
          ) : null}

          <div className="space-y-2">
            <label htmlFor="csv-path-input" className="block text-[11px] font-medium text-[var(--text-secondary)]">
              Local CSV / cBioPortal JSON Path
            </label>
            <div className="flex flex-wrap gap-2 sm:flex-nowrap">
              <Input
                id="csv-path-input"
                value={csvPath}
                onChange={(e) => updateCsvPath(e.target.value)}
                placeholder="/path/to/cohort.csv"
              />
              <Button
                variant="secondary"
                disabled={isBusy}
                onClick={() => void handleOpenBrowse("csv", csvPath || undefined)}
                aria-label="Browse tabular cohort file"
                data-testid="btn-browse-csv"
              >
                {activeAction === "browse:csv" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <FolderOpen className="h-3.5 w-3.5" />
                )}
                Browse
              </Button>
              <Button
                variant="secondary"
                disabled={isBusy || isJsonSelected}
                onClick={() => void handleInspectCsv()}
                data-testid="btn-inspect-csv"
                title={
                  isJsonSelected
                    ? "Schema preview is available for .csv files only."
                    : "Preview first 5 rows and suggest column mappings."
                }
              >
                {activeAction === "inspect-csv" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : null}
                Inspect CSV
              </Button>
            </div>
            {isJsonSelected ? (
              <p className="text-[11px] text-[var(--text-secondary)]" data-testid="csv-json-hint">
                Schema preview is available for <code>.csv</code> files only — click{" "}
                <strong>Load Cohort</strong> directly for cBioPortal JSON.
              </p>
            ) : null}
            {(status?.local_tabular_hints ?? []).length > 0 ? (
              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                <span className="text-[10px] text-[var(--text-muted)]">Detected:</span>
                {status?.local_tabular_hints.map((hint) => {
                  const extBadge = tabularHintType(hint);
                  return (
                    <button
                      key={hint}
                      type="button"
                      onClick={() => updateCsvPath(hint)}
                      className="inline-flex items-center gap-1.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 text-[10px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                    >
                      <span>{folderBasename(hint)}</span>
                      {extBadge ? (
                        <span className="rounded bg-[var(--bg-canvas)] px-1 font-mono text-[10px] text-[var(--text-muted)]">
                          {extBadge}
                        </span>
                      ) : null}
                    </button>
                  );
                })}
              </div>
            ) : null}
          </div>

          <div className="grid gap-3 sm:grid-cols-3">
            <div>
              <label htmlFor="csv-format-select" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                Format
              </label>
              <Select
                id="csv-format-select"
                value={csvFormat}
                onChange={(e) => setCsvFormat(e.target.value as "auto" | "csv" | "cbioportal")}
              >
                <option value="auto">Auto-detect</option>
                <option value="csv">CSV</option>
                <option value="cbioportal">cBioPortal JSON</option>
              </Select>
            </div>
            <div>
              <label htmlFor="csv-time-unit" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                Time Unit
              </label>
              <Input
                id="csv-time-unit"
                value={timeUnit}
                onChange={(e) => setTimeUnit(e.target.value)}
                placeholder="months"
              />
            </div>
            <div>
              <label htmlFor="csv-horizon-input" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                Survival Horizon (optional)
              </label>
              <Input
                id="csv-horizon-input"
                value={survivalHorizon}
                onChange={(e) => setSurvivalHorizon(e.target.value)}
                placeholder="e.g. 24"
                className="tabular-nums"
              />
            </div>
          </div>

          {!csvInspect && !isJsonSelected ? (
            <div className="space-y-2">
              <button
                type="button"
                onClick={() => setShowManualMapping((v) => !v)}
                className="text-[11px] font-medium text-[var(--accent-text)] hover:underline cursor-pointer"
              >
                {showManualMapping ? "Hide manual column overrides" : "Set manual column names without inspecting"}
              </button>
              {showManualMapping ? (
                <div className="grid gap-2.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/30 p-3 sm:grid-cols-2 lg:grid-cols-3">
                  {COLUMN_MAPPING_FIELDS.map(({ key, label, placeholder }) => (
                    <div key={key}>
                      <label
                        htmlFor={`manual-${key}`}
                        className="mb-1 block text-[11px] text-[var(--text-secondary)]"
                      >
                        {label}
                      </label>
                      <Input
                        id={`manual-${key}`}
                        value={csvMapping[key] ?? ""}
                        onChange={(e) =>
                          setCsvMapping((prev) => ({
                            ...prev,
                            [key]: e.target.value ? e.target.value : null,
                          }))
                        }
                        placeholder={placeholder}
                      />
                    </div>
                  ))}
                </div>
              ) : null}
            </div>
          ) : null}

          {csvInspect ? (
            <div className="space-y-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/30 p-3">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-[var(--text-primary)]">
                  Column Mapping
                </span>
                <div className="flex items-center gap-1.5">
                  <Badge variant="neutral" className="tabular-nums">
                    {csvInspect.headers.length} columns
                  </Badge>
                  {csvInspect.row_count_capped ? (
                    <Badge variant="neutral">Preview capped (first 5 rows)</Badge>
                  ) : null}
                </div>
              </div>

              <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                {COLUMN_MAPPING_FIELDS.map(({ key, label }) => (
                  <div key={key}>
                    <label
                      htmlFor={`map-${key}`}
                      className="mb-1 block text-[11px] text-[var(--text-secondary)]"
                    >
                      {label}
                    </label>
                    <Select
                      id={`map-${key}`}
                      value={csvMapping[key] ?? ""}
                      onChange={(e) =>
                        setCsvMapping((prev) => ({
                          ...prev,
                          [key]: e.target.value ? e.target.value : null,
                        }))
                      }
                    >
                      <option value="">(None)</option>
                      {csvInspect.headers.map((header, idx) => (
                        <option key={`${header}-${idx}`} value={header}>
                          {header || "(unnamed)"}
                        </option>
                      ))}
                    </Select>
                  </div>
                ))}
              </div>

              <div>
                <p className="mb-1.5 text-[11px] font-medium text-[var(--text-secondary)]">
                  Preview ({csvInspect.preview_rows.length} rows)
                </p>
                <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
                  <Table stickyHeader maxHeight="180px">
                    <TableHeader>
                      <TableRow>
                        {csvInspect.headers.map((h, i) => (
                          <TableHead key={`${h}-${i}`}>{h || "(unnamed)"}</TableHead>
                        ))}
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {csvInspect.preview_rows.map((row, rIdx) => (
                        <TableRow key={rIdx}>
                          {csvInspect.headers.map((_, cIdx) => (
                            <TableCell key={cIdx} className="tabular-nums whitespace-nowrap text-[11px]">
                              {row[cIdx] ?? ""}
                            </TableCell>
                          ))}
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              </div>
            </div>
          ) : null}
        </div>
      ) : null}

      {tab === "dicom" ? (
        <div className="space-y-4">
          {status && !status.can_scan_dicom ? (
            <div className="rounded-md border border-[var(--sem-warning-border)] bg-[var(--sem-warning-bg)] px-3 py-2 text-xs text-[var(--sem-warning-text)]">
              Local DICOM scanning requires launching Studio via <code>pynumbra studio</code>.
            </div>
          ) : null}

          <div className="space-y-2">
            <label htmlFor="dicom-path-input" className="block text-[11px] font-medium text-[var(--text-secondary)]">
              DICOM Folder Path
            </label>
            <div className="flex gap-2">
              <Input
                id="dicom-path-input"
                value={dicomPath}
                onChange={(e) => updateDicomPath(e.target.value)}
                placeholder="/path/to/dicom_study"
              />
              <Button
                variant="secondary"
                disabled={isBusy}
                onClick={() => void handleOpenBrowse("dicom", dicomPath || undefined)}
                aria-label="Browse DICOM folder"
                data-testid="btn-browse-dicom"
              >
                {activeAction === "browse:dicom" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <FolderOpen className="h-3.5 w-3.5" />
                )}
                Browse
              </Button>
              <Button
                variant="secondary"
                disabled={isBusy || (status !== null && !status.can_scan_dicom)}
                onClick={() => void handleScanDicom()}
                data-testid="btn-scan-dicom"
              >
                {activeAction === "scan-dicom" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : null}
                Scan
              </Button>
            </div>
            <label className="inline-flex items-center gap-2 text-[11px] text-[var(--text-secondary)]">
              <input
                type="checkbox"
                checked={dicomRecursive}
                onChange={(e) => setDicomRecursive(e.target.checked)}
              />
              <span>Scan subfolders recursively</span>
            </label>
            {(status?.local_data_hints ?? []).length > 0 ? (
              <section
                aria-label="Detected local DICOM datasets"
                data-testid="dicom-detected-datasets"
                className="space-y-2 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-elevated)]/60 p-3"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    <Layers
                      className="h-3.5 w-3.5 shrink-0 text-[var(--accent-text)]"
                      aria-hidden="true"
                    />
                    <h3 className="text-xs font-semibold text-[var(--text-primary)]">
                      Detected local datasets
                    </h3>
                  </div>
                  <Badge variant="neutral" className="tabular-nums">
                    {status?.local_data_hints.length}{" "}
                    {status?.local_data_hints.length === 1 ? "folder" : "folders"}
                  </Badge>
                </div>
                <p className="text-[11px] text-[var(--text-secondary)]">
                  Select a detected folder to populate the DICOM path, then click{" "}
                  <strong>Scan</strong>.
                </p>
                <div className="grid gap-1.5 sm:grid-cols-2">
                  {status?.local_data_hints.map((hint) => {
                    const isSelected =
                      dicomPath.trim() !== "" &&
                      normalizeHintPath(dicomPath) === normalizeHintPath(hint);
                    return (
                      <button
                        key={hint}
                        type="button"
                        aria-pressed={isSelected}
                        data-selected={isSelected ? "true" : "false"}
                        onClick={() => updateDicomPath(hint)}
                        className={`group flex w-full items-center justify-between gap-2 rounded-md border px-3 py-2 text-left text-xs transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                          isSelected
                            ? "border-[var(--accent)] bg-[var(--accent-muted)] font-semibold text-[var(--accent-text)] ring-1 ring-[var(--accent)]"
                            : "border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-primary)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-hover)]"
                        }`}
                      >
                        <span className="inline-flex min-w-0 items-center gap-2">
                          {isSelected ? (
                            <Check
                              className="h-3.5 w-3.5 shrink-0 text-[var(--accent-text)]"
                              aria-hidden="true"
                            />
                          ) : (
                            <FolderOpen
                              className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)] group-hover:text-[var(--text-secondary)]"
                              aria-hidden="true"
                            />
                          )}
                          <span className="truncate">{folderBasename(hint)}</span>
                        </span>
                        {isSelected ? (
                          <span className="shrink-0 rounded bg-[var(--accent)] px-1.5 py-0.5 text-[10px] font-semibold leading-none text-[var(--accent-fg)]">
                            Selected
                          </span>
                        ) : null}
                      </button>
                    );
                  })}
                </div>
              </section>
            ) : null}
          </div>

          {scannedCases.length > 0 ? (
            <section
              aria-label="Discovered DICOM cases"
              data-testid="dicom-case-list"
              className="space-y-2.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-elevated)]/40 p-3"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  <h3 className="text-xs font-semibold text-[var(--text-primary)]">
                    Discovered Cases / Studies
                  </h3>
                  <Badge variant="neutral" className="tabular-nums">
                    {scannedCases.length} {scannedCases.length === 1 ? "case" : "cases"}
                  </Badge>
                  <Badge variant="neutral" className="tabular-nums">
                    {loadableCases.length} loadable
                  </Badge>
                  <Badge variant="neutral" className="tabular-nums">
                    Cap: {maxBatchCases} in memory
                  </Badge>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <Button
                    type="button"
                    size="sm"
                    variant="ghost"
                    disabled={isBusy || loadableCases.length === 0}
                    onClick={() => {
                      const nextIds = loadableCases
                        .slice(0, maxBatchCases)
                        .map((c) => c.case_id);
                      setSelectedCaseIds(nextIds);
                      if (nextIds.length === 1 && loadableCases[0]) {
                        applyFocusedCase(loadableCases[0]);
                      }
                    }}
                    data-testid="btn-select-all-cases"
                  >
                    Select all
                  </Button>
                  <Button
                    type="button"
                    size="sm"
                    variant="ghost"
                    disabled={isBusy || selectedCaseIds.length === 0}
                    onClick={() => {
                      setSelectedCaseIds([]);
                      clearFocusedCase();
                    }}
                    data-testid="btn-clear-selected-cases"
                  >
                    Clear
                  </Button>
                </div>
              </div>

              <p className="text-[11px] text-[var(--text-muted)]" data-testid="dicom-memory-note">
                {memoryNote} Case IDs and Patient IDs are deterministic anonymized labels (no raw
                DICOM PHI or host paths).
              </p>

              <div className="max-h-56 space-y-1.5 overflow-y-auto pr-1">
                {scannedCases.map((grp) => {
                  const isChecked = selectedCaseIds.includes(grp.case_id);
                  const isFocused = focusedCase?.case_id === grp.case_id;
                  return (
                    <div
                      key={grp.case_id}
                      data-testid={`dicom-case-row-${grp.case_id}`}
                      className={`flex items-start gap-2.5 rounded-md border px-2.5 py-2 text-xs transition-colors ${
                        !grp.loadable
                          ? "border-[var(--sem-warning-border)] bg-[var(--sem-warning-bg)]/40 opacity-85"
                          : isFocused || isChecked
                            ? "border-[var(--accent)] bg-[var(--accent-muted)]/30"
                            : "border-[var(--border-subtle)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]"
                      }`}
                    >
                      <input
                        type="checkbox"
                        aria-label={`Select case ${grp.case_id}`}
                        checked={isChecked}
                        disabled={!grp.loadable || isBusy}
                        onChange={() => toggleCaseSelection(grp)}
                        className="mt-0.5 cursor-pointer"
                      />
                      <button
                        type="button"
                        onClick={() => {
                          if (!grp.loadable) {
                            setNoticeMsg(
                              `${grp.case_id} is not loadable: ${grp.unloaded_reason ?? "no CT/MR/PT primary volume."}`,
                            );
                            return;
                          }
                          if (selectedCaseIds.length <= 1) {
                            setSelectedCaseIds([grp.case_id]);
                            applyFocusedCase(grp);
                          } else {
                            toggleCaseSelection(grp);
                          }
                        }}
                        className="min-w-0 flex-1 text-left cursor-pointer"
                      >
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-mono font-semibold text-[var(--text-primary)]">
                            {grp.case_id}
                          </span>
                          <Badge variant="neutral" className="font-mono text-[10px]">
                            {grp.patient_id}
                          </Badge>
                          {grp.modalities.map((mod) => (
                            <Badge key={mod} variant="neutral" className="text-[10px]">
                              {mod}
                            </Badge>
                          ))}
                          {!grp.loadable ? (
                            <Badge variant="warning" className="text-[10px]">
                              Not loadable
                            </Badge>
                          ) : null}
                          <span className="ml-auto font-mono text-[10px] text-[var(--text-muted)] tabular-nums">
                            {grp.primary_slices != null ? `${grp.primary_slices} slices · ` : ""}
                            {grp.total_instances} inst
                          </span>
                        </div>
                        {grp.pairing_hints.length > 0 ? (
                          <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
                            {grp.pairing_hints.join(" · ")}
                          </p>
                        ) : null}
                      </button>
                    </div>
                  );
                })}
              </div>
            </section>
          ) : null}

          {batchSummary ? (
            <div
              role="status"
              data-testid="dicom-batch-summary"
              className={`space-y-2 rounded-md border px-3 py-2.5 text-xs ${
                batchSummary.n_skipped > 0
                  ? "border-[var(--sem-warning-border)] bg-[var(--sem-warning-bg)] text-[var(--sem-warning-text)]"
                  : "border-[var(--sem-pass-border)] bg-[var(--sem-pass-bg)] text-[var(--sem-pass-text)]"
              }`}
            >
              <div className="flex flex-wrap items-center gap-2 font-medium tabular-nums">
                <span>
                  Loaded {batchSummary.n_loaded} / {batchSummary.n_requested} cases
                </span>
                <Badge variant={batchSummary.n_skipped > 0 ? "warning" : "pass"} className="tabular-nums">
                  Skipped: {batchSummary.n_skipped}
                </Badge>
                {batchSummary.batch_cap_applied ? (
                  <Badge variant="warning">Safety cap applied</Badge>
                ) : null}
              </div>
              {batchSummary.skipped.length > 0 ? (
                <ul className="space-y-1 text-[11px]">
                  {batchSummary.skipped.map((item, idx) => (
                    <li key={`${item.case_id}-${idx}`}>
                      <code className="font-mono font-semibold">{item.case_id}</code>:{" "}
                      {item.reason}
                    </li>
                  ))}
                </ul>
              ) : null}
            </div>
          ) : null}

          {dicomScan ? (
            <div className="space-y-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/30 p-3">
              <div className="flex flex-wrap items-center gap-1.5" data-testid="dicom-scan-counts">
                {focusedCase ? (
                  <Badge variant="neutral" className="font-mono">
                    Series for {focusedCase.case_id}
                  </Badge>
                ) : null}
                <Badge variant="neutral" className="tabular-nums">
                  {ctOptions.length} MR/CT/PT
                </Badge>
                <Badge variant="neutral" className="tabular-nums">
                  {rtOptions.length} RTSTRUCT
                </Badge>
                <Badge variant="neutral" className="tabular-nums">
                  {doseOptions.length} RTDOSE
                </Badge>
                <Badge variant="neutral" className="tabular-nums">
                  {segOptions.length} SEG
                </Badge>
                {rtplanOptions.length > 0 ? (
                  <Badge variant="neutral" className="tabular-nums">
                    {rtplanOptions.length} RTPLAN detected (read-only)
                  </Badge>
                ) : (
                  <Badge variant="neutral" className="tabular-nums">
                    0 RTPLAN
                  </Badge>
                )}
              </div>

              {isMultiSelect ? (
                <p className="text-[11px] text-[var(--text-secondary)]">
                  Batch mode ({selectedCaseIds.length} cases selected): each case uses its
                  recommended Frame-of-Reference matched series pairing automatically. Uncheck cases
                  to override a single case&apos;s series below.
                </p>
              ) : null}

              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label htmlFor="pick-ct" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                    Primary Volume (CT/MR/PT)
                  </label>
                  <Select
                    id="pick-ct"
                    value={pickCt}
                    disabled={isMultiSelect}
                    onChange={(e) => setPickCt(e.target.value)}
                  >
                    <option value="">(Auto-select)</option>
                    {ctOptions.map((s, i) => (
                      <option key={s.series_key ?? i} value={s.series_key ?? ""}>
                        {seriesOptionLabel(s)}
                      </option>
                    ))}
                  </Select>
                </div>
                <div>
                  <label htmlFor="pick-rt" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                    RTSTRUCT (optional)
                  </label>
                  <Select
                    id="pick-rt"
                    value={pickRt}
                    disabled={isMultiSelect}
                    onChange={(e) => setPickRt(e.target.value)}
                  >
                    <option value="">(None)</option>
                    {rtOptions.map((s, i) => (
                      <option key={s.series_key ?? i} value={s.series_key ?? ""}>
                        {seriesOptionLabel(s)}
                      </option>
                    ))}
                  </Select>
                </div>
                <div>
                  <label htmlFor="pick-dose" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                    RTDOSE (optional)
                  </label>
                  <Select
                    id="pick-dose"
                    value={pickDose}
                    disabled={isMultiSelect}
                    onChange={(e) => setPickDose(e.target.value)}
                  >
                    <option value="">(None)</option>
                    {doseOptions.map((s, i) => (
                      <option key={s.series_key ?? i} value={s.series_key ?? ""}>
                        {seriesOptionLabel(s)}
                      </option>
                    ))}
                  </Select>
                </div>
                <div>
                  <label htmlFor="pick-seg" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                    DICOM SEG (optional)
                  </label>
                  <Select
                    id="pick-seg"
                    value={pickSeg}
                    disabled={isMultiSelect}
                    onChange={(e) => setPickSeg(e.target.value)}
                  >
                    <option value="">(None)</option>
                    {segOptions.map((s, i) => (
                      <option key={s.series_key ?? i} value={s.series_key ?? ""}>
                        {seriesOptionLabel(s)}
                      </option>
                    ))}
                  </Select>
                </div>
              </div>
            </div>
          ) : null}

          <fieldset className="space-y-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/25 p-3">
            <legend className="px-1 text-[11px] font-medium text-[var(--text-secondary)]">
              Session Load Mode
            </legend>
            <div className="flex flex-wrap gap-4 text-xs">
              <label className="inline-flex items-center gap-2 cursor-pointer text-[var(--text-primary)]">
                <input
                  type="radio"
                  name="dicom-load-mode"
                  checked={!dicomAppend}
                  onChange={() => setDicomAppend(false)}
                />
                <span>Replace session</span>
              </label>
              <label className="inline-flex items-center gap-2 cursor-pointer text-[var(--text-primary)]">
                <input
                  type="radio"
                  name="dicom-load-mode"
                  checked={dicomAppend}
                  onChange={() => setDicomAppend(true)}
                />
                <span>Append to active cohort</span>
              </label>
            </div>
          </fieldset>

          {!isMultiSelect ? (
            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label htmlFor="dicom-case-id" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                  Case ID (pseudonymous non-PHI label)
                </label>
                <Input
                  id="dicom-case-id"
                  value={dicomCaseId}
                  onChange={(e) => setDicomCaseId(e.target.value)}
                />
              </div>
              <div>
                <label htmlFor="dicom-patient-id" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                  Patient ID (optional, for clustering)
                </label>
                <Input
                  id="dicom-patient-id"
                  value={dicomPatientId}
                  onChange={(e) => setDicomPatientId(e.target.value)}
                  placeholder="Defaults to Case ID"
                />
              </div>
            </div>
          ) : null}

          {!dicomAppend ? (
            <p
              data-testid="dicom-replace-hint"
              className="rounded-md border border-[var(--sem-warning-border)] bg-[var(--sem-warning-bg)] px-3 py-2 text-[11px] text-[var(--sem-warning-text)]"
            >
              Replace mode is active: loading will replace the active cohort{" "}
              {isMultiSelect ? (
                <>with {selectedCaseIds.length} selected cases</>
              ) : (
                <>
                  under <code className="font-mono">{dicomCaseId.trim() || "DICOM_CASE_01"}</code>
                </>
              )}
              . Switch to <strong>Append to active cohort</strong> to keep existing studies.
            </p>
          ) : null}
        </div>
      ) : null}

      {tab === "session" ? (
        <div className="space-y-4">
          <div className="space-y-2">
            <label htmlFor="session-path-input" className="block text-[11px] font-medium text-[var(--text-secondary)]">
              Session Directory (contains <code>session.json</code>)
            </label>
            <div className="flex gap-2">
              <Input
                id="session-path-input"
                value={sessionPath}
                onChange={(e) => setSessionPath(e.target.value)}
                placeholder="/path/to/studio_session"
              />
              <Button
                variant="secondary"
                disabled={isBusy}
                onClick={() => void handleOpenBrowse("session", sessionPath || undefined)}
                data-testid="btn-browse-session"
              >
                {activeAction === "browse:session" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <FolderOpen className="h-3.5 w-3.5" />
                )}
                Browse
              </Button>
            </div>
          </div>
        </div>
      ) : null}

      {browserTarget && browseData ? (
        <div className="mt-4 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-3">
          <div className="mb-2 flex items-center justify-between gap-2">
            <span className="truncate font-mono text-[11px] text-[var(--text-secondary)]">
              {browseData.current_path}
            </span>
            <div className="flex gap-1.5 shrink-0">
              {browseData.parent_path ? (
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => void handleOpenBrowse(browserTarget, browseData.parent_path ?? undefined)}
                >
                  Up
                </Button>
              ) : null}
              {browserTarget !== "csv" ? (
                <Button
                  size="sm"
                  variant="default"
                  onClick={() => {
                    if (browserTarget === "dicom") {
                      updateDicomPath(browseData.current_path);
                    } else {
                      setSessionPath(browseData.current_path);
                    }
                    setBrowserTarget(null);
                  }}
                >
                  Use Folder
                </Button>
              ) : null}
              <Button size="sm" variant="ghost" onClick={() => setBrowserTarget(null)}>
                Close
              </Button>
            </div>
          </div>
          <div className="max-h-40 space-y-1 overflow-y-auto">
            {browseData.entries.map((entry) => (
              <button
                key={entry.path}
                type="button"
                onClick={() => void handleOpenBrowse(browserTarget, entry.path)}
                className="flex w-full items-center justify-between rounded px-2 py-1 text-left text-[11px] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] cursor-pointer"
              >
                <span className="inline-flex items-center gap-1.5 truncate">
                  <FolderOpen className="h-3 w-3 shrink-0 text-[var(--text-muted)]" />
                  <span className="truncate">{entry.name}</span>
                </span>
                {entry.has_session_json ? (
                  <Badge variant="neutral">session.json</Badge>
                ) : null}
              </button>
            ))}
            {browserTarget === "csv" && Array.isArray(browseData.files)
              ? browseData.files.map((file) => (
                  <button
                    key={file.path}
                    type="button"
                    onClick={() => {
                      updateCsvPath(file.path);
                      setBrowserTarget(null);
                    }}
                    className="flex w-full items-center justify-between rounded px-2 py-1 text-left text-[11px] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] cursor-pointer"
                  >
                    <span className="inline-flex items-center gap-1.5 truncate">
                      <FileText className="h-3 w-3 shrink-0 text-[var(--text-muted)]" />
                      <span className="truncate">{file.name}</span>
                    </span>
                    <Badge variant="neutral" className="uppercase">
                      {file.ext}
                    </Badge>
                  </button>
                ))
              : null}
            {browseData.entries.length === 0 &&
            !(browserTarget === "csv" && browseData.files && browseData.files.length > 0) ? (
              <p className="px-2 py-2 text-[11px] text-[var(--text-muted)]">
                No matching items here ({browseData.n_files_here} files).
              </p>
            ) : null}
          </div>
        </div>
      ) : null}
      </div>
    </Dialog>
  );
}
