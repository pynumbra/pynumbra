import {
  FolderOpen,
  HardDrive,
  Layers,
  Loader2,
  Save,
  Sparkles,
  Table as TableIcon,
} from "lucide-react";
import { useEffect, useState } from "react";
import {
  browseDirectory,
  inspectCsv,
  loadDicom,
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
}> = [
  { key: "patient_col", label: "Patient ID" },
  { key: "time_col", label: "Survival Time" },
  { key: "event_col", label: "Event Indicator" },
  { key: "label_col", label: "Binary Label" },
  { key: "score_col", label: "Risk / Score" },
  { key: "subgroup_col", label: "Subgroup" },
  { key: "site_col", label: "Site / Institution" },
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

function seriesOptionLabel(s: DicomSeriesItem): string {
  const mod = (s.modality ?? "UNK").toUpperCase();
  const dims = formatDims(s.rows, s.columns);
  const count = typeof s.num_instances === "number" ? `${s.num_instances} slices` : "";
  const extra = s.label ? ` · ${s.label}` : "";
  return [mod, s.series_key ?? "", dims, count].filter(Boolean).join(" · ") + extra;
}

export function LoadDataModal({
  open,
  onClose,
  status,
  onWorkspaceUpdated,
  initialTab = "presets",
}: LoadDataModalProps) {
  const [tab, setTab] = useState<LoadDataTab>(initialTab);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [noticeMsg, setNoticeMsg] = useState<string | null>(null);

  // CSV state
  const [csvPath, setCsvPath] = useState("");
  const [csvFormat, setCsvFormat] = useState<"auto" | "csv" | "cbioportal">("auto");
  const [csvInspect, setCsvInspect] = useState<InspectCsvResponse | null>(null);
  const [csvMapping, setCsvMapping] = useState<CsvSuggestedMapping>({ ...EMPTY_MAPPING });
  const [timeUnit, setTimeUnit] = useState("months");
  const [survivalHorizon, setSurvivalHorizon] = useState("");

  // DICOM state
  const [dicomPath, setDicomPath] = useState("");
  const [dicomRecursive, setDicomRecursive] = useState(true);
  const [dicomScan, setDicomScan] = useState<ScanDicomResponse | null>(null);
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
  const [browserTarget, setBrowserTarget] = useState<"dicom" | "session" | null>(null);
  const [browseData, setBrowseData] = useState<BrowseResponse | null>(null);

  const updateCsvPath = (next: string) => {
    setCsvPath(next);
    if (next !== csvPath) {
      setCsvInspect(null);
      setCsvMapping({ ...EMPTY_MAPPING });
    }
  };

  const updateDicomPath = (next: string) => {
    setDicomPath(next);
    if (next !== dicomPath) {
      setDicomScan(null);
      setPickCt("");
      setPickRt("");
      setPickDose("");
      setPickSeg("");
    }
  };

  useEffect(() => {
    if (open) {
      setTab(initialTab);
      setErrorMsg(null);
      setNoticeMsg(null);
    }
  }, [open, initialTab]);

  const handleSelectPreset = async (presetKey: string) => {
    setBusy(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      await switchPreset(presetKey);
      await onWorkspaceUpdated();
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to switch preset.");
    } finally {
      setBusy(false);
    }
  };

  const handleInspectCsv = async () => {
    if (!csvPath.trim()) {
      setErrorMsg("Enter a local .csv file path to inspect.");
      return;
    }
    setBusy(true);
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
      setBusy(false);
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
    setBusy(true);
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
      setBusy(false);
    }
  };

  const handleOpenBrowse = async (target: "dicom" | "session", startPath?: string) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const data = await browseDirectory(startPath);
      setBrowseData(data);
      setBrowserTarget(target);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Unable to browse directory.");
    } finally {
      setBusy(false);
    }
  };

  const handleScanDicom = async () => {
    if (!dicomPath.trim()) {
      setErrorMsg("Enter a local DICOM folder path.");
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const scan = await scanDicom(dicomPath.trim(), dicomRecursive);
      setDicomScan(scan);
      const cts = seriesListFromScan(scan, "ct_series", ["CT", "MR", "PT", "PET", "CBCT"]);
      const rts = seriesListFromScan(scan, "rtstruct_series", ["RTSTRUCT"]);
      const doses = seriesListFromScan(scan, "rtdose_series", ["RTDOSE"]);
      const segs = seriesListFromScan(scan, "seg_series", ["SEG"]);
      setPickCt(cts[0]?.series_key ?? "");
      setPickRt(rts[0]?.series_key ?? "");
      setPickDose(doses[0]?.series_key ?? "");
      setPickSeg(segs[0]?.series_key ?? "");
      const label = folderBasename(scan.directory || dicomPath);
      setNoticeMsg(`Scanned ${label || "folder"}: found ${cts.length} imaging series.`);
    } catch (err) {
      setDicomScan(null);
      setErrorMsg(err instanceof Error ? err.message : "Failed to scan DICOM directory.");
    } finally {
      setBusy(false);
    }
  };

  const handleLoadDicom = async () => {
    if (!dicomPath.trim()) {
      setErrorMsg("Enter a local DICOM folder path.");
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const ov = await loadDicom({
        path: dicomPath.trim(),
        ct_series: pickCt.trim() || null,
        rtstruct_series: pickRt.trim() || null,
        rtdose_series: pickDose.trim() || null,
        seg_series: pickSeg.trim() || null,
        case_id: dicomCaseId.trim() || "DICOM_CASE_01",
        recursive: dicomRecursive,
        append: dicomAppend,
        patient_id: dicomPatientId.trim() || null,
      });
      await onWorkspaceUpdated(ov.findings ?? []);
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load DICOM study.");
    } finally {
      setBusy(false);
    }
  };

  const handleLoadSession = async () => {
    if (!sessionPath.trim()) {
      setErrorMsg("Enter a local session directory containing session.json.");
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const ov = await loadSessionDir(sessionPath.trim());
      await onWorkspaceUpdated(ov.findings ?? []);
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load session.");
    } finally {
      setBusy(false);
    }
  };

  const handleSaveSession = async () => {
    if (!sessionPath.trim()) {
      setErrorMsg("Enter a target directory to save the current session.");
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const res = await saveSessionDir(sessionPath.trim());
      const base = folderBasename(res.saved_path);
      setNoticeMsg(`Session saved to folder "${base || "output"}".`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to save session.");
    } finally {
      setBusy(false);
    }
  };

  const tabs: Array<{ id: LoadDataTab; label: string; icon: typeof Sparkles }> = [
    { id: "presets", label: "Presets", icon: Sparkles },
    { id: "csv", label: "CSV Cohort", icon: TableIcon },
    { id: "dicom", label: "DICOM Scanner", icon: Layers },
    { id: "session", label: "Session Save/Load", icon: HardDrive },
  ];

  const ctOptions = dicomScan
    ? seriesListFromScan(dicomScan, "ct_series", ["CT", "MR", "PT", "PET", "CBCT"])
    : [];
  const rtOptions = dicomScan
    ? seriesListFromScan(dicomScan, "rtstruct_series", ["RTSTRUCT"])
    : [];
  const doseOptions = dicomScan
    ? seriesListFromScan(dicomScan, "rtdose_series", ["RTDOSE"])
    : [];
  const segOptions = dicomScan ? seriesListFromScan(dicomScan, "seg_series", ["SEG"]) : [];

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Load Data"
      description="Switch built-in synthetic phantoms, inspect and load CSV cohorts, scan local DICOM folders, or manage saved sessions."
    >
      <div className="mb-4 flex flex-wrap gap-1 border-b border-[var(--border-subtle)] pb-2" role="tablist">
        {tabs.map((item) => {
          const Icon = item.icon;
          const active = tab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => {
                setTab(item.id);
                setErrorMsg(null);
                setNoticeMsg(null);
                setBrowserTarget(null);
              }}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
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
                    disabled={busy}
                    onClick={() => void handleSelectPreset(preset.key)}
                  >
                    {busy ? <Loader2 className="h-3 w-3 animate-spin" /> : null}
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
            <div className="flex gap-2">
              <Input
                id="csv-path-input"
                value={csvPath}
                onChange={(e) => updateCsvPath(e.target.value)}
                placeholder="/path/to/cohort.csv"
              />
              <Button
                variant="secondary"
                disabled={busy}
                onClick={() => void handleInspectCsv()}
                data-testid="btn-inspect-csv"
              >
                {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                Inspect CSV
              </Button>
            </div>
            {(status?.local_tabular_hints ?? []).length > 0 ? (
              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                <span className="text-[10px] text-[var(--text-muted)]">Detected:</span>
                {status?.local_tabular_hints.map((hint) => (
                  <button
                    key={hint}
                    type="button"
                    onClick={() => updateCsvPath(hint)}
                    className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 text-[10px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                  >
                    {folderBasename(hint)}
                  </button>
                ))}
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
                  <Table>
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

          <div className="flex justify-end gap-2">
            <Button
              variant="default"
              disabled={busy || (status !== null && !status.can_load_tabular)}
              onClick={() => void handleLoadTabular()}
              data-testid="btn-load-csv"
            >
              {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
              Load Cohort
            </Button>
          </div>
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
                disabled={busy}
                onClick={() => void handleOpenBrowse("dicom", dicomPath || undefined)}
                aria-label="Browse DICOM folder"
              >
                <FolderOpen className="h-3.5 w-3.5" />
                Browse
              </Button>
              <Button
                variant="secondary"
                disabled={busy || (status !== null && !status.can_scan_dicom)}
                onClick={() => void handleScanDicom()}
              >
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
              <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                <span className="text-[10px] text-[var(--text-muted)]">Detected:</span>
                {status?.local_data_hints.map((hint) => (
                  <button
                    key={hint}
                    type="button"
                    onClick={() => updateDicomPath(hint)}
                    className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 text-[10px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                  >
                    {folderBasename(hint)}
                  </button>
                ))}
              </div>
            ) : null}
          </div>

          {dicomScan ? (
            <div className="grid gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/30 p-3 sm:grid-cols-2">
              <div>
                <label htmlFor="pick-ct" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                  Primary Volume (CT/MR/PT)
                </label>
                <Select id="pick-ct" value={pickCt} onChange={(e) => setPickCt(e.target.value)}>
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
                <Select id="pick-rt" value={pickRt} onChange={(e) => setPickRt(e.target.value)}>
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
                <Select id="pick-dose" value={pickDose} onChange={(e) => setPickDose(e.target.value)}>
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
                <Select id="pick-seg" value={pickSeg} onChange={(e) => setPickSeg(e.target.value)}>
                  <option value="">(None)</option>
                  {segOptions.map((s, i) => (
                    <option key={s.series_key ?? i} value={s.series_key ?? ""}>
                      {seriesOptionLabel(s)}
                    </option>
                  ))}
                </Select>
              </div>
            </div>
          ) : null}

          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="dicom-case-id" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                Case ID (pseudonymous)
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

          <div className="flex items-center justify-between gap-2">
            <label className="inline-flex items-center gap-2 text-[11px] text-[var(--text-secondary)]">
              <input
                type="checkbox"
                checked={dicomAppend}
                onChange={(e) => setDicomAppend(e.target.checked)}
              />
              <span>Append to active cohort</span>
            </label>
            <Button
              variant="default"
              disabled={busy || (status !== null && !status.can_scan_dicom)}
              onClick={() => void handleLoadDicom()}
            >
              {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
              Load DICOM Study
            </Button>
          </div>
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
                disabled={busy}
                onClick={() => void handleOpenBrowse("session", sessionPath || undefined)}
              >
                <FolderOpen className="h-3.5 w-3.5" />
                Browse
              </Button>
            </div>
          </div>

          <div className="flex justify-end gap-2">
            <Button variant="secondary" disabled={busy} onClick={() => void handleSaveSession()}>
              <Save className="h-3.5 w-3.5" />
              Save Session
            </Button>
            <Button variant="default" disabled={busy} onClick={() => void handleLoadSession()}>
              Load Session
            </Button>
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
                <span className="truncate">{entry.name}</span>
                {entry.has_session_json ? (
                  <Badge variant="neutral">session.json</Badge>
                ) : null}
              </button>
            ))}
            {browseData.entries.length === 0 ? (
              <p className="px-2 py-2 text-[11px] text-[var(--text-muted)]">
                No subdirectories here ({browseData.n_files_here} files).
              </p>
            ) : null}
          </div>
        </div>
      ) : null}
    </Dialog>
  );
}
