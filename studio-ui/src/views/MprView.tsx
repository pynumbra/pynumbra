import {
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Download,
  Eye,
  EyeOff,
  LayoutGrid,
  Layers,
  Loader2,
  Maximize2,
  Minimize2,
  Move,
  RotateCcw,
  Rows3,
  Square,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { exportSlicer, fetchSlice, fetchVoxel } from "@/lib/api";
import { formatDecimal, formatShape, formatSpacing } from "@/lib/format";
import { formatErrorCodeLabel, MPR_COLORS, renderMprPlaneCanvas } from "@/lib/mprCanvas";
import type {
  CaseSummary,
  OverviewPayload,
  OverlayMeta,
  SlicePayload,
  VoxelPayload,
  WorkspaceStatusPayload,
} from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input, Select } from "@/components/ui/input";

export interface MprViewProps {
  overview: OverviewPayload;
  status: WorkspaceStatusPayload | null;
  hasImaging: boolean;
  refreshToken?: number;
  onOpenLoadData: () => void;
}

type PlaneName = "axial" | "coronal" | "sagittal";
type MprLayoutMode = "grid" | "stacked" | "single";
type MprViewportSize = "standard" | "wide" | "full";

const VIEWPORT_CONTAINER_CLASS: Record<MprViewportSize, string> = {
  standard: "w-full max-w-5xl mx-auto",
  wide: "w-full max-w-[1440px] mx-auto",
  full: "w-full max-w-none",
};

const PANE_HEIGHT_CLASS: Record<MprLayoutMode, Record<MprViewportSize, string>> = {
  grid: {
    standard: "h-64",
    wide: "h-80",
    full: "h-[26rem]",
  },
  stacked: {
    standard: "h-[24rem]",
    wide: "h-[32rem]",
    full: "h-[40rem]",
  },
  single: {
    standard: "h-[28rem]",
    wide: "h-[36rem]",
    full: "h-[72vh] min-h-[30rem]",
  },
};

interface WindowPreset {
  id: string;
  label: string;
  center: number;
  width: number;
}

const HU_PRESETS: WindowPreset[] = [
  { id: "soft_tissue", label: "Soft Tissue (40/400)", center: 40, width: 400 },
  { id: "lung", label: "Lung (-600/1500)", center: -600, width: 1500 },
  { id: "bone", label: "Bone (300/1500)", center: 300, width: 1500 },
  { id: "brain", label: "Brain (40/80)", center: 40, width: 80 },
];

const PLANE_META: Record<
  PlaneName,
  {
    label: string;
    axisLabel: string;
    accentColor: string;
    rowColor: string;
    colColor: string;
    top: string;
    bottom: string;
    left: string;
    right: string;
  }
> = {
  // Okabe-Ito color-blind-safe plane/crosshair colors: Sky / Orange / Yellow
  axial: {
    label: "Axial",
    axisLabel: "S–I",
    accentColor: "#56b4e9",
    rowColor: "#e69f00",
    colColor: "#f0e442",
    top: "A",
    bottom: "P",
    left: "R",
    right: "L",
  },
  coronal: {
    label: "Coronal",
    axisLabel: "A–P",
    accentColor: "#e69f00",
    rowColor: "#56b4e9",
    colColor: "#f0e442",
    top: "S",
    bottom: "I",
    left: "R",
    right: "L",
  },
  sagittal: {
    label: "Sagittal",
    axisLabel: "R–L",
    accentColor: "#f0e442",
    rowColor: "#56b4e9",
    colColor: "#e69f00",
    top: "S",
    bottom: "I",
    left: "A",
    right: "P",
  },
};

const ZERO_PAN: Record<PlaneName, { x: number; y: number }> = {
  axial: { x: 0, y: 0 },
  coronal: { x: 0, y: 0 },
  sagittal: { x: 0, y: 0 },
};

function overlayEntriesFromCase(c: CaseSummary | undefined): Array<[string, OverlayMeta]> {
  if (!c || !c.available_overlays) return [];
  if (Array.isArray(c.available_overlays)) {
    return c.available_overlays.map((k) => [k, { label: k }]);
  }
  return Object.entries(c.available_overlays).sort(([a], [b]) => a.localeCompare(b));
}

function formatOverlayOptionLabel(key: string, meta: OverlayMeta): string {
  const label = meta.label || key;
  const unit = meta.intensity_unit?.trim();
  if (!unit) return label;
  const escaped = unit.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  if (new RegExp(`\\(${escaped}\\)`, "i").test(label)) {
    return label;
  }
  return `${label} (${unit})`;
}

export function MprView({
  overview,
  status,
  hasImaging,
  refreshToken = 0,
  onOpenLoadData,
}: MprViewProps) {
  const cases = overview.cases;
  const [selectedCaseId, setSelectedCaseId] = useState<string>(cases[0]?.case_id ?? "");

  const activeCase = useMemo(() => {
    if (cases.length === 0) return undefined;
    return cases.find((c) => c.case_id === selectedCaseId) ?? cases[0];
  }, [cases, selectedCaseId]);

  if (!hasImaging || !activeCase) {
    return (
      <div className="space-y-4">
        <div className="flex items-center gap-2">
          <h1 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
            3-View MPR
          </h1>
          <Badge variant="neutral">Imaging unavailable</Badge>
        </div>
        <Card>
          <CardContent className="flex flex-col items-start gap-3 p-6">
            <div className="flex items-center gap-2 text-xs font-medium text-[var(--text-primary)]">
              <Layers className="h-4 w-4 text-[var(--text-muted)]" />
              <span>No spatial imaging volumes in active session</span>
            </div>
            <p className="max-w-xl text-xs text-[var(--text-secondary)]">
              This workspace is currently in tabular-only mode. Load a local DICOM study or
              switch to a synthetic imaging preset to inspect orthogonal slices, masks, and dose
              overlays.
            </p>
            <Button variant="default" size="sm" onClick={onOpenLoadData}>
              Load Imaging Data
            </Button>
          </CardContent>
        </Card>
      </div>
    );
  }

  const viewerKey = `${refreshToken}:${activeCase.case_id}:${activeCase.intensity_unit ?? ""}:${activeCase.shape.join("x")}`;

  return (
    <MprCaseViewer
      key={viewerKey}
      activeCase={activeCase}
      cases={cases}
      isSyntheticDemo={overview.is_synthetic_demo}
      status={status}
      onSelectCase={setSelectedCaseId}
    />
  );
}

function initialCrosshairForCase(c: CaseSummary): [number, number, number] {
  const shape = c.shape;
  const init = c.initial_crosshair;
  const s = init?.s ?? Math.floor((shape[0] ?? 1) / 2);
  const r = init?.r ?? Math.floor((shape[1] ?? 1) / 2);
  const col = init?.c ?? Math.floor((shape[2] ?? 1) / 2);
  return [
    Math.max(0, Math.min((shape[0] ?? 1) - 1, s)),
    Math.max(0, Math.min((shape[1] ?? 1) - 1, r)),
    Math.max(0, Math.min((shape[2] ?? 1) - 1, col)),
  ];
}

function MprCaseViewer({
  activeCase,
  cases,
  isSyntheticDemo,
  status,
  onSelectCase,
}: {
  activeCase: CaseSummary;
  cases: CaseSummary[];
  isSyntheticDemo: boolean;
  status: WorkspaceStatusPayload | null;
  onSelectCase: (caseId: string) => void;
}) {
  const selectedCaseId = activeCase.case_id;
  const overlayEntries = useMemo(() => overlayEntriesFromCase(activeCase), [activeCase]);
  const maskKeys = useMemo(() => activeCase.available_reference_masks ?? [], [activeCase]);

  const [crosshair, setCrosshair] = useState<[number, number, number]>(() =>
    initialCrosshairForCase(activeCase),
  );
  const [selectedMask, setSelectedMask] = useState<string>(
    () => activeCase.default_reference_mask_key ?? maskKeys[0] ?? "",
  );
  const [selectedOverlay, setSelectedOverlay] = useState<string>("none");
  const [showRefMask, setShowRefMask] = useState(true);
  const [showPredMask, setShowPredMask] = useState(true);
  const [showErrorMap, setShowErrorMap] = useState(false);
  const [showCrosshairs, setShowCrosshairs] = useState(true);
  const [layoutMode, setLayoutMode] = useState<MprLayoutMode>("grid");
  const [maximizedPlane, setMaximizedPlane] = useState<PlaneName>("axial");
  const [viewportSize, setViewportSize] = useState<MprViewportSize>("standard");
  const previousMultiLayoutRef = useRef<"grid" | "stacked">("grid");
  const [overlayOpacity, setOverlayOpacity] = useState(0.5);
  const [zoom, setZoom] = useState(1);
  const [interactionMode, setInteractionMode] = useState<"crosshair" | "pan">("crosshair");
  const [pan, setPan] = useState<Record<PlaneName, { x: number; y: number }>>(() => ({
    axial: { x: 0, y: 0 },
    coronal: { x: 0, y: 0 },
    sagittal: { x: 0, y: 0 },
  }));

  const [winCenter, setWinCenter] = useState<number>(40);
  const [winWidth, setWinWidth] = useState<number>(400);
  const windowInitializedRef = useRef<boolean>(false);

  const [slices, setSlices] = useState<Record<PlaneName, SlicePayload | null>>({
    axial: null,
    coronal: null,
    sagittal: null,
  });
  const [voxel, setVoxel] = useState<VoxelPayload | null>(null);
  const [voxelLoading, setVoxelLoading] = useState(false);
  const [voxelError, setVoxelError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Slicer export state
  const [slicerOutDir, setSlicerOutDir] = useState("");
  const [slicerOverwrite, setSlicerOverwrite] = useState(false);
  const [slicerBusy, setSlicerBusy] = useState(false);
  const [slicerMsg, setSlicerMsg] = useState<string | null>(null);
  const [slicerError, setSlicerError] = useState<string | null>(null);

  const canvasRefs = useRef<Record<PlaneName, HTMLCanvasElement | null>>({
    axial: null,
    coronal: null,
    sagittal: null,
  });
  const draggingPlaneRef = useRef<PlaneName | null>(null);
  const panDragRef = useRef<{
    plane: PlaneName;
    startX: number;
    startY: number;
    originX: number;
    originY: number;
  } | null>(null);

  const [curS, curR, curC] = crosshair;

  // Fetch all 3 orthogonal planes from backend (single initial load per case)
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setErrorMsg(null);
    const opts = {
      overlay: selectedOverlay || "none",
      mask: selectedMask || undefined,
    };
    Promise.all([
      fetchSlice(selectedCaseId, "axial", { ...opts, index: curS }),
      fetchSlice(selectedCaseId, "coronal", { ...opts, index: curR }),
      fetchSlice(selectedCaseId, "sagittal", { ...opts, index: curC }),
    ])
      .then(([ax, co, sa]) => {
        if (cancelled) return;
        setSlices({ axial: ax, coronal: co, sagittal: sa });
        if (!windowInitializedRef.current) {
          windowInitializedRef.current = true;
          const unit = (ax.intensity_unit ?? "").toUpperCase();
          if (unit === "HU") {
            setWinCenter(40);
            setWinWidth(400);
          } else {
            const lo = ax.volume_min;
            const hi = ax.volume_max;
            setWinCenter(Number(((lo + hi) / 2).toFixed(2)));
            setWinWidth(Math.max(1e-3, Number((hi - lo).toFixed(2))));
          }
        }
        setLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setErrorMsg(err instanceof Error ? err.message : "Failed to load MPR slice payloads.");
        setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedCaseId, curS, curR, curC, selectedOverlay, selectedMask]);

  // Fetch backend LPS voxel readout for active crosshair
  useEffect(() => {
    let cancelled = false;
    setVoxelLoading(true);
    setVoxelError(null);
    setVoxel(null);
    fetchVoxel(selectedCaseId, curS, curR, curC, selectedMask || undefined)
      .then((res) => {
        if (cancelled) return;
        setVoxel(res);
        setVoxelLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setVoxel(null);
        setVoxelError(err instanceof Error ? err.message : "Failed to load voxel readout.");
        setVoxelLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedCaseId, curS, curR, curC, selectedMask]);

  // Imperatively paint HTML5 <canvas> buffers whenever slice or display params update
  useEffect(() => {
    const planes: PlaneName[] = ["axial", "coronal", "sagittal"];
    for (const plane of planes) {
      const canvas = canvasRefs.current[plane];
      const payload = slices[plane];
      if (!canvas || !payload) continue;
      const meta = PLANE_META[plane];
      const chRow = plane === "axial" ? curR : curS;
      const chCol = plane === "sagittal" ? curR : curC;
      const safeRow = Math.min(
        Math.max(0, payload.height - 1),
        Math.max(0, Math.floor(chRow / Math.max(1, payload.stride_r))),
      );
      const safeCol = Math.min(
        Math.max(0, payload.width - 1),
        Math.max(0, Math.floor(chCol / Math.max(1, payload.stride_c))),
      );
      renderMprPlaneCanvas(canvas, {
        baseImage: payload.image,
        windowCenter: Number.isFinite(winCenter) ? winCenter : 0,
        windowWidth: Number.isFinite(winWidth) ? Math.max(0.001, winWidth) : 1,
        flipVertical: payload.flip_vertical,
        referenceMask: payload.reference_mask,
        predictionMask: payload.prediction_mask,
        errorMap: payload.error_map,
        overlayMap: payload.overlay_map,
        overlayMin: payload.overlay_min,
        overlayMax: payload.overlay_max,
        overlayColormap: payload.overlay_meta?.colormap ?? "turbo",
        showRefMask,
        showPredMask,
        showErrorMap,
        showOverlay: selectedOverlay !== "none" && payload.overlay_map !== null,
        overlayOpacity,
        showCrosshairs,
        crosshairRow: safeRow,
        crosshairCol: safeCol,
        crosshairColorRow: meta.rowColor,
        crosshairColorCol: meta.colColor,
      });
    }
  }, [
    slices,
    winCenter,
    winWidth,
    showRefMask,
    showPredMask,
    showErrorMap,
    showCrosshairs,
    selectedOverlay,
    overlayOpacity,
    curS,
    curR,
    curC,
    layoutMode,
    maximizedPlane,
  ]);

  const updateCrosshairFromCanvas = useCallback(
    (plane: PlaneName, clientX: number, clientY: number) => {
      const canvas = canvasRefs.current[plane];
      const payload = slices[plane];
      if (!canvas || !payload) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const fx = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      const fy = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
      const dispRow = Math.min(payload.height - 1, Math.floor(fy * payload.height));
      const srcRow = payload.flip_vertical ? payload.height - 1 - dispRow : dispRow;
      const srcCol = Math.min(payload.width - 1, Math.floor(fx * payload.width));

      const shape = payload.shape_3d;
      const maxS = Math.max(0, (shape[0] ?? 1) - 1);
      const maxR = Math.max(0, (shape[1] ?? 1) - 1);
      const maxC = Math.max(0, (shape[2] ?? 1) - 1);
      const fullRow = srcRow * Math.max(1, payload.stride_r);
      const fullCol = srcCol * Math.max(1, payload.stride_c);

      setCrosshair(([prevS, prevR, prevC]) => {
        if (plane === "axial") {
          return [prevS, Math.min(maxR, fullRow), Math.min(maxC, fullCol)];
        }
        if (plane === "coronal") {
          return [Math.min(maxS, fullRow), prevR, Math.min(maxC, fullCol)];
        }
        return [Math.min(maxS, fullRow), Math.min(maxR, fullCol), prevC];
      });
    },
    [slices],
  );

  const handleAutoWindow = () => {
    const ax = slices.axial;
    if (!ax) return;
    setWinCenter(Number(((ax.volume_min + ax.volume_max) / 2).toFixed(2)));
    setWinWidth(Math.max(1e-3, Number((ax.volume_max - ax.volume_min).toFixed(2))));
  };

  const resetZoomAndPan = () => {
    setZoom(1);
    setPan({ ...ZERO_PAN });
    setInteractionMode("crosshair");
  };

  const handleZoomChange = (nextZoom: number) => {
    setZoom(nextZoom);
    if (nextZoom <= 1) {
      setPan({ ...ZERO_PAN });
      setInteractionMode("crosshair");
    }
  };

  const handleExportSlicer = async () => {
    if (!selectedCaseId) return;
    if (!slicerOutDir.trim()) {
      setSlicerError("Enter an output directory path for the 3D Slicer NIfTI bundle.");
      return;
    }
    setSlicerBusy(true);
    setSlicerError(null);
    setSlicerMsg(null);
    try {
      const res = await exportSlicer({
        case_id: selectedCaseId,
        output_dir: slicerOutDir.trim(),
        overwrite: slicerOverwrite,
      });
      setSlicerMsg(
        `Exported 3D Slicer bundle for ${res.case_id ?? selectedCaseId} (overwrite=${String(slicerOverwrite)}).`,
      );
    } catch (err) {
      setSlicerError(err instanceof Error ? err.message : "3D Slicer export failed.");
    } finally {
      setSlicerBusy(false);
    }
  };

  const maxS = Math.max(0, (activeCase.shape[0] ?? 1) - 1);
  const maxR = Math.max(0, (activeCase.shape[1] ?? 1) - 1);
  const maxC = Math.max(0, (activeCase.shape[2] ?? 1) - 1);
  const isHu = (activeCase.intensity_unit ?? "").toUpperCase() === "HU";
  const canExportSlicer = status?.can_export_slicer ?? false;
  const activeCaseIdx = Math.max(
    0,
    cases.findIndex((c) => c.case_id === selectedCaseId),
  );
  const activeCaseMods = Object.entries(activeCase.modalities_present ?? {})
    .filter(([, ok]) => ok)
    .map(([k]) => k.toUpperCase());
  const formatCaseOption = (c: CaseSummary) => {
    const mods = Object.entries(c.modalities_present ?? {})
      .filter(([, ok]) => ok)
      .map(([k]) => k.toUpperCase());
    const modSuffix = mods.length > 0 ? ` · ${mods.slice(0, 3).join("/")}` : "";
    return `${c.case_id}${modSuffix}`;
  };
  const visiblePlanes: PlaneName[] =
    layoutMode === "single" ? [maximizedPlane] : ["axial", "coronal", "sagittal"];
  const paneHeightClass = PANE_HEIGHT_CLASS[layoutMode][viewportSize];
  const planeGridClass =
    layoutMode === "grid" ? "grid gap-4 xl:grid-cols-3" : "grid gap-4 grid-cols-1";

  const handleSetLayoutMode = (next: MprLayoutMode) => {
    if (next === "grid" || next === "stacked") {
      previousMultiLayoutRef.current = next;
    } else if (layoutMode === "grid" || layoutMode === "stacked") {
      previousMultiLayoutRef.current = layoutMode;
    }
    setLayoutMode(next);
  };

  const handleTogglePlaneMaximize = (plane: PlaneName) => {
    if (layoutMode === "single") {
      setLayoutMode(previousMultiLayoutRef.current);
      return;
    }
    previousMultiLayoutRef.current = layoutMode;
    setMaximizedPlane(plane);
    setLayoutMode("single");
  };

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
              3-View MPR
            </h1>
            {isSyntheticDemo ? <Badge variant="neutral">SYNTHETIC DEMO</Badge> : null}
            {activeCase.coordinate_system ? (
              <Badge variant="neutral" className="font-mono">
                {activeCase.coordinate_system} · mm
              </Badge>
            ) : null}
            {activeCase.intensity_unit ? (
              <Badge variant="neutral" className="font-mono">
                {activeCase.intensity_unit}
              </Badge>
            ) : null}
          </div>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
            Synchronized axial, coronal, and sagittal HTML5 canvas planes honoring physical voxel
            aspect ratio and backend LPS coordinates.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {cases.length < 2 ? (
            <Select
              aria-label="Select imaging case"
              value={selectedCaseId}
              onChange={(e) => onSelectCase(e.target.value)}
              className="w-44"
            >
              {cases.map((c) => (
                <option key={c.case_id} value={c.case_id}>
                  {c.case_id}
                </option>
              ))}
            </Select>
          ) : null}
          <div
            role="group"
            aria-label="MPR pointer tool"
            className="inline-flex items-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5"
          >
            <button
              type="button"
              data-testid="mpr-tool-crosshair"
              aria-pressed={interactionMode === "crosshair"}
              onClick={() => setInteractionMode("crosshair")}
              className={`inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                interactionMode === "crosshair"
                  ? "bg-[var(--accent-muted)] text-[var(--accent-text)]"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Crosshair className="h-3 w-3" aria-hidden="true" />
              Crosshair
            </button>
            <button
              type="button"
              data-testid="mpr-tool-pan"
              aria-pressed={interactionMode === "pan"}
              disabled={zoom <= 1}
              onClick={() => setInteractionMode("pan")}
              title={
                zoom <= 1
                  ? "Zoom above 1.0× to enable panning (or hold Shift while dragging when zoomed)"
                  : "Drag to pan zoomed planes (or hold Shift + drag in Crosshair mode)"
              }
              className={`inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium transition-colors ${
                zoom <= 1
                  ? "cursor-not-allowed text-[var(--text-muted)] opacity-50"
                  : interactionMode === "pan"
                    ? "cursor-pointer bg-[var(--accent-muted)] text-[var(--accent-text)]"
                    : "cursor-pointer text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Move className="h-3 w-3" aria-hidden="true" />
              Pan
            </button>
          </div>
          <button
            type="button"
            data-testid="mpr-toggle-crosshairs"
            aria-pressed={showCrosshairs}
            onClick={() => setShowCrosshairs((v) => !v)}
            title={
              showCrosshairs
                ? "Hide rendered crosshair lines across all 3 planes"
                : "Show rendered crosshair lines across all 3 planes"
            }
            className={`inline-flex h-7 items-center gap-1.5 rounded-md border px-2.5 text-[11px] font-medium transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
              showCrosshairs
                ? "border-[var(--accent)] bg-[var(--accent-muted)] text-[var(--accent-text)]"
                : "border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
            }`}
          >
            {showCrosshairs ? (
              <Eye className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <EyeOff className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span>Crosshairs</span>
          </button>
          <Button
            variant="ghost"
            size="sm"
            onClick={resetZoomAndPan}
            title="Reset zoom and pan to 100%"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset Zoom
          </Button>
        </div>
      </div>

      {cases.length >= 2 ? (
        <div
          data-testid="mpr-active-case-switcher"
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--accent)]/50 bg-[var(--accent-muted)]/20 px-3 py-2"
        >
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--accent-text)]">
              Active Case
            </span>
            <Badge variant="neutral" className="font-mono tabular-nums">
              {activeCaseIdx + 1} / {cases.length}
            </Badge>
            <div className="flex items-center gap-1">
              <Button
                size="sm"
                variant="secondary"
                disabled={activeCaseIdx <= 0}
                onClick={() => {
                  const prev = cases[activeCaseIdx - 1];
                  if (prev) onSelectCase(prev.case_id);
                }}
                aria-label="Previous imaging case"
                className="h-7 px-2"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </Button>
              <Select
                aria-label="Select imaging case"
                value={selectedCaseId}
                onChange={(e) => onSelectCase(e.target.value)}
                className="h-7 w-56 font-mono text-xs"
              >
                {cases.map((c) => (
                  <option key={c.case_id} value={c.case_id}>
                    {formatCaseOption(c)}
                  </option>
                ))}
              </Select>
              <Button
                size="sm"
                variant="secondary"
                disabled={activeCaseIdx >= cases.length - 1}
                onClick={() => {
                  const next = cases[activeCaseIdx + 1];
                  if (next) onSelectCase(next.case_id);
                }}
                aria-label="Next imaging case"
                className="h-7 px-2"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </Button>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-[var(--text-secondary)]">
            {activeCaseMods.map((mod) => (
              <Badge key={mod} variant="neutral" className="text-[10px]">
                {mod}
              </Badge>
            ))}
            <span className="font-mono tabular-nums">{formatShape(activeCase.shape)}</span>
          </div>
        </div>
      ) : null}

      {errorMsg ? (
        <div
          role="alert"
          className="rounded-md border border-[var(--sem-error-border)] bg-[var(--sem-error-bg)] px-3 py-2 text-xs text-[var(--sem-error-text)]"
        >
          {errorMsg}
        </div>
      ) : null}

      {/* Controls Bar */}
      <Card>
        <CardContent className="grid gap-4 p-3.5 lg:grid-cols-4">
          {/* Overlays & masks */}
          <div className="space-y-2">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Masks &amp; Overlays
            </p>
            <div className="grid gap-2">
              <Select
                aria-label="Reference GT or SEG mask"
                value={selectedMask}
                onChange={(e) => setSelectedMask(e.target.value)}
              >
                {maskKeys.length === 0 ? <option value="">(No reference mask)</option> : null}
                {maskKeys.map((mk) => (
                  <option key={mk} value={mk}>
                    GT Mask: {mk}
                  </option>
                ))}
              </Select>
              <Select
                aria-label="Scalar overlay map"
                value={selectedOverlay}
                onChange={(e) => setSelectedOverlay(e.target.value)}
              >
                <option value="none">Overlay: None</option>
                {overlayEntries.map(([key, meta]) => (
                  <option key={key} value={key}>
                    {formatOverlayOptionLabel(key, meta)}
                  </option>
                ))}
              </Select>
            </div>
          </div>

          {/* Toggles */}
          <div className="space-y-2">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Layer Visibility
            </p>
            <div className="grid grid-cols-2 gap-1.5 text-xs">
              <label className="inline-flex items-center gap-1.5 text-[var(--text-secondary)]">
                <input
                  type="checkbox"
                  checked={showRefMask}
                  onChange={(e) => setShowRefMask(e.target.checked)}
                />
                <span>GT / SEG</span>
              </label>
              <label className="inline-flex items-center gap-1.5 text-[var(--text-secondary)]">
                <input
                  type="checkbox"
                  checked={showPredMask}
                  onChange={(e) => setShowPredMask(e.target.checked)}
                  disabled={!activeCase?.has_prediction_mask}
                />
                <span>Prediction</span>
              </label>
              <label className="inline-flex items-center gap-1.5 text-[var(--text-secondary)]">
                <input
                  type="checkbox"
                  checked={showErrorMap}
                  onChange={(e) => setShowErrorMap(e.target.checked)}
                  disabled={!activeCase?.has_error_map}
                />
                <span>Error Map</span>
              </label>
              <div className="col-span-2 flex items-center gap-2 pt-0.5 text-[11px] text-[var(--text-muted)]">
                <span>Opacity</span>
                <input
                  type="range"
                  aria-label="Overlay opacity"
                  min={0}
                  max={1}
                  step={0.05}
                  value={overlayOpacity}
                  onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                  className="flex-1"
                />
                <span className="w-8 text-right font-mono tabular-nums">
                  {Math.round(overlayOpacity * 100)}%
                </span>
              </div>
            </div>
          </div>

          {/* Window / Level */}
          <div className="space-y-2">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Window / Level &amp; Zoom
            </p>
            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-0.5 text-[10px] text-[var(--text-muted)]">
                <span>Level (Center)</span>
                <Input
                  type="number"
                  value={winCenter}
                  onChange={(e) => {
                    const parsed = Number(e.target.value);
                    if (Number.isFinite(parsed)) setWinCenter(parsed);
                  }}
                  className="h-7 font-mono text-xs tabular-nums"
                />
              </label>
              <label className="space-y-0.5 text-[10px] text-[var(--text-muted)]">
                <span>Width</span>
                <Input
                  type="number"
                  value={winWidth}
                  min={0.001}
                  onChange={(e) => {
                    const parsed = Number(e.target.value);
                    if (Number.isFinite(parsed)) setWinWidth(Math.max(0.001, parsed));
                  }}
                  className="h-7 font-mono text-xs tabular-nums"
                />
              </label>
            </div>
            <div className="flex flex-wrap items-center gap-1">
              {isHu
                ? HU_PRESETS.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => {
                        setWinCenter(p.center);
                        setWinWidth(p.width);
                      }}
                      className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-1.5 py-0.5 text-[10px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                    >
                      {p.label.split(" ")[0]}
                    </button>
                  ))
                : null}
              <button
                type="button"
                onClick={handleAutoWindow}
                className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-1.5 py-0.5 text-[10px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                Auto
              </button>
            </div>
            <label className="flex items-center gap-2 pt-0.5 text-[11px] text-[var(--text-muted)]">
              <span>Zoom</span>
              <input
                type="range"
                aria-label="Zoom factor"
                min={1}
                max={2.5}
                step={0.1}
                value={zoom}
                onChange={(e) => handleZoomChange(Number(e.target.value))}
                className="flex-1"
              />
              <span className="w-9 text-right font-mono tabular-nums">{zoom.toFixed(1)}×</span>
            </label>
          </div>

          {/* LPS Voxel Readout */}
          <div className="space-y-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 p-2.5 text-[11px] tabular-nums">
            <div className="flex items-center justify-between gap-2">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Crosshair Readout (LPS)
              </p>
              {voxelLoading ? (
                <span
                  role="status"
                  data-testid="voxel-loading-indicator"
                  className="inline-flex items-center gap-1 text-[10px] text-[var(--text-muted)]"
                >
                  <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                  Loading…
                </span>
              ) : null}
            </div>
            {voxelError ? (
              <p
                role="alert"
                data-testid="voxel-error-notice"
                className="rounded border border-[var(--sem-error-border)] bg-[var(--sem-error-bg)] px-2 py-1 text-[10px] text-[var(--sem-error-text)]"
              >
                {voxelError}
              </p>
            ) : null}
            <div className="flex justify-between gap-2">
              <span className="text-[var(--text-secondary)]">Index (s,r,c):</span>
              <span className="font-mono text-[var(--text-primary)]">
                ({curS}, {curR}, {curC})
              </span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-[var(--text-secondary)]">LPS (mm):</span>
              <span className="font-mono text-[var(--text-primary)]">
                {voxel
                  ? `(${formatDecimal(voxel.lps_mm[0], 1)}, ${formatDecimal(voxel.lps_mm[1], 1)}, ${formatDecimal(voxel.lps_mm[2], 1)})`
                  : voxelLoading
                    ? "Loading…"
                    : "—"}
              </span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-[var(--text-secondary)]">Intensity:</span>
              <span className="font-mono text-[var(--text-primary)]">
                {voxel
                  ? `${formatDecimal(voxel.intensity, 2)} ${voxel.intensity_unit}`
                  : voxelLoading
                    ? "Loading…"
                    : "—"}
              </span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-[var(--text-secondary)]">Masks / Err:</span>
              <span className="font-mono text-[var(--text-primary)]">
                {voxel
                  ? `GT:${voxel.in_reference_mask ? "1" : "0"} · P:${voxel.in_prediction_mask ? "1" : "0"} · ${formatErrorCodeLabel(voxel.error_code)}`
                  : "—"}
              </span>
            </div>
            {voxel && selectedOverlay !== "none" && voxel.overlays[selectedOverlay] ? (
              <div className="flex justify-between gap-2">
                <span className="text-[var(--text-secondary)]">Overlay:</span>
                <span className="font-mono text-[var(--text-primary)]">
                  {formatDecimal(voxel.overlays[selectedOverlay].value, 3)}{" "}
                  {voxel.overlays[selectedOverlay].unit}
                </span>
              </div>
            ) : null}
          </div>
        </CardContent>
      </Card>

      {/* Layout & Viewport Size Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1.5">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Layout
            </span>
            <div
              role="group"
              aria-label="MPR layout mode"
              className="inline-flex items-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5"
            >
              <button
                type="button"
                data-testid="mpr-layout-grid"
                aria-pressed={layoutMode === "grid"}
                onClick={() => handleSetLayoutMode("grid")}
                className={`inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                  layoutMode === "grid"
                    ? "bg-[var(--accent-muted)] text-[var(--accent-text)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                <LayoutGrid className="h-3 w-3" aria-hidden="true" />
                3-Up Grid
              </button>
              <button
                type="button"
                data-testid="mpr-layout-stacked"
                aria-pressed={layoutMode === "stacked"}
                onClick={() => handleSetLayoutMode("stacked")}
                className={`inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                  layoutMode === "stacked"
                    ? "bg-[var(--accent-muted)] text-[var(--accent-text)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                <Rows3 className="h-3 w-3" aria-hidden="true" />
                Stacked
              </button>
              <button
                type="button"
                data-testid="mpr-layout-single"
                aria-pressed={layoutMode === "single"}
                onClick={() => handleSetLayoutMode("single")}
                className={`inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                  layoutMode === "single"
                    ? "bg-[var(--accent-muted)] text-[var(--accent-text)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                <Square className="h-3 w-3" aria-hidden="true" />
                Single
              </button>
            </div>
          </div>

          {layoutMode === "single" ? (
            <div className="flex items-center gap-1.5">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Plane
              </span>
              <div
                role="group"
                aria-label="Active single plane"
                className="inline-flex items-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5"
              >
                {(["axial", "coronal", "sagittal"] as PlaneName[]).map((p) => (
                  <button
                    key={p}
                    type="button"
                    data-testid={`mpr-single-plane-${p}`}
                    aria-pressed={maximizedPlane === p}
                    onClick={() => setMaximizedPlane(p)}
                    className={`rounded px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                      maximizedPlane === p
                        ? "bg-[var(--accent-muted)] text-[var(--accent-text)]"
                        : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    {PLANE_META[p].label}
                  </button>
                ))}
              </div>
            </div>
          ) : null}
        </div>

        <div className="flex items-center gap-1.5">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            Size
          </span>
          <div
            role="group"
            aria-label="MPR viewport size"
            className="inline-flex items-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5"
          >
            {(
              [
                { id: "standard", label: "Standard" },
                { id: "wide", label: "Wide" },
                { id: "full", label: "Full" },
              ] as Array<{ id: MprViewportSize; label: string }>
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                data-testid={`mpr-size-${opt.id}`}
                aria-pressed={viewportSize === opt.id}
                onClick={() => setViewportSize(opt.id)}
                className={`rounded px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                  viewportSize === opt.id
                    ? "bg-[var(--accent-muted)] text-[var(--accent-text)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* 3-Plane Canvas Grid */}
      <div
        data-testid="mpr-planes-container"
        data-layout-mode={layoutMode}
        data-viewport-size={viewportSize}
        className={`${VIEWPORT_CONTAINER_CLASS[viewportSize]} ${planeGridClass}`}
      >
        {visiblePlanes.map((plane) => {
          const meta = PLANE_META[plane];
          const payload = slices[plane];
          const idx = plane === "axial" ? curS : plane === "coronal" ? curR : curC;
          const maxIdx = plane === "axial" ? maxS : plane === "coronal" ? maxR : maxC;
          const rawAspectRatio =
            payload && payload.physical_height_mm > 0
              ? payload.physical_width_mm / payload.physical_height_mm
              : 1;
          const aspectRatio =
            Number.isFinite(rawAspectRatio) && rawAspectRatio > 0 ? rawAspectRatio : 1;
          const isSingle = layoutMode === "single";

          return (
            <Card key={plane} data-testid={`mpr-plane-${plane}`}>
              <CardHeader className="py-2.5">
                <div className="flex items-center gap-2">
                  <span
                    aria-hidden="true"
                    data-testid={`mpr-header-dot-chip-${plane}`}
                    className="inline-flex items-center justify-center rounded-full bg-[#0b0d12] p-[2px] ring-1 ring-[#313d57]"
                  >
                    <span
                      data-testid={`mpr-header-dot-${plane}`}
                      className="block h-2.5 w-2.5 rounded-full"
                      style={{ backgroundColor: meta.accentColor }}
                    />
                  </span>
                  <CardTitle>{meta.label}</CardTitle>
                  {loading ? <Loader2 className="h-3 w-3 animate-spin text-[var(--text-muted)]" /> : null}
                </div>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-[11px] tabular-nums text-[var(--text-secondary)]">
                    {idx} / {maxIdx}
                    {payload
                      ? ` · ${formatDecimal(payload.physical_width_mm, 0)}×${formatDecimal(payload.physical_height_mm, 0)} mm`
                      : ""}
                  </span>
                  <button
                    type="button"
                    data-testid={isSingle ? `mpr-restore-${plane}` : `mpr-expand-${plane}`}
                    aria-label={
                      isSingle
                        ? "Restore multi-plane view"
                        : `Maximize ${meta.label} plane`
                    }
                    title={
                      isSingle
                        ? "Restore multi-plane view"
                        : `Maximize ${meta.label} plane`
                    }
                    onClick={() => handleTogglePlaneMaximize(plane)}
                    className="inline-flex h-6 items-center gap-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-1.5 text-[10px] font-medium text-[var(--text-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
                  >
                    {isSingle ? (
                      <>
                        <Minimize2 className="h-3 w-3" aria-hidden="true" />
                        <span>Restore</span>
                      </>
                    ) : (
                      <Maximize2 className="h-3 w-3" aria-hidden="true" />
                    )}
                  </button>
                </div>
              </CardHeader>
              <CardContent className="space-y-2.5 p-3">
                <div
                  data-testid={`mpr-viewport-${plane}`}
                  style={{ containerType: "size" }}
                  className={`relative flex ${paneHeightClass} w-full items-center justify-center overflow-hidden rounded border border-[var(--border-subtle)] bg-black select-none`}
                  onWheel={(e) => {
                    e.preventDefault();
                    const delta = e.deltaY > 0 ? 1 : -1;
                    setCrosshair(([s, r, c]) => {
                      if (plane === "axial") return [Math.max(0, Math.min(maxS, s + delta)), r, c];
                      if (plane === "coronal") return [s, Math.max(0, Math.min(maxR, r + delta)), c];
                      return [s, r, Math.max(0, Math.min(maxC, c + delta))];
                    });
                  }}
                >
                  {/* Anatomical orientation markers */}
                  <span
                    data-testid={`mpr-marker-${plane}-top`}
                    className="pointer-events-none absolute top-1 left-1/2 -translate-x-1/2 z-10 rounded-full bg-[#0b0d12]/80 px-1.5 py-0.5 font-mono text-[10px] leading-none font-semibold text-white shadow-sm ring-1 ring-white/20 backdrop-blur-[1px]"
                  >
                    {meta.top}
                  </span>
                  <span
                    data-testid={`mpr-marker-${plane}-bottom`}
                    className="pointer-events-none absolute bottom-1 left-1/2 -translate-x-1/2 z-10 rounded-full bg-[#0b0d12]/80 px-1.5 py-0.5 font-mono text-[10px] leading-none font-semibold text-white shadow-sm ring-1 ring-white/20 backdrop-blur-[1px]"
                  >
                    {meta.bottom}
                  </span>
                  <span
                    data-testid={`mpr-marker-${plane}-left`}
                    className="pointer-events-none absolute left-1 top-1/2 -translate-y-1/2 z-10 rounded-full bg-[#0b0d12]/80 px-1.5 py-0.5 font-mono text-[10px] leading-none font-semibold text-white shadow-sm ring-1 ring-white/20 backdrop-blur-[1px]"
                  >
                    {meta.left}
                  </span>
                  <span
                    data-testid={`mpr-marker-${plane}-right`}
                    className="pointer-events-none absolute right-1 top-1/2 -translate-y-1/2 z-10 rounded-full bg-[#0b0d12]/80 px-1.5 py-0.5 font-mono text-[10px] leading-none font-semibold text-white shadow-sm ring-1 ring-white/20 backdrop-blur-[1px]"
                  >
                    {meta.right}
                  </span>

                  <canvas
                    ref={(el) => {
                      canvasRefs.current[plane] = el;
                    }}
                    aria-label={`${meta.label} slice canvas`}
                    style={{
                      width: `min(100cqw, ${Number((aspectRatio * 100).toFixed(4))}cqh)`,
                      height: `min(100cqh, ${Number((100 / aspectRatio).toFixed(4))}cqw)`,
                      transform: `translate(${pan[plane].x}px, ${pan[plane].y}px) scale(${zoom})`,
                      imageRendering: "pixelated",
                    }}
                    className={
                      zoom > 1 && interactionMode === "pan"
                        ? "shrink-0 cursor-grab active:cursor-grabbing"
                        : "shrink-0 cursor-crosshair"
                    }
                    onMouseDown={(e) => {
                      if (zoom > 1 && (interactionMode === "pan" || e.shiftKey)) {
                        panDragRef.current = {
                          plane,
                          startX: e.clientX,
                          startY: e.clientY,
                          originX: pan[plane].x,
                          originY: pan[plane].y,
                        };
                        return;
                      }
                      draggingPlaneRef.current = plane;
                      updateCrosshairFromCanvas(plane, e.clientX, e.clientY);
                    }}
                    onMouseMove={(e) => {
                      if (panDragRef.current?.plane === plane) {
                        const drag = panDragRef.current;
                        const rect = canvasRefs.current[plane]?.getBoundingClientRect();
                        const maxOffsetX =
                          rect && rect.width > 0
                            ? Math.max(60, Math.round(rect.width * 0.5))
                            : Math.max(60, Math.round(160 * zoom));
                        const maxOffsetY =
                          rect && rect.height > 0
                            ? Math.max(60, Math.round(rect.height * 0.5))
                            : Math.max(60, Math.round(160 * zoom));
                        const nextX = Math.max(
                          -maxOffsetX,
                          Math.min(maxOffsetX, drag.originX + (e.clientX - drag.startX)),
                        );
                        const nextY = Math.max(
                          -maxOffsetY,
                          Math.min(maxOffsetY, drag.originY + (e.clientY - drag.startY)),
                        );
                        setPan((prev) => ({ ...prev, [plane]: { x: nextX, y: nextY } }));
                        return;
                      }
                      if (draggingPlaneRef.current === plane) {
                        updateCrosshairFromCanvas(plane, e.clientX, e.clientY);
                      }
                    }}
                    onMouseUp={() => {
                      draggingPlaneRef.current = null;
                      panDragRef.current = null;
                    }}
                    onMouseLeave={() => {
                      draggingPlaneRef.current = null;
                      panDragRef.current = null;
                    }}
                  />
                </div>

                <div className="flex items-center gap-2">
                  <input
                    type="range"
                    aria-label={`${meta.label} slice index`}
                    min={0}
                    max={maxIdx}
                    value={idx}
                    onChange={(e) => {
                      const next = Number(e.target.value);
                      setCrosshair(([s, r, c]) => {
                        if (plane === "axial") return [next, r, c];
                        if (plane === "coronal") return [s, next, c];
                        return [s, r, next];
                      });
                    }}
                    className="flex-1"
                  />
                  <span className="w-10 text-right font-mono text-[10px] tabular-nums text-[var(--text-muted)]">
                    {idx}
                  </span>
                </div>
              </CardContent>
            </Card>
          );
        })}
      </div>

      {/* Error Map Legend & Case Metadata */}
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader className="py-2.5">
            <CardTitle>Overlay &amp; Error Map Legend</CardTitle>
            <span className="font-mono text-[10px] text-[var(--text-muted)]">
              {activeCase ? `${formatShape(activeCase.shape)} · ${formatSpacing(activeCase.spacing_mm)}` : ""}
            </span>
          </CardHeader>
          <CardContent className="space-y-2.5 text-[11px]">
            <div className="flex flex-wrap gap-2" data-testid="mpr-overlay-legend">
              <Badge variant="neutral" className="gap-1.5">
                <span
                  aria-hidden="true"
                  data-testid="legend-swatch-chip-ref"
                  className="inline-flex items-center justify-center rounded-[3px] bg-[#0b0d12] p-[2px] ring-1 ring-[#313d57]"
                >
                  <span
                    data-testid="legend-swatch-ref"
                    className="block h-2.5 w-2.5 rounded-[1px]"
                    style={{ backgroundColor: MPR_COLORS.refMask.css }}
                  />
                </span>
                GT / SEG: Sky Tint
              </Badge>
              <Badge variant="neutral" className="gap-1.5">
                <span
                  aria-hidden="true"
                  data-testid="legend-swatch-chip-pred"
                  className="inline-flex items-center justify-center rounded-[3px] bg-[#0b0d12] p-[2px] ring-1 ring-[#313d57]"
                >
                  <span
                    data-testid="legend-swatch-pred"
                    className="block h-2.5 w-2.5 rounded-[1px] border-2"
                    style={{
                      borderColor: MPR_COLORS.predMask.css,
                      backgroundColor: "rgba(232, 121, 249, 0.25)",
                    }}
                  />
                </span>
                Prediction: Magenta Contour
              </Badge>
              <Badge variant="pass" className="gap-1.5">
                <span
                  aria-hidden="true"
                  data-testid="legend-swatch-chip-tp"
                  className="inline-flex items-center justify-center rounded-[3px] bg-[#0b0d12] p-[2px] ring-1 ring-[#313d57]"
                >
                  <span
                    data-testid="legend-swatch-tp"
                    className="block h-2.5 w-2.5 rounded-[1px]"
                    style={{ backgroundColor: MPR_COLORS.tp.css }}
                  />
                </span>
                1 = TP
              </Badge>
              <Badge variant="warning" className="gap-1.5">
                <span
                  aria-hidden="true"
                  data-testid="legend-swatch-chip-fp"
                  className="inline-flex items-center justify-center rounded-[3px] bg-[#0b0d12] p-[2px] ring-1 ring-[#313d57]"
                >
                  <span
                    data-testid="legend-swatch-fp"
                    className="block h-2.5 w-2.5 rounded-[1px]"
                    style={{ backgroundColor: MPR_COLORS.fp.css }}
                  />
                </span>
                2 = FP
              </Badge>
              <Badge variant="error" className="gap-1.5">
                <span
                  aria-hidden="true"
                  data-testid="legend-swatch-chip-fn"
                  className="inline-flex items-center justify-center rounded-[3px] bg-[#0b0d12] p-[2px] ring-1 ring-[#313d57]"
                >
                  <span
                    data-testid="legend-swatch-fn"
                    className="block h-2.5 w-2.5 rounded-[1px]"
                    style={{ backgroundColor: MPR_COLORS.fn.css }}
                  />
                </span>
                3 = FN
              </Badge>
              <Badge variant="neutral" className="gap-1.5 font-mono">
                <span
                  aria-hidden="true"
                  data-testid="legend-swatch-chip-unevaluated"
                  className="inline-flex items-center justify-center rounded-[3px] bg-[#0b0d12] p-[2px] ring-1 ring-[#313d57]"
                >
                  <span
                    data-testid="legend-swatch-unevaluated"
                    className="block h-2.5 w-2.5 rounded-[1px]"
                    style={{
                      backgroundImage: `repeating-linear-gradient(-45deg, ${MPR_COLORS.unevaluatedLight.css} 0 2px, ${MPR_COLORS.unevaluatedDark.css} 2px 4px)`,
                    }}
                  />
                </span>
                255 = UNEVALUATED (Hatched)
              </Badge>
              {activeCase?.rtplan_summary ? (
                <Badge variant="neutral">RTPLAN metadata present (read-only)</Badge>
              ) : null}
            </div>
            <div
              className="flex flex-wrap items-center gap-3 border-t border-[var(--border-subtle)] pt-2 text-[10px] text-[var(--text-secondary)]"
              data-testid="mpr-crosshair-legend"
            >
              <span className="font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Crosshair Axes:
              </span>
              {(["axial", "coronal", "sagittal"] as PlaneName[]).map((plane) => (
                <span key={plane} className="inline-flex items-center gap-1.5 font-mono">
                  <span
                    aria-hidden="true"
                    data-testid={`crosshair-legend-chip-${plane}`}
                    className="inline-flex items-center justify-center rounded-full bg-[#0b0d12] px-1 py-[3px] ring-1 ring-[#313d57]"
                  >
                    <span
                      data-testid={`crosshair-legend-swatch-${plane}`}
                      className="block h-1 w-3.5 rounded-full"
                      style={{ backgroundColor: PLANE_META[plane].accentColor }}
                    />
                  </span>
                  <span>
                    {PLANE_META[plane].label} ({PLANE_META[plane].axisLabel})
                  </span>
                </span>
              ))}
            </div>
          </CardContent>
        </Card>

        {/* 3D Slicer Export (UC-005) */}
        <Card>
          <CardHeader className="py-2.5">
            <CardTitle>3D Slicer Export (NIfTI-1 Bundle)</CardTitle>
            <Badge variant={canExportSlicer ? "neutral" : "warning"}>
              {canExportSlicer ? "Available" : "Unavailable"}
            </Badge>
          </CardHeader>
          <CardContent className="space-y-2.5">
            {!canExportSlicer ? (
              <p className="text-[11px] text-[var(--text-secondary)]">
                3D Slicer export is disabled in this server instance (launch via{" "}
                <code>pynumbra studio</code> with the <code>[nifti]</code> extra installed).
              </p>
            ) : (
              <>
                <div className="flex flex-wrap gap-2 sm:flex-nowrap">
                  <Input
                    aria-label="3D Slicer output directory"
                    value={slicerOutDir}
                    onChange={(e) => setSlicerOutDir(e.target.value)}
                    placeholder="/path/to/slicer_bundle"
                  />
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={slicerBusy}
                    onClick={() => void handleExportSlicer()}
                    data-testid="btn-export-slicer"
                  >
                    {slicerBusy ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Download className="h-3.5 w-3.5" />
                    )}
                    3D Slicer Export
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
                  <p role="alert" className="text-[11px] text-[var(--sem-error-text)]">
                    {slicerError}
                  </p>
                ) : null}
                {slicerMsg ? (
                  <p role="status" className="text-[11px] text-[var(--sem-pass-text)]">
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
