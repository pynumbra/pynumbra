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
  ZoomIn,
} from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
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
import { Input } from "@/components/ui/input";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { Select } from "@/components/ui/select";

export interface MprViewProps {
  overview: OverviewPayload;
  status: WorkspaceStatusPayload | null;
  hasImaging: boolean;
  refreshToken?: number;
  onOpenLoadData: () => void;
}

type PlaneName = "axial" | "coronal" | "sagittal";
type MprLayoutMode = "grid" | "stacked" | "single";

const PANE_HEIGHT_CLASS: Record<MprLayoutMode, string> = {
  grid: "h-[20rem] xl:h-[24rem]",
  stacked: "h-[30rem]",
  single: "h-[68vh] min-h-[28rem] max-h-[48rem]",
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

function isAbortError(err: unknown): boolean {
  return (
    (err instanceof DOMException && err.name === "AbortError") ||
    (err instanceof Error && err.name === "AbortError")
  );
}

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
  const [planeLoading, setPlaneLoading] = useState<Record<PlaneName, boolean>>({
    axial: false,
    coronal: false,
    sagittal: false,
  });
  const [planeErrors, setPlaneErrors] = useState<Record<PlaneName, string | null>>({
    axial: null,
    coronal: null,
    sagittal: null,
  });
  const errorMsg = planeErrors.axial ?? planeErrors.coronal ?? planeErrors.sagittal;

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
  const viewportRefs = useRef<Record<PlaneName, HTMLDivElement | null>>({
    axial: null,
    coronal: null,
    sagittal: null,
  });
  const draggingPlaneRef = useRef<PlaneName | null>(null);
  const dragRafRef = useRef<number | null>(null);
  const pendingDragRef = useRef<{ plane: PlaneName; clientX: number; clientY: number } | null>(null);
  const panDragRef = useRef<{
    plane: PlaneName;
    startX: number;
    startY: number;
    originX: number;
    originY: number;
  } | null>(null);

  const toolbarRef = useRef<HTMLDivElement | null>(null);
  const toolbarGroupRefs = useRef<[HTMLDivElement | null, HTMLDivElement | null, HTMLDivElement | null]>([
    null,
    null,
    null,
  ]);
  const [groupDividers, setGroupDividers] = useState<[boolean, boolean]>([false, false]);

  const updateToolbarDividers = useCallback(() => {
    const [g0, g1, g2] = toolbarGroupRefs.current;
    if (!g0 || !g1 || !g2) {
      setGroupDividers((prev) => (prev[0] || prev[1] ? [false, false] : prev));
      return;
    }
    const useOffsets = g0.offsetTop !== 0 || g1.offsetTop !== 0 || g2.offsetTop !== 0;
    const topOf = (el: HTMLDivElement) => (useOffsets ? el.offsetTop : el.getBoundingClientRect().top);
    const t0 = topOf(g0);
    const t1 = topOf(g1);
    const t2 = topOf(g2);
    const next0 = Math.abs(t1 - t0) < 10;
    const next1 = Math.abs(t2 - t1) < 10;
    setGroupDividers((prev) => (prev[0] === next0 && prev[1] === next1 ? prev : [next0, next1]));
  }, []);

  useLayoutEffect(() => {
    updateToolbarDividers();
    const toolbar = toolbarRef.current;
    const [g0, g1, g2] = toolbarGroupRefs.current;
    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      observer = new ResizeObserver(() => {
        updateToolbarDividers();
      });
      if (toolbar) observer.observe(toolbar);
      if (g0) observer.observe(g0);
      if (g1) observer.observe(g1);
      if (g2) observer.observe(g2);
    }
    window.addEventListener("resize", updateToolbarDividers);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", updateToolbarDividers);
    };
  }, [updateToolbarDividers, layoutMode, cases.length, overlayEntries.length]);

  const [curS, curR, curC] = crosshair;

  // Independent per-plane slice fetches with AbortController cleanup so dragging
  // within one plane never refetches that same plane and superseded requests abort.
  useEffect(() => {
    const controller = new AbortController();
    setPlaneLoading((prev) => (prev.axial ? prev : { ...prev, axial: true }));
    setPlaneErrors((prev) => (prev.axial === null ? prev : { ...prev, axial: null }));
    fetchSlice(selectedCaseId, "axial", {
      index: curS,
      overlay: selectedOverlay || "none",
      mask: selectedMask || undefined,
      signal: controller.signal,
    })
      .then((ax) => {
        if (controller.signal.aborted) return;
        setSlices((prev) => ({ ...prev, axial: ax }));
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
        setPlaneLoading((prev) => ({ ...prev, axial: false }));
      })
      .catch((err) => {
        if (controller.signal.aborted || isAbortError(err)) return;
        setPlaneErrors((prev) => ({
          ...prev,
          axial: err instanceof Error ? err.message : "Failed to load axial slice payload.",
        }));
        setPlaneLoading((prev) => ({ ...prev, axial: false }));
      });
    return () => {
      controller.abort();
    };
  }, [selectedCaseId, curS, selectedOverlay, selectedMask]);

  useEffect(() => {
    const controller = new AbortController();
    setPlaneLoading((prev) => (prev.coronal ? prev : { ...prev, coronal: true }));
    setPlaneErrors((prev) => (prev.coronal === null ? prev : { ...prev, coronal: null }));
    fetchSlice(selectedCaseId, "coronal", {
      index: curR,
      overlay: selectedOverlay || "none",
      mask: selectedMask || undefined,
      signal: controller.signal,
    })
      .then((co) => {
        if (controller.signal.aborted) return;
        setSlices((prev) => ({ ...prev, coronal: co }));
        setPlaneLoading((prev) => ({ ...prev, coronal: false }));
      })
      .catch((err) => {
        if (controller.signal.aborted || isAbortError(err)) return;
        setPlaneErrors((prev) => ({
          ...prev,
          coronal: err instanceof Error ? err.message : "Failed to load coronal slice payload.",
        }));
        setPlaneLoading((prev) => ({ ...prev, coronal: false }));
      });
    return () => {
      controller.abort();
    };
  }, [selectedCaseId, curR, selectedOverlay, selectedMask]);

  useEffect(() => {
    const controller = new AbortController();
    setPlaneLoading((prev) => (prev.sagittal ? prev : { ...prev, sagittal: true }));
    setPlaneErrors((prev) => (prev.sagittal === null ? prev : { ...prev, sagittal: null }));
    fetchSlice(selectedCaseId, "sagittal", {
      index: curC,
      overlay: selectedOverlay || "none",
      mask: selectedMask || undefined,
      signal: controller.signal,
    })
      .then((sa) => {
        if (controller.signal.aborted) return;
        setSlices((prev) => ({ ...prev, sagittal: sa }));
        setPlaneLoading((prev) => ({ ...prev, sagittal: false }));
      })
      .catch((err) => {
        if (controller.signal.aborted || isAbortError(err)) return;
        setPlaneErrors((prev) => ({
          ...prev,
          sagittal: err instanceof Error ? err.message : "Failed to load sagittal slice payload.",
        }));
        setPlaneLoading((prev) => ({ ...prev, sagittal: false }));
      });
    return () => {
      controller.abort();
    };
  }, [selectedCaseId, curC, selectedOverlay, selectedMask]);

  // Fetch backend LPS voxel readout for active crosshair
  useEffect(() => {
    const controller = new AbortController();
    setVoxelLoading(true);
    setVoxelError(null);
    setVoxel(null);
    fetchVoxel(selectedCaseId, curS, curR, curC, selectedMask || undefined, controller.signal)
      .then((res) => {
        if (controller.signal.aborted) return;
        setVoxel(res);
        setVoxelLoading(false);
      })
      .catch((err) => {
        if (controller.signal.aborted || isAbortError(err)) return;
        setVoxel(null);
        setVoxelError(err instanceof Error ? err.message : "Failed to load voxel readout.");
        setVoxelLoading(false);
      });
    return () => {
      controller.abort();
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

      setCrosshair((prev) => {
        const [prevS, prevR, prevC] = prev;
        let nextS = prevS;
        let nextR = prevR;
        let nextC = prevC;
        if (plane === "axial") {
          nextR = Math.min(maxR, fullRow);
          nextC = Math.min(maxC, fullCol);
        } else if (plane === "coronal") {
          nextS = Math.min(maxS, fullRow);
          nextC = Math.min(maxC, fullCol);
        } else {
          nextS = Math.min(maxS, fullRow);
          nextR = Math.min(maxR, fullCol);
        }
        if (nextS === prevS && nextR === prevR && nextC === prevC) return prev;
        return [nextS, nextR, nextC];
      });
    },
    [slices],
  );

  const flushPendingDrag = useCallback(() => {
    if (dragRafRef.current !== null) {
      window.cancelAnimationFrame(dragRafRef.current);
      dragRafRef.current = null;
    }
    const pending = pendingDragRef.current;
    pendingDragRef.current = null;
    if (pending) {
      updateCrosshairFromCanvas(pending.plane, pending.clientX, pending.clientY);
    }
  }, [updateCrosshairFromCanvas]);

  const scheduleCrosshairDrag = useCallback(
    (plane: PlaneName, clientX: number, clientY: number) => {
      pendingDragRef.current = { plane, clientX, clientY };
      if (dragRafRef.current !== null) return;
      dragRafRef.current = window.requestAnimationFrame(() => {
        dragRafRef.current = null;
        const pending = pendingDragRef.current;
        pendingDragRef.current = null;
        if (pending) {
          updateCrosshairFromCanvas(pending.plane, pending.clientX, pending.clientY);
        }
      });
    },
    [updateCrosshairFromCanvas],
  );

  useEffect(() => {
    return () => {
      if (dragRafRef.current !== null) {
        window.cancelAnimationFrame(dragRafRef.current);
        dragRafRef.current = null;
      }
      pendingDragRef.current = null;
    };
  }, []);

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

  // Attach native non-passive wheel listeners so e.preventDefault() reliably blocks page scroll.
  useEffect(() => {
    const planes: PlaneName[] =
      layoutMode === "single" ? [maximizedPlane] : ["axial", "coronal", "sagittal"];
    const cleanups: Array<() => void> = [];
    for (const plane of planes) {
      const el = viewportRefs.current[plane];
      if (!el) continue;
      const handleWheel = (e: WheelEvent) => {
        e.preventDefault();
        if (e.deltaY === 0) return;
        const delta = e.deltaY > 0 ? 1 : -1;
        setCrosshair((prev) => {
          const [s, r, c] = prev;
          if (plane === "axial") {
            const nextS = Math.max(0, Math.min(maxS, s + delta));
            return nextS === s ? prev : [nextS, r, c];
          }
          if (plane === "coronal") {
            const nextR = Math.max(0, Math.min(maxR, r + delta));
            return nextR === r ? prev : [s, nextR, c];
          }
          const nextC = Math.max(0, Math.min(maxC, c + delta));
          return nextC === c ? prev : [s, r, nextC];
        });
      };
      el.addEventListener("wheel", handleWheel, { passive: false });
      cleanups.push(() => el.removeEventListener("wheel", handleWheel));
    }
    return () => {
      for (const cleanup of cleanups) cleanup();
    };
  }, [layoutMode, maximizedPlane, maxS, maxR, maxC]);
  const isHu = (activeCase.intensity_unit ?? "").toUpperCase() === "HU";
  const canExportSlicer = status?.can_export_slicer ?? false;
  const activeCaseIdx = Math.max(
    0,
    cases.findIndex((c) => c.case_id === selectedCaseId),
  );
  const formatCaseOption = (c: CaseSummary) => {
    const mods = Object.entries(c.modalities_present ?? {})
      .filter(([, ok]) => ok)
      .map(([k]) => k.toUpperCase());
    const modSuffix = mods.length > 0 ? ` · ${mods.slice(0, 3).join("/")}` : "";
    return `${c.case_id}${modSuffix}`;
  };
  const visiblePlanes: PlaneName[] =
    layoutMode === "single" ? [maximizedPlane] : ["axial", "coronal", "sagittal"];
  const paneHeightClass = PANE_HEIGHT_CLASS[layoutMode];
  const planeGridClass =
    layoutMode === "grid" ? "grid w-full gap-4 xl:grid-cols-3" : "grid w-full gap-4 grid-cols-1";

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
    <div className="space-y-3">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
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
        <p className="hidden text-xs text-[var(--text-secondary)] lg:block">
          Full-width orthogonal planes honoring physical voxel aspect ratio and backend LPS coordinates.
        </p>
      </div>

      {/* Compact Single-Row MPR Toolbar */}
      <div
        ref={toolbarRef}
        data-testid="mpr-toolbar"
        className="relative flex flex-wrap items-center gap-x-2 gap-y-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2 py-1.5"
      >
        {/* Group 1: Case / Overlay */}
        <div
          ref={(el) => {
            toolbarGroupRefs.current[0] = el;
          }}
          data-testid="mpr-toolbar-group-case"
          data-divider-right={groupDividers[0] ? "true" : "false"}
          className={`flex flex-wrap items-center gap-1 ${
            groupDividers[0]
              ? "border-r border-[var(--border-subtle)] pr-2"
              : "pr-[9px]"
          }`}
        >
          {cases.length >= 2 ? (
            <div
              data-testid="mpr-active-case-switcher"
              className="inline-flex items-center gap-1"
            >
              <Button
                size="icon"
                variant="secondary"
                disabled={activeCaseIdx <= 0}
                onClick={() => {
                  const prev = cases[activeCaseIdx - 1];
                  if (prev) onSelectCase(prev.case_id);
                }}
                aria-label="Previous imaging case"
                title="Previous imaging case"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </Button>
              <Select
                aria-label="Select imaging case"
                title={formatCaseOption(activeCase)}
                value={selectedCaseId}
                onChange={(e) => onSelectCase(e.target.value)}
                className="w-[9.5rem] font-mono"
                selectClassName="pl-2 pr-7 text-[11px]"
              >
                {cases.map((c) => (
                  <option key={c.case_id} value={c.case_id} title={formatCaseOption(c)}>
                    {c.case_id}
                  </option>
                ))}
              </Select>
              <Button
                size="icon"
                variant="secondary"
                disabled={activeCaseIdx >= cases.length - 1}
                onClick={() => {
                  const next = cases[activeCaseIdx + 1];
                  if (next) onSelectCase(next.case_id);
                }}
                aria-label="Next imaging case"
                title="Next imaging case"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </Button>
              <Badge
                variant="neutral"
                className="px-1.5 font-mono text-[10px] tabular-nums"
                title={`Active case ${activeCaseIdx + 1} of ${cases.length}`}
              >
                {activeCaseIdx + 1} / {cases.length}
              </Badge>
            </div>
          ) : (
            <Select
              aria-label="Select imaging case"
              title={formatCaseOption(activeCase)}
              value={selectedCaseId}
              onChange={(e) => onSelectCase(e.target.value)}
              className="w-[9.5rem] font-mono"
              selectClassName="pl-2 pr-7 text-[11px]"
            >
              {cases.map((c) => (
                <option key={c.case_id} value={c.case_id}>
                  {c.case_id}
                </option>
              ))}
            </Select>
          )}
          <Select
            aria-label="Scalar overlay map"
            value={selectedOverlay}
            onChange={(e) => setSelectedOverlay(e.target.value)}
            className="w-40"
            selectClassName="pl-2 pr-7 text-[11px]"
          >
            <option value="none">Overlay: None</option>
            {overlayEntries.map(([key, meta]) => (
              <option key={key} value={key}>
                {formatOverlayOptionLabel(key, meta)}
              </option>
            ))}
          </Select>
        </div>

        {/* Group 2: Layout (& inline Single plane picker) */}
        <div
          ref={(el) => {
            toolbarGroupRefs.current[1] = el;
          }}
          data-testid="mpr-toolbar-group-layout"
          data-divider-right={groupDividers[1] ? "true" : "false"}
          className={`flex flex-wrap items-center gap-1 ${
            groupDividers[1]
              ? "border-r border-[var(--border-subtle)] pr-2"
              : "pr-[9px]"
          }`}
        >
          <SegmentedControl<MprLayoutMode>
            ariaLabel="MPR layout mode"
            value={layoutMode}
            onValueChange={handleSetLayoutMode}
            options={[
              {
                value: "grid",
                label: (
                  <>
                    <span>3-Up</span>
                    <span className="hidden 2xl:inline"> Grid</span>
                  </>
                ),
                ariaLabel: "3-Up Grid",
                title: "3-Up Grid layout",
                icon: <LayoutGrid className="h-3 w-3 shrink-0" aria-hidden="true" />,
                testId: "mpr-layout-grid",
              },
              {
                value: "stacked",
                label: "Stacked",
                title: "Stacked full-width layout",
                icon: <Rows3 className="h-3 w-3 shrink-0" aria-hidden="true" />,
                testId: "mpr-layout-stacked",
              },
              {
                value: "single",
                label: "Single",
                title: "Single maximized plane",
                icon: <Square className="h-3 w-3 shrink-0" aria-hidden="true" />,
                testId: "mpr-layout-single",
              },
            ]}
          />
          {layoutMode === "single" ? (
            <SegmentedControl<PlaneName>
              ariaLabel="Active single plane"
              value={maximizedPlane}
              onValueChange={setMaximizedPlane}
              options={(["axial", "coronal", "sagittal"] as PlaneName[]).map((p) => ({
                value: p,
                label: PLANE_META[p].label,
                testId: `mpr-single-plane-${p}`,
              }))}
            />
          ) : null}
        </div>

        {/* Group 3: Crosshairs / Interaction / Zoom / Reset */}
        <div
          ref={(el) => {
            toolbarGroupRefs.current[2] = el;
          }}
          data-testid="mpr-toolbar-group-tools"
          className="flex flex-wrap items-center gap-1"
        >
          <SegmentedControl<"crosshair" | "pan">
            ariaLabel="MPR pointer tool"
            value={interactionMode}
            onValueChange={setInteractionMode}
            options={[
              {
                value: "crosshair",
                label: "Crosshair",
                icon: <Crosshair className="h-3 w-3 shrink-0" aria-hidden="true" />,
                testId: "mpr-tool-crosshair",
              },
              {
                value: "pan",
                label: "Pan",
                icon: <Move className="h-3 w-3 shrink-0" aria-hidden="true" />,
                disabled: zoom <= 1,
                title:
                  zoom <= 1
                    ? "Zoom above 1.0× to enable panning (or hold Shift while dragging when zoomed)"
                    : "Drag to pan zoomed planes (or hold Shift + drag in Crosshair mode)",
                testId: "mpr-tool-pan",
              },
            ]}
          />
          <Button
            type="button"
            variant="secondary"
            size="default"
            data-testid="mpr-toggle-crosshairs"
            aria-pressed={showCrosshairs}
            onClick={() => setShowCrosshairs((v) => !v)}
            title={
              showCrosshairs
                ? "Hide rendered crosshair lines across all 3 planes"
                : "Show rendered crosshair lines across all 3 planes"
            }
            className={
              showCrosshairs
                ? "px-2 border-[var(--accent)] bg-[var(--accent-muted)] text-[var(--accent-text)] hover:bg-[var(--accent-muted)] hover:border-[var(--accent)]"
                : "px-2 text-[var(--text-secondary)]"
            }
          >
            {showCrosshairs ? (
              <Eye className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            ) : (
              <EyeOff className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            )}
            <span className="hidden 2xl:inline">Crosshairs</span>
            <span className="2xl:hidden">Lines</span>
          </Button>
          <label
            title={`Zoom factor: ${zoom.toFixed(1)}×`}
            className="inline-flex h-8 items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 text-[11px] text-[var(--text-secondary)]"
          >
            <ZoomIn className="h-3 w-3 shrink-0 text-[var(--text-muted)]" aria-hidden="true" />
            <span className="sr-only">Zoom</span>
            <input
              type="range"
              aria-label="Zoom factor"
              min={1}
              max={2.5}
              step={0.1}
              value={zoom}
              onChange={(e) => handleZoomChange(Number(e.target.value))}
              className="w-12 cursor-pointer accent-[var(--accent)]"
            />
            <span className="w-7 text-right font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
              {zoom.toFixed(1)}×
            </span>
          </label>
          <Button
            variant="ghost"
            size="default"
            onClick={resetZoomAndPan}
            aria-label="Reset Zoom"
            title="Reset zoom and pan to 100%"
            className="px-2"
          >
            <RotateCcw className="h-3.5 w-3.5 shrink-0" />
            <span className="hidden 2xl:inline">Reset</span>
          </Button>
        </div>
      </div>

      {errorMsg ? (
        <div
          role="alert"
          className="rounded-md border border-[var(--sem-error-border)] bg-[var(--sem-error-bg)] px-3 py-2 text-xs text-[var(--sem-error-text)]"
        >
          {errorMsg}
        </div>
      ) : null}

      {/* Full-Width 3-Plane Canvas Grid */}
      <div
        data-testid="mpr-planes-container"
        data-layout-mode={layoutMode}
        className={planeGridClass}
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
              <CardHeader className="py-2">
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
                  {planeLoading[plane] ? (
                    <Loader2 className="h-3 w-3 animate-spin text-[var(--text-muted)]" />
                  ) : null}
                </div>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-[11px] tabular-nums text-[var(--text-secondary)]">
                    {idx} / {maxIdx}
                    {payload
                      ? ` · ${formatDecimal(payload.physical_width_mm, 0)}×${formatDecimal(payload.physical_height_mm, 0)} mm`
                      : ""}
                  </span>
                  <Button
                    type="button"
                    variant="secondary"
                    size="xs"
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
                  >
                    {isSingle ? (
                      <>
                        <Minimize2 className="h-3 w-3" aria-hidden="true" />
                        <span>Restore</span>
                      </>
                    ) : (
                      <Maximize2 className="h-3 w-3" aria-hidden="true" />
                    )}
                  </Button>
                </div>
              </CardHeader>
              <CardContent className="space-y-2 p-2.5">
                <div
                  ref={(el) => {
                    viewportRefs.current[plane] = el;
                  }}
                  data-testid={`mpr-viewport-${plane}`}
                  style={{ containerType: "size" }}
                  className={`relative flex ${paneHeightClass} w-full items-center justify-center overflow-hidden rounded border border-[var(--border-subtle)] bg-black select-none`}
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
                        scheduleCrosshairDrag(plane, e.clientX, e.clientY);
                      }
                    }}
                    onMouseUp={() => {
                      if (draggingPlaneRef.current === plane) {
                        flushPendingDrag();
                      }
                      draggingPlaneRef.current = null;
                      panDragRef.current = null;
                    }}
                    onMouseLeave={() => {
                      if (draggingPlaneRef.current === plane) {
                        flushPendingDrag();
                      }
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
                    className="flex-1 cursor-pointer accent-[var(--accent)]"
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

      {/* Inspector Controls: Masks / Window-Level / LPS Readout */}
      <Card>
        <CardContent className="grid gap-4 p-3.5 md:grid-cols-3">
          {/* Reference Mask & Layer Visibility */}
          <div className="space-y-2.5">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Masks &amp; Layer Visibility
            </p>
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
            <div className="flex flex-wrap items-center gap-x-3.5 gap-y-1.5 text-xs">
              <label className="inline-flex cursor-pointer items-center gap-1.5 text-[var(--text-secondary)]">
                <input
                  type="checkbox"
                  checked={showRefMask}
                  onChange={(e) => setShowRefMask(e.target.checked)}
                  className="accent-[var(--accent)]"
                />
                <span>GT / SEG</span>
              </label>
              <label className="inline-flex cursor-pointer items-center gap-1.5 text-[var(--text-secondary)]">
                <input
                  type="checkbox"
                  checked={showPredMask}
                  onChange={(e) => setShowPredMask(e.target.checked)}
                  disabled={!activeCase?.has_prediction_mask}
                  className="accent-[var(--accent)]"
                />
                <span>Prediction</span>
              </label>
              <label className="inline-flex cursor-pointer items-center gap-1.5 text-[var(--text-secondary)]">
                <input
                  type="checkbox"
                  checked={showErrorMap}
                  onChange={(e) => setShowErrorMap(e.target.checked)}
                  disabled={!activeCase?.has_error_map}
                  className="accent-[var(--accent)]"
                />
                <span>Error Map</span>
              </label>
            </div>
            <label className="flex items-center gap-2 text-[11px] text-[var(--text-muted)]">
              <span>Opacity</span>
              <input
                type="range"
                aria-label="Overlay opacity"
                min={0}
                max={1}
                step={0.05}
                value={overlayOpacity}
                onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                className="flex-1 cursor-pointer accent-[var(--accent)]"
              />
              <span className="w-8 text-right font-mono tabular-nums text-[var(--text-primary)]">
                {Math.round(overlayOpacity * 100)}%
              </span>
            </label>
          </div>

          {/* Window / Level */}
          <div className="space-y-2.5">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Window / Level
            </p>
            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-1 text-[10px] text-[var(--text-muted)]">
                <span className="block">Level (Center)</span>
                <Input
                  type="number"
                  value={winCenter}
                  onChange={(e) => {
                    const parsed = Number(e.target.value);
                    if (Number.isFinite(parsed)) setWinCenter(parsed);
                  }}
                  className="font-mono tabular-nums"
                />
              </label>
              <label className="space-y-1 text-[10px] text-[var(--text-muted)]">
                <span className="block">Width</span>
                <Input
                  type="number"
                  value={winWidth}
                  min={0.001}
                  onChange={(e) => {
                    const parsed = Number(e.target.value);
                    if (Number.isFinite(parsed)) setWinWidth(Math.max(0.001, parsed));
                  }}
                  className="font-mono tabular-nums"
                />
              </label>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {isHu
                ? HU_PRESETS.map((p) => (
                    <Button
                      key={p.id}
                      type="button"
                      variant="secondary"
                      size="xs"
                      onClick={() => {
                        setWinCenter(p.center);
                        setWinWidth(p.width);
                      }}
                    >
                      {p.label.split(" ")[0]}
                    </Button>
                  ))
                : null}
              <Button
                type="button"
                variant="secondary"
                size="xs"
                onClick={handleAutoWindow}
              >
                Auto
              </Button>
            </div>
          </div>

          {/* LPS Voxel Readout */}
          <div className="space-y-1.5 rounded-md bg-[var(--bg-elevated)]/50 p-2.5 text-[11px] tabular-nums">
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
                    size="default"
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
