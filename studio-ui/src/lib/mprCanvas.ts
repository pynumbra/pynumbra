/**
 * Pure presentation helpers for imperative HTML5 <canvas> rendering of backend
 * 2D slices, colormaps, masks, and error overlays (zero scientific math).
 */

export type ColormapName = "viridis" | "turbo" | "inferno" | "rdbu" | "gray";

const COLOR_STOPS: Record<Exclude<ColormapName, "gray">, Array<[number, number, number]>> = {
  viridis: [
    [68, 1, 84],
    [59, 82, 139],
    [33, 145, 140],
    [94, 201, 98],
    [253, 231, 37],
  ],
  turbo: [
    [48, 18, 59],
    [40, 188, 235],
    [164, 252, 60],
    [251, 126, 33],
    [122, 4, 3],
  ],
  inferno: [
    [0, 0, 4],
    [87, 16, 110],
    [188, 55, 84],
    [249, 142, 9],
    [252, 255, 164],
  ],
  rdbu: [
    [33, 102, 172],
    [146, 197, 222],
    [247, 247, 247],
    [244, 165, 130],
    [178, 24, 43],
  ],
};

export function sampleColormap(name: string | undefined, tRaw: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, Number.isFinite(tRaw) ? tRaw : 0));
  const key = (name ?? "viridis").toLowerCase();
  if (key === "gray") {
    const g = Math.round(t * 255);
    return [g, g, g];
  }
  const stops =
    COLOR_STOPS[key as Exclude<ColormapName, "gray">] ?? COLOR_STOPS.viridis;
  const scaled = t * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const c0 = stops[idx] ?? [0, 0, 0];
  const c1 = stops[idx + 1] ?? c0;
  return [
    Math.round(c0[0] + (c1[0] - c0[0]) * frac),
    Math.round(c0[1] + (c1[1] - c0[1]) * frac),
    Math.round(c0[2] + (c1[2] - c0[2]) * frac),
  ];
}

export function renderScalarMapToCanvas(
  canvas: HTMLCanvasElement,
  grid: number[][],
  options: {
    vmin: number;
    vmax: number;
    colormap?: ColormapName;
    flipVertical?: boolean;
  },
): void {
  const rows = grid.length;
  const cols = rows > 0 ? (grid[0]?.length ?? 0) : 0;
  if (rows === 0 || cols === 0) return;

  canvas.width = cols;
  canvas.height = rows;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const imgData = ctx.createImageData(cols, rows);
  const data = imgData.data;
  const span = options.vmax - options.vmin;
  const invSpan = Math.abs(span) > 1e-12 ? 1 / span : 0;
  const cmap = options.colormap ?? "gray";

  for (let r = 0; r < rows; r++) {
    const srcR = options.flipVertical ? rows - 1 - r : r;
    const row = grid[srcR];
    for (let c = 0; c < cols; c++) {
      const val = row?.[c] ?? 0;
      const t = invSpan === 0 ? 0.5 : (val - options.vmin) * invSpan;
      const [rr, gg, bb] = sampleColormap(cmap, t);
      const off = (r * cols + c) * 4;
      data[off] = rr;
      data[off + 1] = gg;
      data[off + 2] = bb;
      data[off + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

export interface MprPlaneRenderOptions {
  baseImage: number[][];
  windowCenter: number;
  windowWidth: number;
  flipVertical: boolean;
  referenceMask: number[][] | null;
  predictionMask: number[][] | null;
  errorMap: number[][] | null;
  overlayMap: number[][] | null;
  overlayMin: number | null;
  overlayMax: number | null;
  overlayColormap: string;
  showRefMask: boolean;
  showPredMask: boolean;
  showErrorMap: boolean;
  showOverlay: boolean;
  overlayOpacity: number;
  crosshairRow: number;
  crosshairCol: number;
  crosshairColorRow: string;
  crosshairColorCol: string;
}

/**
 * Render an orthogonal slice + optional mask/SEG/RTDOSE/error overlays + crosshairs
 * onto an HTML5 <canvas>. Preserves unevaluated error code ``255`` with a distinct
 * diagonal stripe pattern so unevaluated voxels are never confused with TN (0).
 */
export function renderMprPlaneCanvas(
  canvas: HTMLCanvasElement,
  opts: MprPlaneRenderOptions,
): void {
  const rows = opts.baseImage.length;
  const cols = rows > 0 ? (opts.baseImage[0]?.length ?? 0) : 0;
  if (rows === 0 || cols === 0) return;

  if (canvas.width !== cols) canvas.width = cols;
  if (canvas.height !== rows) canvas.height = rows;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const imgData = ctx.createImageData(cols, rows);
  const data = imgData.data;

  const halfW = Math.max(1e-6, opts.windowWidth / 2);
  const winLo = opts.windowCenter - halfW;
  const invW = 1 / (2 * halfW);
  const alpha = Math.max(0, Math.min(1, opts.overlayOpacity));

  const ovMin = opts.overlayMin ?? 0;
  const ovMax = opts.overlayMax ?? 1;
  const ovSpan = Math.abs(ovMax - ovMin) > 1e-12 ? ovMax - ovMin : 1;
  const isDiverging = opts.overlayColormap.toLowerCase() === "rdbu";
  const absMax = isDiverging ? Math.max(Math.abs(ovMin), Math.abs(ovMax), 1e-6) : 1;

  for (let dr = 0; dr < rows; dr++) {
    const sr = opts.flipVertical ? rows - 1 - dr : dr;
    const baseRow = opts.baseImage[sr];
    const refRow = opts.showRefMask ? opts.referenceMask?.[sr] : undefined;
    const predRow = opts.showPredMask ? opts.predictionMask?.[sr] : undefined;
    const errRow = opts.showErrorMap ? opts.errorMap?.[sr] : undefined;
    const ovRow = opts.showOverlay ? opts.overlayMap?.[sr] : undefined;

    for (let dc = 0; dc < cols; dc++) {
      const raw = baseRow?.[dc] ?? 0;
      const gray = Math.round(Math.max(0, Math.min(1, (raw - winLo) * invW)) * 255);
      let r = gray;
      let g = gray;
      let b = gray;

      // Scalar overlay (RTDOSE, attribution, uncertainty, co-registered MRI)
      if (ovRow) {
        const ovVal = ovRow[dc];
        if (typeof ovVal === "number" && Number.isFinite(ovVal)) {
          const shouldBlend = isDiverging
            ? Math.abs(ovVal) > absMax * 0.05
            : ovVal > ovMin + ovSpan * 0.04;
          if (shouldBlend) {
            const t = isDiverging ? (ovVal + absMax) / (2 * absMax) : (ovVal - ovMin) / ovSpan;
            const [or, og, ob] = sampleColormap(opts.overlayColormap, t);
            r = Math.round(r * (1 - alpha) + or * alpha);
            g = Math.round(g * (1 - alpha) + og * alpha);
            b = Math.round(b * (1 - alpha) + ob * alpha);
          }
        }
      }

      // Error map overlay (explicitly distinguishes 255 = UNEVALUATED with diagonal hatching)
      if (errRow) {
        const code = errRow[dc] ?? 0;
        if (code === 255) {
          const stripe = (dr + dc) % 4 < 2;
          const srC = stripe ? 148 : 71;
          const sgC = stripe ? 163 : 85;
          const sbC = stripe ? 184 : 105;
          r = Math.round(r * 0.45 + srC * 0.55);
          g = Math.round(g * 0.45 + sgC * 0.55);
          b = Math.round(b * 0.45 + sbC * 0.55);
        } else if (code === 1) {
          // True positive (emerald)
          r = Math.round(r * 0.45 + 16 * 0.55);
          g = Math.round(g * 0.45 + 185 * 0.55);
          b = Math.round(b * 0.45 + 129 * 0.55);
        } else if (code === 2) {
          // False positive (amber)
          r = Math.round(r * 0.4 + 245 * 0.6);
          g = Math.round(g * 0.4 + 158 * 0.6);
          b = Math.round(b * 0.4 + 11 * 0.6);
        } else if (code === 3) {
          // False negative (rose/red)
          r = Math.round(r * 0.4 + 239 * 0.6);
          g = Math.round(g * 0.4 + 68 * 0.6);
          b = Math.round(b * 0.4 + 68 * 0.6);
        }
      }

      // Reference GT / SEG mask tint (sky blue)
      if (refRow && (refRow[dc] ?? 0) > 0) {
        r = Math.round(r * 0.65 + 56 * 0.35);
        g = Math.round(g * 0.65 + 189 * 0.35);
        b = Math.round(b * 0.65 + 248 * 0.35);
      }

      // Prediction mask border/tint (emerald)
      if (predRow && (predRow[dc] ?? 0) > 0) {
        const up = opts.predictionMask?.[sr - 1]?.[dc] ?? 0;
        const dn = opts.predictionMask?.[sr + 1]?.[dc] ?? 0;
        const lf = opts.predictionMask?.[sr]?.[dc - 1] ?? 0;
        const rt = opts.predictionMask?.[sr]?.[dc + 1] ?? 0;
        const isEdge = up === 0 || dn === 0 || lf === 0 || rt === 0;
        if (isEdge) {
          r = 52;
          g = 211;
          b = 153;
        } else {
          r = Math.round(r * 0.8 + 52 * 0.2);
          g = Math.round(g * 0.8 + 211 * 0.2);
          b = Math.round(b * 0.8 + 153 * 0.2);
        }
      }

      const off = (dr * cols + dc) * 4;
      data[off] = r;
      data[off + 1] = g;
      data[off + 2] = b;
      data[off + 3] = 255;
    }
  }

  ctx.putImageData(imgData, 0, 0);

  // Draw crisp crosshair lines inside canvas buffer (1px scaled visually)
  const displayRow = opts.flipVertical ? rows - 1 - opts.crosshairRow : opts.crosshairRow;
  const displayCol = opts.crosshairCol;
  ctx.save();
  ctx.globalAlpha = 0.85;
  ctx.lineWidth = 0.75;

  ctx.strokeStyle = opts.crosshairColorRow;
  ctx.beginPath();
  ctx.moveTo(0, displayRow + 0.5);
  ctx.lineTo(cols, displayRow + 0.5);
  ctx.stroke();

  ctx.strokeStyle = opts.crosshairColorCol;
  ctx.beginPath();
  ctx.moveTo(displayCol + 0.5, 0);
  ctx.lineTo(displayCol + 0.5, rows);
  ctx.stroke();
  ctx.restore();
}

export function formatErrorCodeLabel(code: number | null | undefined): string {
  if (code == null) return "—";
  if (code === 0) return "0 (TN / bg)";
  if (code === 1) return "1 (TP)";
  if (code === 2) return "2 (FP)";
  if (code === 3) return "3 (FN)";
  if (code === 255) return "255 (UNEVALUATED)";
  return String(code);
}
