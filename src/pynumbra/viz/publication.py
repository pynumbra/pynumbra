# SPDX-License-Identifier: Apache-2.0
"""Journal-ready vector and raster publication figure templates (lazy ``matplotlib``).

Uses headless ``FigureCanvasAgg`` rendering (never requiring interactive GUI
backends or mutating global ``pyplot`` state), journal-width presets
(``single_column`` 85 mm, ``double_column`` 174 mm), the Okabe-Ito
colorblind-safe palette, strict metadata stripping on ``.svg`` / ``.pdf`` /
``.png`` export, and outbound privacy checks on all titles, labels, captions,
and annotations.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from pynumbra.core._privacy import scan_string_for_leaks
from pynumbra.core.identity import validate_identifier
from pynumbra.core.image import SpatialImage
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.evaluation.decision import DecisionCurveResult, SurvivalDecisionCurveResult
from pynumbra.evaluation.survival import KaplanMeierResult
from pynumbra.viz.plotting import (
    _import_matplotlib_headless,  # pyright: ignore[reportPrivateUsage]  # Shared lazy matplotlib loader consolidated in viz.plotting.
    _validate_same_grid,  # pyright: ignore[reportPrivateUsage]  # Shared SpatialImage grid validator in viz.plotting.
)

__all__ = [
    "JOURNAL_PRESETS",
    "OKABE_ITO_CYCLE",
    "OKABE_ITO_PALETTE",
    "FigureFormat",
    "JournalPreset",
    "JournalPresetName",
    "export_publication_figure",
    "plot_calibration_publication",
    "plot_decision_curve_publication",
    "plot_kaplan_meier_publication",
    "plot_risk_coverage_publication",
    "plot_signal_audit_dotplot",
    "plot_slice_montage_publication",
]

JournalPresetName = Literal["single_column", "double_column"]
FigureFormat = Literal["svg", "pdf", "png"]

_MM_PER_INCH = 25.4
_VALID_FIGURE_FORMATS: frozenset[str] = frozenset({"svg", "pdf", "png"})
_DETERMINISTIC_SVG_HASHSALT = "pynumbra-deterministic"

# Okabe-Ito colorblind-safe qualitative palette.
OKABE_ITO_PALETTE: dict[str, str] = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "bluish_green": "#009E73",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "reddish_purple": "#CC79A7",
    "yellow": "#F0E442",
    "black": "#000000",
}

OKABE_ITO_CYCLE: tuple[str, ...] = (
    OKABE_ITO_PALETTE["blue"],
    OKABE_ITO_PALETTE["vermilion"],
    OKABE_ITO_PALETTE["bluish_green"],
    OKABE_ITO_PALETTE["orange"],
    OKABE_ITO_PALETTE["reddish_purple"],
    OKABE_ITO_PALETTE["sky_blue"],
    OKABE_ITO_PALETTE["black"],
)

_SHORTCUT_TIER_COLORS: dict[str, str] = {
    "biological_consistent": OKABE_ITO_PALETTE["bluish_green"],
    "mixed": OKABE_ITO_PALETTE["orange"],
    "shortcut_suspected": OKABE_ITO_PALETTE["vermilion"],
    "insufficient_sites": OKABE_ITO_PALETTE["sky_blue"],
    "weak": OKABE_ITO_PALETTE["black"],
}


@dataclass(frozen=True, slots=True)
class JournalPreset:
    """Physical width, default height, font size, and raster DPI preset.

    Parameters
    ----------
    name : JournalPresetName
        Preset identifier (``"single_column"`` or ``"double_column"``).
    width_mm : float
        Target physical figure width in millimeters.
    default_height_mm : float
        Default physical figure height in millimeters.
    base_fontsize_pt : float
        Base sans-serif font size in typographic points.
    dpi_raster : int
        Default raster export DPI (e.g., ``300`` or ``600``).
    """

    name: JournalPresetName
    width_mm: float
    default_height_mm: float
    base_fontsize_pt: float = 8.0
    dpi_raster: int = 300

    @property
    def figsize_inches(self) -> tuple[float, float]:
        """Return ``(width_in, height_in)`` converted from millimeters."""
        return (self.width_mm / _MM_PER_INCH, self.default_height_mm / _MM_PER_INCH)


JOURNAL_PRESETS: dict[str, JournalPreset] = {
    "single_column": JournalPreset(
        name="single_column",
        width_mm=85.0,
        default_height_mm=68.0,
        base_fontsize_pt=7.5,
        dpi_raster=300,
    ),
    "double_column": JournalPreset(
        name="double_column",
        width_mm=174.0,
        default_height_mm=105.0,
        base_fontsize_pt=8.5,
        dpi_raster=300,
    ),
}


def _resolve_preset(preset: str | JournalPreset) -> JournalPreset:
    if isinstance(preset, JournalPreset):
        return preset
    if preset not in JOURNAL_PRESETS:
        raise InputError(
            f"Unsupported journal preset {preset!r}; expected one of {sorted(JOURNAL_PRESETS)}."
        )
    return JOURNAL_PRESETS[preset]


def _check_privacy_texts(
    texts: Sequence[str | None],
    *,
    privacy_checker: Callable[[Sequence[str]], Any] | None = None,
) -> None:
    clean_texts = [str(t) for t in texts if t is not None and str(t)]
    if not clean_texts:
        return
    if privacy_checker is not None:
        privacy_checker(clean_texts)
        return
    found_codes: set[str] = set()
    for text in clean_texts:
        for match in scan_string_for_leaks(text):
            found_codes.add(match.code)
    if found_codes:
        codes_str = ", ".join(sorted(found_codes))
        raise ContractViolationError(
            f"Publication figure text blocked by privacy gate [{codes_str}]. "
            "Remove host paths, raw DICOM UIDs, ISO dates, contact info, or PHI from labels."
        )


def _extract_figure_texts(fig: Any) -> list[str]:
    texts: list[str] = []
    for txt in getattr(fig, "texts", ()):
        s = txt.get_text()
        if s:
            texts.append(str(s))
    for ax in getattr(fig, "axes", ()):
        for getter in (ax.get_title, ax.get_xlabel, ax.get_ylabel):
            s = getter()
            if s:
                texts.append(str(s))
        for txt in getattr(ax, "texts", ()):
            s = txt.get_text()
            if s:
                texts.append(str(s))
        legend = ax.get_legend()
        if legend is not None:
            ltitle = legend.get_title().get_text()
            if ltitle:
                texts.append(str(ltitle))
            for ltxt in legend.get_texts():
                s = ltxt.get_text()
                if s:
                    texts.append(str(s))
        for label_list in (ax.get_xticklabels(), ax.get_yticklabels()):
            for lbl in label_list:
                s = lbl.get_text()
                if s:
                    texts.append(str(s))
    return texts


def _publication_rc_overrides(preset: JournalPreset) -> dict[str, Any]:
    fs = preset.base_fontsize_pt
    return {
        "font.family": "DejaVu Sans",
        "font.size": fs,
        "axes.titlesize": fs + 0.5,
        "axes.labelsize": fs,
        "xtick.labelsize": max(fs - 1.0, 5.5),
        "ytick.labelsize": max(fs - 1.0, 5.5),
        "legend.fontsize": max(fs - 1.0, 5.5),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.4,
        "svg.hashsalt": _DETERMINISTIC_SVG_HASHSALT,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "path.simplify": False,
    }


def _make_figure(
    preset: JournalPreset,
    *,
    nrows: int = 1,
    ncols: int = 1,
    height_mm: float | None = None,
    gridspec_kw: Mapping[str, Any] | None = None,
) -> tuple[Any, Any, Any, Any]:
    mpl, figure_cls, canvas_cls, patches_mod = _import_matplotlib_headless()
    width_in = preset.width_mm / _MM_PER_INCH
    height_in = (height_mm if height_mm is not None else preset.default_height_mm) / _MM_PER_INCH
    with mpl.rc_context(_publication_rc_overrides(preset)):
        fig = figure_cls(figsize=(width_in, height_in), dpi=preset.dpi_raster)
        canvas_cls(fig)
        axes = fig.subplots(nrows=nrows, ncols=ncols, gridspec_kw=dict(gridspec_kw or {}))
    return mpl, fig, axes, patches_mod


def _backend_metadata(fmt: str) -> dict[str, Any]:
    """Return metadata dictionary that strips timestamps, usernames, and hostnames."""
    if fmt == "pdf":
        return {
            "Creator": "",
            "Producer": "",
            "Title": "",
            "Author": "",
            "Subject": "",
            "Keywords": "",
            "CreationDate": None,
            "ModDate": None,
        }
    if fmt == "svg":
        return {
            "Creator": "",
            "Date": None,
            "Title": "",
            "Description": "",
            "Format": "",
            "Type": "",
        }
    # PNG metadata chunks.
    return {
        "Software": "",
        "Author": "",
        "Title": "",
        "Description": "",
        "Copyright": "",
        "Creation Time": "",
        "Comment": "",
    }


def export_publication_figure(
    fig: Any,
    output_dir: str | Path,
    *,
    name: str,
    formats: Sequence[str] = ("svg", "pdf", "png"),
    dpi: int = 300,
    preset: str | JournalPreset = "single_column",
    privacy_texts: Sequence[str] = (),
    privacy_checker: Callable[[Sequence[str]], Any] | None = None,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Export a Matplotlib figure to stripped, deterministic SVG/PDF/PNG artifacts.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save (rendered via headless Agg canvas).
    output_dir : str | pathlib.Path
        Destination directory.
    name : str
        Pseudonymous filename stem matching ``^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$``.
    formats : Sequence[str], optional
        Output formats subset of ``("svg", "pdf", "png")``.
    dpi : int, optional
        Raster DPI for PNG output (e.g., ``300`` or ``600``). Defaults to ``300``.
    preset : str | JournalPreset, optional
        Preset controlling deterministic SVG/font rc overrides.
    privacy_texts : Sequence[str], optional
        Additional caption/description strings to validate through the privacy gate.
    privacy_checker : Callable[[Sequence[str]], Any] | None, optional
        Optional external privacy checker callback (e.g., wrapping ``audit_export_privacy``).
    overwrite : bool, optional
        Whether to overwrite existing files. Defaults to ``False``.

    Returns
    -------
    dict[str, pathlib.Path]
        Mapping from format name to written output path.
    """
    validate_identifier("name", name)
    if isinstance(dpi, bool) or type(dpi) is not int or dpi < 72:
        raise InputError(f"dpi must be an integer >= 72; got {dpi!r}.")
    norm_formats = tuple(fmt.strip().lower() for fmt in formats)
    if not norm_formats:
        raise InputError("formats must contain at least one of ('svg', 'pdf', 'png').")
    for fmt in norm_formats:
        if fmt not in _VALID_FIGURE_FORMATS:
            raise InputError(
                f"Unsupported figure format {fmt!r}; "
                f"expected one of {sorted(_VALID_FIGURE_FORMATS)}."
            )

    out_dir = Path(output_dir)
    if out_dir.exists() and not out_dir.is_dir():
        raise InputError(f"Figure output path is not a directory: {out_dir}")

    # Privacy-check all caller-supplied strings and all rendered text elements on the figure.
    all_texts = [*list(privacy_texts), *_extract_figure_texts(fig)]
    _check_privacy_texts(all_texts, privacy_checker=privacy_checker)

    # Pre-check destinations before writing any file.
    for fmt in norm_formats:
        dest = out_dir / f"{name}.{fmt}"
        if dest.exists():
            if dest.is_dir():
                raise InputError(f"Figure output destination is a directory: {dest}")
            if not overwrite:
                raise InputError(f"Figure output file already exists (pass overwrite=True): {dest}")

    mpl, _fig_cls, _canvas_cls, _patches = _import_matplotlib_headless()
    resolved = _resolve_preset(preset)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    with mpl.rc_context(_publication_rc_overrides(resolved)):
        for fmt in norm_formats:
            dest = out_dir / f"{name}.{fmt}"
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=out_dir,
                    prefix=f".{name}.",
                    suffix=f".tmp.{fmt}",
                    delete=False,
                ) as handle:
                    tmp_path = Path(handle.name)
                fig.savefig(
                    str(tmp_path),
                    format=fmt,
                    dpi=dpi,
                    bbox_inches="tight",
                    metadata=_backend_metadata(fmt),
                )
                os.replace(tmp_path, dest)
                written[fmt] = dest
            except Exception:
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise
    return written


def _wilson_ci(p: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (p, p)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _unwrap_mapping(obj: Any) -> Mapping[str, Any]:
    if isinstance(obj, Mapping):
        return cast(Mapping[str, Any], obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return cast(Mapping[str, Any], obj.to_dict())
    raise ContractViolationError(
        f"Expected a PyNumbra result dataclass or mapping; got {type(obj).__name__}."
    )


def _extract_calibration_series(
    result: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], bool]:
    payload = _unwrap_mapping(result)
    if "bins" in payload:
        # SurvivalCalibrationResult schema.
        bins = cast(Sequence[Mapping[str, Any]], payload["bins"])
        preds: list[float] = []
        obs: list[float] = []
        cnts: list[int] = []
        for b in bins:
            mp = b.get("mean_predicted_event_probability")
            ko = b.get("km_observed_event_probability")
            n = int(b.get("n_samples", 0))
            if mp is not None and ko is not None and n > 0:
                preds.append(float(mp))
                obs.append(float(ko))
                cnts.append(n)
        return (
            np.asarray(preds, dtype=np.float64),
            np.asarray(obs, dtype=np.float64),
            np.asarray(cnts, dtype=np.int64),
            dict(payload),
            True,
        )
    if "bin_confidences" in payload and "bin_accuracies" in payload and "bin_counts" in payload:
        # Binary CalibrationResult schema.
        confs = cast(Sequence[float | None], payload["bin_confidences"])
        accs = cast(Sequence[float | None], payload["bin_accuracies"])
        counts = cast(Sequence[int], payload["bin_counts"])
        preds = []
        obs = []
        cnts = []
        for c, a, n in zip(confs, accs, counts, strict=False):
            if c is not None and a is not None and int(n) > 0:
                preds.append(float(c))
                obs.append(float(a))
                cnts.append(int(n))
        return (
            np.asarray(preds, dtype=np.float64),
            np.asarray(obs, dtype=np.float64),
            np.asarray(cnts, dtype=np.int64),
            dict(payload),
            False,
        )
    raise ContractViolationError(
        "Calibration object must match CalibrationResult or SurvivalCalibrationResult schema."
    )


def plot_calibration_publication(
    result: Any,
    *,
    recalibrated: Any | None = None,
    title: str | None = None,
    caption: str | None = None,
    preset: str | JournalPreset = "single_column",
    small_cell_k: int = 5,
    privacy_checker: Callable[[Sequence[str]], Any] | None = None,
    output_dir: str | Path | None = None,
    name: str = "calibration",
    formats: Sequence[str] = ("svg", "pdf", "png"),
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Plot a journal-ready binary or survival calibration curve with 95% CIs.

    Accepts live ``CalibrationResult``, ``SurvivalCalibrationResult``, or their
    serialized ``.to_dict()`` mappings. Annotates ``O/E``, ``Slope``, ``CITL``
    (or intercept), and ``ECE`` / ``IPCW Brier``.
    """
    preds, obs, counts, meta, is_survival = _extract_calibration_series(result)
    resolved = _resolve_preset(preset)
    fig_title = title or (
        "Survival Calibration Curve" if is_survival else "Probability Calibration Curve"
    )
    _check_privacy_texts([fig_title, caption], privacy_checker=privacy_checker)

    _mpl, fig, axes, _patches = _make_figure(
        resolved,
        nrows=2,
        ncols=1,
        height_mm=resolved.default_height_mm * 1.15,
        gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.12},
    )
    ax_main, ax_hist = axes

    ax_main.plot(
        [0.0, 1.0], [0.0, 1.0], linestyle="--", color="#666666", linewidth=1.0, label="Ideal"
    )
    if preds.size > 0:
        ci_lo = np.empty_like(obs)
        ci_hi = np.empty_like(obs)
        for i in range(obs.size):
            lo, hi = _wilson_ci(float(obs[i]), int(counts[i]))
            ci_lo[i] = max(0.0, float(obs[i]) - lo)
            ci_hi[i] = max(0.0, hi - float(obs[i]))
        ax_main.errorbar(
            preds,
            obs,
            yerr=np.vstack([ci_lo, ci_hi]),
            fmt="o-",
            color=OKABE_ITO_PALETTE["blue"],
            markersize=4.0,
            capsize=2.0,
            linewidth=1.4,
            label="Original",
        )
        # Mask small-cell histogram bars when small_cell_k > 0.
        bar_heights = [
            0 if (small_cell_k > 0 and 0 < int(c) < small_cell_k) else int(c) for c in counts
        ]
        ax_hist.bar(preds, bar_heights, width=0.06, color=OKABE_ITO_PALETTE["sky_blue"], alpha=0.85)
        for p, c in zip(preds, counts, strict=True):
            if small_cell_k > 0 and 0 < int(c) < small_cell_k:
                ax_hist.text(
                    float(p), 0.1, f"<{small_cell_k}", ha="center", va="bottom", fontsize=5.5
                )

    if recalibrated is not None:
        r_preds, r_obs, _r_cnts, _r_meta, _r_surv = _extract_calibration_series(recalibrated)
        if r_preds.size > 0:
            ax_main.plot(
                r_preds,
                r_obs,
                "s--",
                color=OKABE_ITO_PALETTE["vermilion"],
                markersize=3.5,
                linewidth=1.2,
                label="Recalibrated",
            )

    # Metrics annotation box.
    note_lines: list[str] = []
    if meta.get("oe_ratio") is not None:
        note_lines.append(f"O/E: {float(meta['oe_ratio']):.2f}")
    if meta.get("calibration_slope") is not None:
        note_lines.append(f"Slope: {float(meta['calibration_slope']):.2f}")
    citl_val = meta.get("calibration_in_the_large", meta.get("calibration_intercept"))
    if citl_val is not None:
        note_lines.append(f"CITL: {float(citl_val):+.3f}")
    if is_survival and meta.get("ipcw_brier_score") is not None:
        note_lines.append(f"IPCW Brier: {float(meta['ipcw_brier_score']):.3f}")
    elif not is_survival and meta.get("expected_calibration_error") is not None:
        note_lines.append(f"ECE: {float(meta['expected_calibration_error']):.3f}")
    if note_lines:
        ax_main.text(
            0.04,
            0.96,
            "\n".join(note_lines),
            transform=ax_main.transAxes,
            va="top",
            ha="left",
            fontsize=max(resolved.base_fontsize_pt - 1.2, 5.5),
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "edgecolor": "#cccccc",
                "alpha": 0.9,
            },
        )

    ax_main.set_xlim(-0.02, 1.02)
    ax_main.set_ylim(-0.02, 1.02)
    ax_main.set_ylabel("Observed Event Probability" if is_survival else "Observed Proportion")
    ax_main.set_title(fig_title)
    ax_main.tick_params(labelbottom=False)
    ax_main.grid(True, alpha=0.25)
    ax_main.legend(loc="lower right", frameon=True, framealpha=0.9)

    ax_hist.set_xlim(-0.02, 1.02)
    ax_hist.set_xlabel("Predicted Probability")
    ax_hist.set_ylabel("n")
    ax_hist.grid(True, axis="y", alpha=0.2)

    if output_dir is not None:
        export_publication_figure(
            fig,
            output_dir,
            name=name,
            formats=formats,
            dpi=dpi,
            preset=resolved,
            privacy_texts=(caption,) if caption else (),
            privacy_checker=privacy_checker,
            overwrite=overwrite,
        )
    return fig


def _at_risk_at_time(table: Sequence[Mapping[str, Any]], t: float) -> int:
    # Return n_at_risk just before or at time t from sorted at_risk_table.
    if not table:
        return 0
    for row in table:
        if float(row["time"]) >= t:
            return int(row["n_at_risk"])
    return 0


def plot_kaplan_meier_publication(
    curves: KaplanMeierResult | Mapping[str, KaplanMeierResult],
    *,
    small_cell_k: int = 5,
    title: str | None = None,
    caption: str | None = None,
    preset: str | JournalPreset = "double_column",
    show_ci: bool = True,
    show_censor_ticks: bool = True,
    n_risk_ticks: int = 6,
    privacy_checker: Callable[[Sequence[str]], Any] | None = None,
    output_dir: str | Path | None = None,
    name: str = "kaplan_meier",
    formats: Sequence[str] = ("svg", "pdf", "png"),
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Plot publication Kaplan-Meier curves with small-cell-checked number-at-risk table."""
    if isinstance(curves, KaplanMeierResult):
        curve_map: dict[str, KaplanMeierResult] = {"Cohort": curves}
    elif isinstance(cast(Any, curves), Mapping) and curves:
        curve_map = {str(k): v for k, v in sorted(curves.items())}
        for k, v in curve_map.items():
            if not isinstance(cast(Any, v), KaplanMeierResult):
                raise ContractViolationError(f"Curve {k!r} must be a KaplanMeierResult instance.")
    else:
        raise ContractViolationError(
            "curves must be a KaplanMeierResult or non-empty Mapping[str, KaplanMeierResult]."
        )

    if isinstance(small_cell_k, bool) or type(small_cell_k) is not int or small_cell_k < 0:
        raise InputError(f"small_cell_k must be a non-negative integer; got {small_cell_k!r}.")

    first = next(iter(curve_map.values()))
    units = sorted({c.time_unit for c in curve_map.values()})
    if len(units) > 1:
        raise ContractViolationError(
            f"Kaplan-Meier curves must share the same time_unit; got {units}."
        )
    time_unit = first.time_unit
    fig_title = title or "Kaplan-Meier Survival Curve"
    _check_privacy_texts(
        [fig_title, caption, *curve_map.keys(), time_unit], privacy_checker=privacy_checker
    )

    resolved = _resolve_preset(preset)
    max_t = max(float(np.max(c.times)) for c in curve_map.values())
    if max_t <= 0.0:
        max_t = 1.0
    ticks = np.linspace(0.0, max_t, max(2, int(n_risk_ticks)))

    ratio_table = max(0.75, 0.42 * len(curve_map) + 0.35)
    _mpl, fig, axes, _patches = _make_figure(
        resolved,
        nrows=2,
        ncols=1,
        height_mm=resolved.default_height_mm * 1.15,
        gridspec_kw={"height_ratios": [3.0, ratio_table], "hspace": 0.30},
    )
    ax_km, ax_risk = axes

    for idx, (label, km) in enumerate(curve_map.items()):
        color = OKABE_ITO_CYCLE[idx % len(OKABE_ITO_CYCLE)]
        ax_km.step(km.times, km.survival, where="post", color=color, linewidth=1.6, label=label)
        if show_ci:
            ax_km.fill_between(
                km.times, km.ci_low, km.ci_high, step="post", color=color, alpha=0.18
            )
        if show_censor_ticks and km.censored_times.size > 0:
            ax_km.plot(
                km.censored_times,
                km.censored_survival,
                marker="|",
                linestyle="none",
                color=color,
                markersize=5.5,
                markeredgewidth=1.0,
            )

    ax_km.set_xlim(0.0, max_t * 1.02)
    ax_km.set_ylim(0.0, 1.03)
    ax_km.set_xticks(ticks)
    ax_km.set_xlabel(f"Time ({time_unit})")
    ax_km.set_ylabel("Survival Probability")
    ax_km.set_title(fig_title)
    ax_km.grid(True, alpha=0.25)
    ax_km.legend(loc="best", frameon=True, framealpha=0.9)

    # Aligned small-cell-checked number-at-risk table.
    ax_risk.set_xlim(0.0, max_t * 1.02)
    ax_risk.set_ylim(-0.5, len(curve_map) - 0.5)
    ax_risk.set_yticks(list(range(len(curve_map))))
    ax_risk.set_yticklabels(list(reversed(list(curve_map.keys()))))
    ax_risk.set_xticks(ticks)
    ax_risk.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_risk.tick_params(axis="y", which="both", left=False)
    for spine in ax_risk.spines.values():
        spine.set_visible(False)
    ax_risk.set_title(
        "Number at risk", loc="left", fontsize=max(resolved.base_fontsize_pt - 0.5, 6.0)
    )

    n_groups = len(curve_map)
    for idx, (_label, km) in enumerate(curve_map.items()):
        y_pos = n_groups - 1 - idx
        for t in ticks:
            n_val = _at_risk_at_time(km.at_risk_table, float(t))
            cell_txt = (
                f"<{small_cell_k}"
                if (small_cell_k > 0 and 0 < n_val < small_cell_k)
                else str(n_val)
            )
            ax_risk.text(
                float(t),
                float(y_pos),
                cell_txt,
                ha="center",
                va="center",
                fontsize=max(resolved.base_fontsize_pt - 1.0, 5.5),
            )

    if output_dir is not None:
        export_publication_figure(
            fig,
            output_dir,
            name=name,
            formats=formats,
            dpi=dpi,
            preset=resolved,
            privacy_texts=(caption,) if caption else (),
            privacy_checker=privacy_checker,
            overwrite=overwrite,
        )
    return fig


def plot_decision_curve_publication(
    result: DecisionCurveResult | SurvivalDecisionCurveResult | Mapping[str, Any],
    *,
    model_label: str = "Model",
    title: str | None = None,
    caption: str | None = None,
    preset: str | JournalPreset = "single_column",
    privacy_checker: Callable[[Sequence[str]], Any] | None = None,
    output_dir: str | Path | None = None,
    name: str = "decision_curve",
    formats: Sequence[str] = ("svg", "pdf", "png"),
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Plot Vickers Decision Curve Analysis, distinguishing binary vs. survival schemas."""
    if isinstance(result, SurvivalDecisionCurveResult):
        is_survival = True
        thresholds = np.asarray(result.thresholds, dtype=np.float64)
        nb_model = np.asarray(result.net_benefit_model, dtype=np.float64)
        nb_all = np.asarray(result.net_benefit_all, dtype=np.float64)
        nb_none = np.asarray(result.net_benefit_none, dtype=np.float64)
        meta_note = (
            f"Horizon: {result.horizon_time:.2g}\n"
            f"Event risk: {result.observed_event_probability:.2f}\n"
            f"Censored: {100.0 * result.censoring_fraction_before_horizon:.0f}%"
        )
    elif isinstance(result, DecisionCurveResult):
        is_survival = False
        thresholds = np.asarray(result.thresholds, dtype=np.float64)
        nb_model = np.asarray(result.net_benefit_model, dtype=np.float64)
        nb_all = np.asarray(result.net_benefit_all, dtype=np.float64)
        nb_none = np.asarray(result.net_benefit_none, dtype=np.float64)
        meta_note = f"Prevalence: {result.prevalence:.2f}"
    elif isinstance(cast(Any, result), Mapping):
        res_map = result
        for req in ("thresholds", "net_benefit_model", "net_benefit_all", "net_benefit_none"):
            if req not in res_map:
                raise ContractViolationError(
                    f"Decision curve mapping missing required key {req!r}."
                )
        is_survival = "horizon_time" in res_map
        thresholds = np.asarray(res_map["thresholds"], dtype=np.float64)
        nb_model = np.asarray(res_map["net_benefit_model"], dtype=np.float64)
        nb_all = np.asarray(res_map["net_benefit_all"], dtype=np.float64)
        nb_none = np.asarray(res_map["net_benefit_none"], dtype=np.float64)
        if is_survival:
            cens_frac = float(res_map.get("censoring_fraction_before_horizon", 0.0))
            meta_note = (
                f"Horizon: {float(res_map['horizon_time']):.2g}\n"
                f"Event risk: {float(res_map.get('observed_event_probability', 0.0)):.2f}\n"
                f"Censored: {100.0 * cens_frac:.0f}%"
            )
        else:
            prev = res_map.get("prevalence")
            meta_note = f"Prevalence: {float(prev):.2f}" if prev is not None else ""
    else:
        raise ContractViolationError(
            "result must be DecisionCurveResult, SurvivalDecisionCurveResult, or mapping."
        )

    fig_title = title or (
        "Survival Decision Curve Analysis" if is_survival else "Decision Curve Analysis"
    )
    _check_privacy_texts([fig_title, model_label, caption], privacy_checker=privacy_checker)

    resolved = _resolve_preset(preset)
    _mpl, fig, ax, _patches = _make_figure(resolved)
    ax.plot(thresholds, nb_model, color=OKABE_ITO_PALETTE["blue"], linewidth=1.8, label=model_label)
    ax.plot(
        thresholds,
        nb_all,
        color=OKABE_ITO_PALETTE["vermilion"],
        linestyle="--",
        linewidth=1.2,
        label="Treat All",
    )
    ax.plot(
        thresholds,
        nb_none,
        color=OKABE_ITO_PALETTE["black"],
        linestyle=":",
        linewidth=1.2,
        label="Treat None",
    )
    if meta_note:
        ax.text(
            0.97,
            0.96,
            meta_note,
            transform=ax.transAxes,
            va="top",
            ha="right",
            fontsize=max(resolved.base_fontsize_pt - 1.2, 5.5),
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "#cccccc",
                "alpha": 0.9,
            },
        )
    y_floor = min(-0.05, float(np.min(nb_model)) - 0.03)
    y_ceil = max(0.05, float(np.max(np.concatenate([nb_model, nb_all]))) * 1.15)
    ax.set_ylim(y_floor, y_ceil)
    ax.set_xlabel("Threshold Probability")
    ax.set_ylabel("Net Benefit")
    ax.set_title(fig_title)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    if output_dir is not None:
        export_publication_figure(
            fig,
            output_dir,
            name=name,
            formats=formats,
            dpi=dpi,
            preset=resolved,
            privacy_texts=(caption,) if caption else (),
            privacy_checker=privacy_checker,
            overwrite=overwrite,
        )
    return fig


def plot_risk_coverage_publication(
    result: Any,
    *,
    label: str = "Model",
    title: str | None = None,
    caption: str | None = None,
    preset: str | JournalPreset = "single_column",
    privacy_checker: Callable[[Sequence[str]], Any] | None = None,
    output_dir: str | Path | None = None,
    name: str = "risk_coverage",
    formats: Sequence[str] = ("svg", "pdf", "png"),
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Plot selective-abstention risk-coverage curve(s) with AURC annotation."""
    curves: dict[str, Mapping[str, Any]]
    if isinstance(result, Mapping) and "coverages" not in result:
        raw_curves = cast(Mapping[Any, Any], result)
        curves = {str(k): _unwrap_mapping(v) for k, v in sorted(raw_curves.items())}
    else:
        curves = {label: _unwrap_mapping(result)}

    for name_key, payload in curves.items():
        if "coverages" not in payload or "risks" not in payload or "aurc" not in payload:
            raise ContractViolationError(
                f"Risk-coverage curve {name_key!r} must contain 'coverages', 'risks', and 'aurc'."
            )

    fig_title = title or "Risk-Coverage Curve (Selective Abstention)"
    _check_privacy_texts([fig_title, caption, *curves.keys()], privacy_checker=privacy_checker)

    resolved = _resolve_preset(preset)
    _mpl, fig, ax, _patches = _make_figure(resolved)
    for idx, (curve_label, payload) in enumerate(curves.items()):
        color = OKABE_ITO_CYCLE[idx % len(OKABE_ITO_CYCLE)]
        cov = np.asarray(payload["coverages"], dtype=np.float64)
        risk = np.asarray(payload["risks"], dtype=np.float64)
        aurc = float(payload["aurc"])
        ax.plot(cov, risk, color=color, linewidth=1.6, label=f"{curve_label} (AURC={aurc:.3f})")

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Risk")
    ax.set_title(fig_title)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", frameon=True, framealpha=0.9)

    if output_dir is not None:
        export_publication_figure(
            fig,
            output_dir,
            name=name,
            formats=formats,
            dpi=dpi,
            preset=resolved,
            privacy_texts=(caption,) if caption else (),
            privacy_checker=privacy_checker,
            overwrite=overwrite,
        )
    return fig


def plot_signal_audit_dotplot(
    result: Any,
    *,
    top_n: int = 20,
    title: str | None = None,
    caption: str | None = None,
    preset: str | JournalPreset = "double_column",
    privacy_checker: Callable[[Sequence[str]], Any] | None = None,
    output_dir: str | Path | None = None,
    name: str = "signal_audit",
    formats: Sequence[str] = ("svg", "pdf", "png"),
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Plot biology-vs-shortcut paired dotplot from a ``SignalAuditResult``."""
    payload = _unwrap_mapping(result)
    if "feature_reports" not in payload:
        raise ContractViolationError(
            "Signal audit input must expose 'feature_reports' (SignalAuditResult schema)."
        )
    reports = list(cast(Sequence[Mapping[str, Any]], payload["feature_reports"]))
    if not reports:
        raise InputError("SignalAuditResult contains no feature_reports to plot.")

    selected = reports[: max(1, int(top_n))]
    names = [str(r["feature_name"]) for r in selected]
    fig_title = title or "Biology vs. Shortcut Signal Audit"
    _check_privacy_texts([fig_title, caption, *names], privacy_checker=privacy_checker)

    resolved = _resolve_preset(preset)
    height_mm = max(resolved.default_height_mm, 28.0 + 4.8 * len(selected))
    _mpl, fig, ax, _patches = _make_figure(resolved, height_mm=height_mm)

    y_pos = np.arange(len(selected), dtype=np.float64)[::-1]
    seen_tiers: set[str] = set()
    for y, rec in zip(y_pos, selected, strict=True):
        w_auc = (
            float(rec["within_site_auroc"])
            if rec.get("within_site_auroc") is not None
            else float("nan")
        )
        s_auc = (
            float(rec["conditional_site_separability_auroc"])
            if rec.get("conditional_site_separability_auroc") is not None
            else float("nan")
        )
        tier = str(rec.get("shortcut_tier", "weak"))
        color = _SHORTCUT_TIER_COLORS.get(tier, OKABE_ITO_PALETTE["black"])
        if math.isfinite(w_auc) and math.isfinite(s_auc):
            ax.plot([w_auc, s_auc], [y, y], color="#cccccc", linewidth=1.0, zorder=1)
        if math.isfinite(w_auc):
            lbl = tier.replace("_", " ") if tier not in seen_tiers else None
            seen_tiers.add(tier)
            ax.scatter([w_auc], [y], color=color, marker="o", s=26, zorder=3, label=lbl)
        if math.isfinite(s_auc):
            ax.scatter(
                [s_auc],
                [y],
                facecolors="none",
                edgecolors=OKABE_ITO_PALETTE["black"],
                marker="D",
                s=22,
                linewidths=0.9,
                zorder=3,
            )

    ax.axvline(0.5, color="#888888", linestyle="--", linewidth=0.9, zorder=0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlim(0.35, 1.02)
    ax.set_xlabel("AUROC (filled circle = within-site label, hollow diamond = site separability)")
    ax.set_title(fig_title)
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    if output_dir is not None:
        export_publication_figure(
            fig,
            output_dir,
            name=name,
            formats=formats,
            dpi=dpi,
            preset=resolved,
            privacy_texts=(caption,) if caption else (),
            privacy_checker=privacy_checker,
            overwrite=overwrite,
        )
    return fig


def _axis_orientation_pair(geometry: Any, axis_idx: int) -> tuple[str, str]:
    """Return ``(neg_code, pos_code)`` anatomical orientation letters for an array axis."""
    if geometry.coordinate_system == "LPS":
        pos_codes, neg_codes = ("L", "P", "S"), ("R", "A", "I")
    else:
        pos_codes, neg_codes = ("R", "A", "S"), ("L", "P", "I")
    vec = geometry.direction[:, axis_idx]
    dom = int(np.argmax(np.abs(vec)))
    if vec[dom] >= 0.0:
        return (neg_codes[dom], pos_codes[dom])
    return (pos_codes[dom], neg_codes[dom])


def _choose_scale_bar_mm(width_mm: float) -> float:
    max_bar = width_mm * 0.45
    target = width_mm * 0.22
    candidates = (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0)
    fitting = [c for c in candidates if c <= max_bar]
    if not fitting:
        # Tiny sub-millimeter FOV fallback rounded to 1 significant digit <= 0.45 * width_mm.
        if width_mm <= 0.0:
            return 0.0
        exp = math.floor(math.log10(max_bar))
        return max(10.0 ** (exp - 1), math.floor(max_bar / (10.0**exp)) * (10.0**exp))
    preferred = [c for c in fitting if c <= target]
    return preferred[-1] if preferred else fitting[-1]


def plot_slice_montage_publication(
    image: SpatialImage,
    *,
    mask: SpatialImage | None = None,
    dose: SpatialImage | None = None,
    instances: SpatialImage | None = None,
    center_kji: tuple[int, int, int] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    intensity_unit: str | None = None,
    dose_unit: str = "Gy",
    scale_bar_mm: float | None = None,
    title: str | None = None,
    caption: str | None = None,
    preset: str | JournalPreset = "double_column",
    privacy_checker: Callable[[Sequence[str]], Any] | None = None,
    output_dir: str | Path | None = None,
    name: str = "slice_montage",
    formats: Sequence[str] = ("svg", "pdf", "png"),
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Plot a clean 3-view publication slice montage with zero DICOM header text.

    Includes physical aspect ratios, mm scale bars, anatomical orientation
    letters derived from ``image.geometry``, optional contour/dose/instance
    overlays, and a unit colorbar.
    """
    if not isinstance(cast(Any, image), SpatialImage):
        raise ContractViolationError("image must be a SpatialImage instance.")
    if mask is not None:
        if mask.array.dtype != np.dtype(np.bool_):
            raise ContractViolationError("mask must have boolean dtype.")
        _validate_same_grid(image, mask, "mask")
    if dose is not None:
        _validate_same_grid(image, dose, "dose")
        dose_arr_full = np.asarray(dose.array, dtype=np.float64)
        if not bool(np.all(np.isfinite(dose_arr_full))):
            raise ContractViolationError(
                "dose volume contains non-finite (NaN or Inf) values; clean before plotting."
            )
    else:
        dose_arr_full = None
    if instances is not None:
        _validate_same_grid(image, instances, "instances")

    fig_title = title or "Orthogonal Multi-Planar View"
    _check_privacy_texts(
        [fig_title, caption, intensity_unit, dose_unit], privacy_checker=privacy_checker
    )

    arr = np.asarray(image.array, dtype=np.float64)
    s0, s1, s2 = image.geometry.shape
    sp0, sp1, sp2 = image.geometry.spacing
    if center_kji is None:
        k, j, i = s0 // 2, s1 // 2, s2 // 2
    else:
        k = max(0, min(int(center_kji[0]), s0 - 1))
        j = max(0, min(int(center_kji[1]), s1 - 1))
        i = max(0, min(int(center_kji[2]), s2 - 1))

    lo = float(np.percentile(arr, 1.0)) if vmin is None else float(vmin)
    hi = float(np.percentile(arr, 99.0)) if vmax is None else float(vmax)
    if hi <= lo:
        hi = lo + 1.0

    resolved = _resolve_preset(preset)
    _mpl, fig, axes, patches_mod = _make_figure(
        resolved,
        nrows=1,
        ncols=3,
        height_mm=resolved.default_height_mm * 0.72,
    )

    views = (
        (
            "Axial",
            arr[k, :, :],
            mask.array[k, :, :] if mask else None,
            dose_arr_full[k, :, :] if dose_arr_full is not None else None,
            instances.array[k, :, :] if instances else None,
            sp1,
            sp2,
            1,
            2,
        ),
        (
            "Coronal",
            arr[:, j, :],
            mask.array[:, j, :] if mask else None,
            dose_arr_full[:, j, :] if dose_arr_full is not None else None,
            instances.array[:, j, :] if instances else None,
            sp0,
            sp2,
            0,
            2,
        ),
        (
            "Sagittal",
            arr[:, :, i],
            mask.array[:, :, i] if mask else None,
            dose_arr_full[:, :, i] if dose_arr_full is not None else None,
            instances.array[:, :, i] if instances else None,
            sp0,
            sp1,
            0,
            1,
        ),
    )

    global_dose_max = 0.0
    if dose_arr_full is not None:
        global_dose_max = max(float(np.max(v[3])) for v in views if v[3] is not None)

    colorbar_mappable: Any = None
    colorbar_label = intensity_unit or "Intensity"

    for ax, (v_name, sl, m_sl, d_sl, inst_sl, sp_row, sp_col, row_ax, col_ax) in zip(
        axes, views, strict=True
    ):
        base_im = ax.imshow(
            sl,
            cmap="gray",
            vmin=lo,
            vmax=hi,
            origin="lower",
            aspect=sp_row / sp_col,
        )
        if colorbar_mappable is None:
            colorbar_mappable = base_im

        if d_sl is not None and global_dose_max > 0.0:
            dose_im = ax.imshow(
                np.ma.masked_where(d_sl < 0.1 * global_dose_max, d_sl),
                cmap="viridis",
                alpha=0.45,
                vmin=0.0,
                vmax=global_dose_max,
                origin="lower",
                aspect=sp_row / sp_col,
            )
            colorbar_mappable = dose_im
            colorbar_label = f"Dose ({dose_unit})"

        if m_sl is not None and bool(np.any(m_sl)):
            ax.contour(
                m_sl.astype(np.float32),
                levels=[0.5],
                colors=[OKABE_ITO_PALETTE["bluish_green"]],
                linewidths=1.0,
            )

        if inst_sl is not None:
            unique_ids = [int(v) for v in np.unique(inst_sl) if int(v) > 0]
            for uid in unique_ids:
                color = OKABE_ITO_CYCLE[(uid - 1) % len(OKABE_ITO_CYCLE)]
                ax.contour(
                    (inst_sl == uid).astype(np.float32),
                    levels=[0.5],
                    colors=[color],
                    linewidths=0.9,
                )

        # Orientation letters derived directly from geometry direction cosines.
        row_neg, row_pos = _axis_orientation_pair(image.geometry, row_ax)
        col_neg, col_pos = _axis_orientation_pair(image.geometry, col_ax)
        txt_kw = {
            "color": "white",
            "fontsize": max(resolved.base_fontsize_pt - 1.5, 5.5),
            "fontweight": "bold",
            "bbox": {"facecolor": "black", "alpha": 0.45, "pad": 1.0, "edgecolor": "none"},
        }
        ax.text(0.03, 0.50, col_neg, transform=ax.transAxes, ha="left", va="center", **txt_kw)
        ax.text(0.97, 0.50, col_pos, transform=ax.transAxes, ha="right", va="center", **txt_kw)
        ax.text(0.50, 0.04, row_neg, transform=ax.transAxes, ha="center", va="bottom", **txt_kw)
        ax.text(0.50, 0.96, row_pos, transform=ax.transAxes, ha="center", va="top", **txt_kw)

        # Physical scale bar in mm (label always matches exact drawn patch width).
        fov_col_mm = sl.shape[1] * sp_col
        max_drawable_mm = fov_col_mm * 0.84
        if scale_bar_mm is not None:
            bar_mm = float(scale_bar_mm)
            if not math.isfinite(bar_mm) or bar_mm <= 0.0:
                raise InputError(f"scale_bar_mm must be finite and positive; got {scale_bar_mm!r}.")
            if bar_mm > max_drawable_mm:
                raise InputError(
                    f"scale_bar_mm ({bar_mm:g} mm) exceeds drawable slice width "
                    f"({max_drawable_mm:.2f} mm for FOV {fov_col_mm:.2f} mm)."
                )
        else:
            bar_mm = _choose_scale_bar_mm(fov_col_mm)
        bar_px = bar_mm / sp_col
        x0 = sl.shape[1] * 0.08
        y0 = sl.shape[0] * 0.08
        bar_h = max(0.8, sl.shape[0] * 0.025)
        ax.add_patch(
            patches_mod.Rectangle(
                (x0, y0), bar_px, bar_h, facecolor="white", edgecolor="black", linewidth=0.4
            )
        )
        ax.text(
            x0 + bar_px * 0.5,
            y0 + bar_h * 1.8,
            f"{bar_mm:g} mm",
            color="white",
            ha="center",
            va="bottom",
            fontsize=max(resolved.base_fontsize_pt - 2.0, 5.0),
        )

        ax.set_title(v_name)
        ax.set_xticks([])
        ax.set_yticks([])

    if colorbar_mappable is not None:
        cbar = fig.colorbar(colorbar_mappable, ax=list(axes), fraction=0.025, pad=0.02)
        cbar.set_label(colorbar_label)

    fig.suptitle(fig_title)
    fig.subplots_adjust(top=0.84, right=0.89, wspace=0.08)

    if output_dir is not None:
        export_publication_figure(
            fig,
            output_dir,
            name=name,
            formats=formats,
            dpi=dpi,
            preset=resolved,
            privacy_texts=(caption,) if caption else (),
            privacy_checker=privacy_checker,
            overwrite=overwrite,
        )
    return fig
