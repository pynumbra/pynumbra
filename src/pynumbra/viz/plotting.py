# SPDX-License-Identifier: Apache-2.0
"""Lazy Matplotlib visualization helpers for 3D volumes, DVHs, and decision curves.

``matplotlib`` is imported lazily inside plotting functions only, keeping core
PyNumbra free of GUI/plotting dependencies.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np

from pynumbra.core.dvh import DVHResult
from pynumbra.core.image import SpatialImage
from pynumbra.errors import ContractViolationError, GeometryError, UnsupportedInputError
from pynumbra.evaluation.decision import DecisionCurveResult

__all__ = [
    "plot_decision_curve",
    "plot_dvh_curves",
    "plot_orthogonal_slices",
]


def _import_pyplot() -> Any:
    try:
        return importlib.import_module("matplotlib.pyplot")
    except ImportError as exc:
        raise UnsupportedInputError(
            "Visualization helpers require the optional 'viz' extra (matplotlib). "
            'Install it with `uv sync --extra viz` or `pip install "pynumbra[viz]"`.'
        ) from exc


def _import_matplotlib_headless() -> tuple[Any, Any, Any, Any]:  # pyright: ignore[reportUnusedFunction]  # Shared internally with pynumbra.viz.publication to keep lazy matplotlib imports consolidated.
    """Lazily import ``matplotlib``, ``Figure``, ``FigureCanvasAgg``, and ``patches``."""
    try:
        mpl = importlib.import_module("matplotlib")
        mpl_fig = importlib.import_module("matplotlib.figure")
        mpl_agg = importlib.import_module("matplotlib.backends.backend_agg")
        mpl_patches = importlib.import_module("matplotlib.patches")
        return mpl, mpl_fig.Figure, mpl_agg.FigureCanvasAgg, mpl_patches
    except ImportError as exc:
        raise UnsupportedInputError(
            "Publication figure helpers require the optional 'viz' extra (matplotlib). "
            'Install it with `uv sync --extra viz` or `pip install "pynumbra[viz]"`.'
        ) from exc


def _validate_same_grid(base: SpatialImage, overlay: SpatialImage, label: str) -> None:
    if overlay.geometry.shape != base.geometry.shape:
        raise GeometryError(
            f"{label} shape {overlay.geometry.shape} does not match image {base.geometry.shape}."
        )
    if not np.allclose(overlay.geometry.affine, base.geometry.affine, atol=1e-4, rtol=0.0):
        raise GeometryError(f"{label} affine does not match base image geometry within 1e-4 mm.")


def plot_orthogonal_slices(
    image: SpatialImage,
    *,
    center_kji: tuple[int, int, int] | None = None,
    mask: SpatialImage | None = None,
    dose: SpatialImage | None = None,
    overlay: SpatialImage | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Any:
    """Plot synchronized axial, coronal, and sagittal views with optional overlays.

    Returns the created ``matplotlib.figure.Figure`` object.
    """
    if not isinstance(cast(Any, image), SpatialImage):
        raise ContractViolationError("image must be a SpatialImage instance.")
    if mask is not None:
        if mask.array.dtype != np.dtype(np.bool_):
            raise ContractViolationError("mask must have boolean dtype.")
        _validate_same_grid(image, mask, "mask")
    if dose is not None:
        _validate_same_grid(image, dose, "dose")
    if overlay is not None:
        _validate_same_grid(image, overlay, "overlay")

    plt = _import_pyplot()
    arr = np.asarray(image.array, dtype=np.float64)
    s0, s1, s2 = image.geometry.shape
    if center_kji is None:
        k, j, i = s0 // 2, s1 // 2, s2 // 2
    else:
        k, j, i = (
            max(0, min(int(center_kji[0]), s0 - 1)),
            max(0, min(int(center_kji[1]), s1 - 1)),
            max(0, min(int(center_kji[2]), s2 - 1)),
        )

    lo = float(np.percentile(arr, 1.0)) if vmin is None else float(vmin)
    hi = float(np.percentile(arr, 99.0)) if vmax is None else float(vmax)

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0))
    views = [
        (
            "Axial (row x col)",
            arr[k, :, :],
            mask.array[k, :, :] if mask else None,
            dose.array[k, :, :] if dose else None,
            overlay.array[k, :, :] if overlay else None,
        ),
        (
            "Coronal (slice x col)",
            arr[:, j, :],
            mask.array[:, j, :] if mask else None,
            dose.array[:, j, :] if dose else None,
            overlay.array[:, j, :] if overlay else None,
        ),
        (
            "Sagittal (slice x row)",
            arr[:, :, i],
            mask.array[:, :, i] if mask else None,
            dose.array[:, :, i] if dose else None,
            overlay.array[:, :, i] if overlay else None,
        ),
    ]

    for ax, (v_title, sl, m_sl, d_sl, o_sl) in zip(axes, views, strict=True):
        ax.imshow(sl, cmap="gray", vmin=lo, vmax=hi, origin="lower")
        if d_sl is not None and np.max(d_sl) > 0:
            ax.imshow(
                np.ma.masked_where(d_sl < 0.1 * np.max(d_sl), d_sl),
                cmap="jet",
                alpha=0.35,
                origin="lower",
            )
        if o_sl is not None:
            ax.imshow(o_sl, cmap="inferno", alpha=0.45, origin="lower")
        if m_sl is not None and np.any(m_sl):
            ax.contour(m_sl.astype(np.float32), levels=[0.5], colors=["#00ff88"], linewidths=1.2)
        ax.set_title(v_title)
        ax.axis("off")

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(Path(save_path), bbox_inches="tight")
    return fig


def plot_dvh_curves(
    dvhs: Mapping[str, DVHResult],
    *,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Any:
    """Plot cumulative Dose-Volume Histogram curves (Dose Gy vs. Volume %)."""
    if not dvhs:
        raise ContractViolationError("dvhs mapping must contain at least one DVHResult.")
    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for name, dvh in sorted(dvhs.items()):
        ax.plot(dvh.dose_bins_gy, dvh.volume_fraction * 100.0, label=name, linewidth=1.8)
    ax.set_xlabel("Dose (Gy)")
    ax.set_ylabel("Volume (%)")
    ax.set_ylim(0.0, 102.0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title(title or "Cumulative Dose-Volume Histogram")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(Path(save_path), bbox_inches="tight")
    return fig


def plot_decision_curve(
    result: DecisionCurveResult,
    *,
    model_label: str = "Model",
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Any:
    """Plot Decision Curve Analysis (Net Benefit vs. threshold probability)."""
    if not isinstance(cast(Any, result), DecisionCurveResult):
        raise ContractViolationError("result must be a DecisionCurveResult instance.")
    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(result.thresholds, result.net_benefit_model, label=model_label, linewidth=2.0)
    ax.plot(result.thresholds, result.net_benefit_all, linestyle="--", label="Treat All")
    ax.plot(result.thresholds, result.net_benefit_none, linestyle=":", label="Treat None")
    ax.set_xlabel("Decision Threshold Probability")
    ax.set_ylabel("Net Benefit")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title(title or "Decision Curve Analysis")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(Path(save_path), bbox_inches="tight")
    return fig
