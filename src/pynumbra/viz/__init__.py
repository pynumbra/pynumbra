# SPDX-License-Identifier: Apache-2.0
"""Optional lightweight visualization helpers (requires ``[viz]`` extra)."""

from __future__ import annotations

from pynumbra.viz.plotting import (
    plot_decision_curve,
    plot_dvh_curves,
    plot_orthogonal_slices,
)
from pynumbra.viz.publication import (
    JOURNAL_PRESETS,
    OKABE_ITO_CYCLE,
    OKABE_ITO_PALETTE,
    FigureFormat,
    JournalPreset,
    JournalPresetName,
    export_publication_figure,
    plot_calibration_publication,
    plot_decision_curve_publication,
    plot_kaplan_meier_publication,
    plot_risk_coverage_publication,
    plot_signal_audit_dotplot,
    plot_slice_montage_publication,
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
    "plot_decision_curve",
    "plot_decision_curve_publication",
    "plot_dvh_curves",
    "plot_kaplan_meier_publication",
    "plot_orthogonal_slices",
    "plot_risk_coverage_publication",
    "plot_signal_audit_dotplot",
    "plot_slice_montage_publication",
]
