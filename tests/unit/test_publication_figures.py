# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import getpass
import importlib
import socket
from pathlib import Path

import numpy as np
import pytest

from pynumbra.analysis.signal_audit import audit_feature_signals
from pynumbra.analysis.uncertainty import calibration_metrics, risk_coverage_curve
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.image import SpatialImage
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import ContractViolationError, InputError, UnsupportedInputError
from pynumbra.evaluation.decision import decision_curve_analysis, survival_decision_curve_analysis
from pynumbra.evaluation.survival import compute_kaplan_meier, evaluate_horizon_survival_calibration
from pynumbra.viz.publication import (
    JOURNAL_PRESETS,
    OKABE_ITO_PALETTE,
    export_publication_figure,
    plot_calibration_publication,
    plot_decision_curve_publication,
    plot_kaplan_meier_publication,
    plot_risk_coverage_publication,
    plot_signal_audit_dotplot,
    plot_slice_montage_publication,
)


def test_presets_and_palette_constants() -> None:
    assert JOURNAL_PRESETS["single_column"].width_mm == 85.0
    assert JOURNAL_PRESETS["double_column"].width_mm == 174.0
    w_in, h_in = JOURNAL_PRESETS["single_column"].figsize_inches
    assert abs(w_in * 25.4 - 85.0) < 1e-9
    assert h_in > 0.0
    assert OKABE_ITO_PALETTE["blue"] == "#0072B2"


def test_all_six_publication_plotters_and_export_hygiene(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(123)
    n = 60
    y = np.array([0, 1] * (n // 2), dtype=np.int64)
    p = np.clip(0.2 + 0.6 * y + rng.normal(0.0, 0.15, size=n), 0.02, 0.98)
    p_recal = np.clip(0.15 + 0.7 * y + rng.normal(0.0, 0.12, size=n), 0.02, 0.98)

    # 1. Binary & survival calibration curves.
    cal = calibration_metrics(p, y, n_bins=5)
    cal_re = calibration_metrics(p_recal, y, n_bins=5)
    fig_cal = plot_calibration_publication(
        cal,
        recalibrated=cal_re,
        output_dir=tmp_path,
        name="cal_bin",
        formats=("svg", "pdf", "png"),
        dpi=300,
    )
    assert len(fig_cal.axes) == 2

    times = np.linspace(1.0, 40.0, n)
    events = y.copy()
    scal = evaluate_horizon_survival_calibration(times, events, p, horizon_time=20.0, n_bins=4)
    fig_scal = plot_calibration_publication(scal, preset="single_column")
    assert len(fig_scal.axes) == 2

    # 2. Kaplan-Meier with small-cell-checked number-at-risk table.
    km_a = compute_kaplan_meier(times[:30], events[:30], time_unit="months")
    km_b = compute_kaplan_meier(times[30:], events[30:], time_unit="months")
    fig_km = plot_kaplan_meier_publication(
        {"Group A": km_a, "Group B": km_b},
        small_cell_k=5,
        output_dir=tmp_path,
        name="km_plot",
        formats=("svg", "png"),
        dpi=600,
    )
    risk_texts = [t.get_text() for t in fig_km.axes[1].texts]
    assert any(txt == "<5" for txt in risk_texts)

    # 3. Binary & survival DCA (distinct schemas).
    dca = decision_curve_analysis(y, p)
    fig_dca = plot_decision_curve_publication(dca, model_label="Model A")
    assert "Prevalence:" in " ".join(t.get_text() for t in fig_dca.axes[0].texts)

    sdca = survival_decision_curve_analysis(times, events, p, horizon_time=20.0)
    fig_sdca = plot_decision_curve_publication(sdca, model_label="Surv Model")
    assert "Horizon:" in " ".join(t.get_text() for t in fig_sdca.axes[0].texts)

    # 4. Risk-coverage selective abstention curve.
    rc = risk_coverage_curve(np.abs(p - 0.5) * 2.0, (p >= 0.5) != y)
    fig_rc = plot_risk_coverage_publication({"Model A": rc, "Model B": rc})
    assert "AURC=" in fig_rc.axes[0].get_legend().get_texts()[0].get_text()

    # 5. Biology-vs-shortcut signal audit dotplot.
    sites = ["SITE_A"] * 30 + ["SITE_B"] * 30
    x_bio = (y + rng.normal(0.0, 0.4, size=n)).reshape(-1, 1)
    x_site = (np.array([0] * 30 + [1] * 30) + rng.normal(0.0, 0.3, size=n)).reshape(-1, 1)
    x_mat = np.hstack([x_bio, x_site])
    ft = FeatureTable(
        modality="clinical",
        sample_ids=tuple(f"CASE_{i:03d}" for i in range(n)),
        patient_ids=tuple(f"PAT_{i:03d}" for i in range(n)),
        feature_names=("bio_feat", "site_feat"),
        values=x_mat,
    )
    sig = audit_feature_signals(ft, y, sites)
    fig_sig = plot_signal_audit_dotplot(sig, top_n=10)
    assert len(fig_sig.axes[0].get_yticklabels()) == 2

    # 6. Clean 3-view orthogonal slice montage.
    vol = rng.normal(0.0, 1.0, size=(10, 16, 16)).astype(np.float32)
    mask_arr = np.zeros((10, 16, 16), dtype=bool)
    mask_arr[3:7, 5:11, 5:11] = True
    dose_arr = np.where(mask_arr, 20.0, 2.0).astype(np.float32)
    inst_arr = np.zeros((10, 16, 16), dtype=np.int32)
    inst_arr[3:5, 5:8, 5:8] = 1
    inst_arr[5:7, 8:11, 8:11] = 2
    affine = np.diag([2.0, 1.5, 1.5, 1.0])
    geom = SpatialGeometry(shape=(10, 16, 16), affine=affine, coordinate_system="LPS")
    img = SpatialImage(array=vol, geometry=geom, intensity_unit="HU")
    mask_img = SpatialImage(array=mask_arr, geometry=geom, intensity_unit="mask")
    dose_img = SpatialImage(array=dose_arr, geometry=geom, intensity_unit="Gy")
    inst_img = SpatialImage(array=inst_arr, geometry=geom, intensity_unit="label")
    fig_m = plot_slice_montage_publication(
        img,
        mask=mask_img,
        dose=dose_img,
        instances=inst_img,
        intensity_unit="HU",
        dose_unit="Gy",
        output_dir=tmp_path,
        name="montage",
        formats=("svg", "pdf", "png"),
        dpi=300,
    )
    assert any("mm" in t.get_text() for ax in fig_m.axes[:3] for t in ax.texts)
    all_orient = {t.get_text() for ax in fig_m.axes[:3] for t in ax.texts}
    assert {"L", "R", "P", "A", "S", "I"}.issubset(all_orient)

    # Verify binary metadata stripping on SVG, PDF, PNG.
    username = getpass.getuser()
    hostname = socket.gethostname()
    svg_text = (tmp_path / "cal_bin.svg").read_text(encoding="utf-8")
    pdf_bytes = (tmp_path / "cal_bin.pdf").read_bytes()
    png_bytes = (tmp_path / "cal_bin.png").read_bytes()
    assert "/Users/" not in svg_text
    assert "/home/" not in svg_text
    assert "<dc:date>" not in svg_text
    assert str(tmp_path) not in svg_text
    if len(username) >= 3:
        assert username not in svg_text
        assert username.encode("utf-8") not in pdf_bytes
        assert username.encode("utf-8") not in png_bytes
    if len(hostname) >= 4:
        assert hostname not in svg_text
        assert hostname.encode("utf-8") not in pdf_bytes
    assert b"/CreationDate" not in pdf_bytes

    # Determinism: exporting SVG twice yields byte-identical output.
    d1 = tmp_path / "det1"
    d2 = tmp_path / "det2"
    export_publication_figure(fig_cal, d1, name="same", formats=("svg",))
    export_publication_figure(fig_cal, d2, name="same", formats=("svg",))
    assert (d1 / "same.svg").read_bytes() == (d2 / "same.svg").read_bytes()


def test_publication_figure_privacy_rejection_and_missing_matplotlib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7])
    dca = decision_curve_analysis(y, p)

    with pytest.raises(ContractViolationError, match="privacy gate"):
        plot_decision_curve_publication(
            dca,
            title="Report from /Users/alice/secret",
            output_dir=tmp_path,
            name="blocked",
        )
    assert not (tmp_path / "blocked.svg").exists()

    with pytest.raises(InputError, match="Unsupported journal preset"):
        plot_decision_curve_publication(dca, preset="poster")
    with pytest.raises(ContractViolationError):
        plot_decision_curve_publication({"missing": True})

    # Additional branch coverage: dict DCA/RC/cal inputs, single KM, RAS montage, export errors.
    fig_dca_dict = plot_decision_curve_publication(dca.to_dict(), model_label="DictModel")
    assert len(fig_dca_dict.axes) == 1
    fig_sdca_dict = plot_decision_curve_publication(
        {
            "thresholds": [0.1, 0.5],
            "net_benefit_model": [0.2, 0.1],
            "net_benefit_all": [0.15, -0.05],
            "net_benefit_none": [0.0, 0.0],
            "horizon_time": 12.0,
            "observed_event_probability": 0.3,
            "censoring_fraction_before_horizon": 0.2,
        }
    )
    assert len(fig_sdca_dict.axes) == 1
    with pytest.raises(ContractViolationError, match="DecisionCurveResult"):
        plot_decision_curve_publication(object())  # type: ignore[arg-type]

    km_single = compute_kaplan_meier([1.0, 2.0, 3.0, 4.0], [1, 0, 1, 1], time_unit="days")
    fig_km_single = plot_kaplan_meier_publication(km_single, small_cell_k=5)
    assert len(fig_km_single.axes) == 2
    with pytest.raises(ContractViolationError):
        plot_kaplan_meier_publication({})
    with pytest.raises(InputError, match="non-negative"):
        plot_kaplan_meier_publication(km_single, small_cell_k=-1)

    rc = risk_coverage_curve([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1])
    assert len(plot_risk_coverage_publication(rc).axes) == 1
    with pytest.raises(ContractViolationError, match="coverages"):
        plot_risk_coverage_publication({"bad": {"x": 1}})

    with pytest.raises(ContractViolationError, match="CalibrationResult"):
        plot_calibration_publication({"bad": 1})
    with pytest.raises(ContractViolationError, match="feature_reports"):
        plot_signal_audit_dotplot({"bad": 1})
    with pytest.raises(InputError, match="no feature_reports"):
        plot_signal_audit_dotplot({"feature_reports": []})

    # Constant volume + RAS geometry + explicit center_kji + scale_bar_mm.
    geom_ras = SpatialGeometry(
        shape=(8, 12, 12), affine=np.diag([1.0, 1.0, 1.0, 1.0]), coordinate_system="RAS"
    )
    img_ras = SpatialImage(
        array=np.ones((8, 12, 12), dtype=np.float32), geometry=geom_ras, intensity_unit="a.u."
    )
    fig_ras = plot_slice_montage_publication(
        img_ras, center_kji=(2, 4, 6), scale_bar_mm=5.0, preset="double_column"
    )
    assert len(fig_ras.axes) >= 3
    # CA-002: drawn scale-bar patch width * spacing matches rendered label mm exactly.
    import re

    for ax_idx, sp_col in ((0, 1.0), (1, 1.0), (2, 1.0)):
        ax_m = fig_ras.axes[ax_idx]
        rect = ax_m.patches[0]
        mm_labels = [t.get_text() for t in ax_m.texts if t.get_text().endswith(" mm")]
        assert len(mm_labels) == 1
        parsed_mm = float(re.match(r"^([0-9.]+)\s+mm$", mm_labels[0]).group(1))  # type: ignore[union-attr]
        assert abs(rect.get_width() * sp_col - parsed_mm) < 1e-6

    # Explicit scale_bar_mm exceeding drawable slice width raises InputError.
    with pytest.raises(InputError, match="exceeds drawable"):
        plot_slice_montage_publication(img_ras, scale_bar_mm=50.0)
    with pytest.raises(InputError, match="finite and positive"):
        plot_slice_montage_publication(img_ras, scale_bar_mm=0.0)

    # Tiny FOV auto-selects sub-mm scale bar whose label still equals drawn width * sp_col.
    geom_tiny = SpatialGeometry(
        shape=(6, 6, 6), affine=np.diag([0.2, 0.2, 0.2, 1.0]), coordinate_system="LPS"
    )
    img_tiny = SpatialImage(
        array=np.linspace(0.0, 1.0, 216, dtype=np.float32).reshape(6, 6, 6),
        geometry=geom_tiny,
        intensity_unit="a.u.",
    )
    fig_tiny = plot_slice_montage_publication(img_tiny)
    tiny_rect = fig_tiny.axes[0].patches[0]
    tiny_lbl = next(t.get_text() for t in fig_tiny.axes[0].texts if t.get_text().endswith(" mm"))
    tiny_mm = float(re.match(r"^([0-9.]+)\s+mm$", tiny_lbl).group(1))  # type: ignore[union-attr]
    assert abs(tiny_rect.get_width() * 0.2 - tiny_mm) < 1e-6

    # CA-003: global dose scaling across all 3 views matches colorbar; NaN/Inf fails loudly.
    dose_diff = np.zeros((8, 12, 12), dtype=np.float32)
    dose_diff[2, :, :] = 10.0  # Axial slice (k=2) max 10 Gy
    dose_diff[5, 4, 6] = 60.0  # Coronal (j=4) and Sagittal (i=6) max 60 Gy
    fig_dose = plot_slice_montage_publication(
        img_ras,
        dose=SpatialImage(array=dose_diff, geometry=geom_ras, intensity_unit="Gy"),
        center_kji=(2, 4, 6),
    )
    dose_clims = [ax_d.images[1].get_clim() for ax_d in fig_dose.axes[:3]]
    assert dose_clims == [(0.0, 60.0), (0.0, 60.0), (0.0, 60.0)]
    dose_nan = dose_diff.copy()
    dose_nan[2, 2, 2] = np.nan
    with pytest.raises(ContractViolationError, match="non-finite"):
        plot_slice_montage_publication(
            img_ras,
            dose=SpatialImage(array=dose_nan, geometry=geom_ras, intensity_unit="Gy"),
            center_kji=(2, 4, 6),
        )

    # CA-010: mismatched time_unit across Kaplan-Meier curves fails loudly.
    km_days = compute_kaplan_meier([1.0, 2.0, 3.0], [1, 0, 1], time_unit="days")
    km_months = compute_kaplan_meier([1.0, 2.0, 3.0], [1, 0, 1], time_unit="months")
    with pytest.raises(ContractViolationError, match="time_unit"):
        plot_kaplan_meier_publication({"A": km_days, "B": km_months})

    with pytest.raises(ContractViolationError, match="SpatialImage"):
        plot_slice_montage_publication(object())  # type: ignore[arg-type]

    # export_publication_figure validation errors.
    with pytest.raises(InputError, match="dpi"):
        export_publication_figure(fig_dca_dict, tmp_path, name="bad_dpi", dpi=10)
    with pytest.raises(InputError, match="at least one"):
        export_publication_figure(fig_dca_dict, tmp_path, name="no_fmt", formats=())
    with pytest.raises(InputError, match="Unsupported figure format"):
        export_publication_figure(fig_dca_dict, tmp_path, name="bad_fmt", formats=("eps",))
    file_target = tmp_path / "file.txt"
    file_target.write_text("hi", encoding="utf-8")
    with pytest.raises(InputError, match="not a directory"):
        export_publication_figure(fig_dca_dict, file_target, name="x")
    export_publication_figure(fig_dca_dict, tmp_path, name="exists_fig", formats=("svg",))
    with pytest.raises(InputError, match="already exists"):
        export_publication_figure(
            fig_dca_dict, tmp_path, name="exists_fig", formats=("svg",), overwrite=False
        )

    # Verify missing matplotlib fails cleanly with UnsupportedInputError.
    real_import = importlib.import_module

    def _block_mpl(name: str, package: str | None = None) -> object:
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("blocked matplotlib")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _block_mpl)
    with pytest.raises(UnsupportedInputError, match="matplotlib"):
        plot_decision_curve_publication(dca)
