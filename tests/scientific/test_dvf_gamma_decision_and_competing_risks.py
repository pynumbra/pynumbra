# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from pynumbra.core import SpatialGeometry, SpatialImage, warp_image_dvf
from pynumbra.errors import ContractViolationError, GeometryError, InputError
from pynumbra.evaluation import (
    compute_gamma_index,
    compute_inter_rater_agreement,
    decision_curve_analysis,
    evaluate_competing_risks,
    evaluate_segmentation,
)


def test_warp_image_dvf_pull_mapping_mask_guardrail_and_folding() -> None:
    geom = SpatialGeometry(shape=(4, 6, 6), affine=np.diag([2.0, 1.0, 1.0, 1.0]))
    arr = np.zeros((4, 6, 6), dtype=np.float32)
    arr[1:3, 2:4, 2:4] = 10.0
    img = SpatialImage(array=arr, geometry=geom, intensity_unit="Gy")

    # Pull-map offset -1.0 mm along col (axis 2, spacing 1.0 mm) shifts feature to +1 col
    disp = np.zeros((3, 4, 6, 6), dtype=np.float64)
    disp[2] = -1.0
    warped = warp_image_dvf(img, disp)
    assert float(warped.array[1, 2, 3]) == pytest.approx(10.0)
    assert float(warped.array[1, 2, 2]) == pytest.approx(0.0)
    assert warped.lineage[-1].name == "spatial.warp_dvf"

    mask = SpatialImage(array=(arr > 5.0), geometry=geom, intensity_unit="mask")
    warped_mask = warp_image_dvf(mask, disp)
    assert warped_mask.array.dtype == np.dtype(np.bool_)
    assert bool(warped_mask.array[1, 2, 3]) is True

    with pytest.raises(ContractViolationError, match="nearest"):
        warp_image_dvf(mask, disp, interpolation="linear")

    # Folded DVF (du_z/dz = -2.0 -> det J = -1.0 <= 0) must be rejected
    kk = np.arange(4, dtype=np.float64)[:, None, None] * 2.0
    disp_fold = np.zeros((3, 4, 6, 6), dtype=np.float64)
    disp_fold[0] = -2.0 * kk
    with pytest.raises(GeometryError, match="Jacobian folding"):
        warp_image_dvf(img, disp_fold)
    # Opting out of folding check + explicit fill_value works cleanly
    unrestricted = warp_image_dvf(img, disp_fold, require_non_folding=False, fill_value=-1.0)
    assert unrestricted.lineage[-1].name == "spatial.warp_dvf"
    with pytest.raises(GeometryError, match="shape"):
        warp_image_dvf(img, np.zeros((3, 2, 2, 2), dtype=np.float64))
    bad_disp = disp.copy()
    bad_disp[0, 0, 0, 0] = np.nan
    with pytest.raises(InputError, match="finite"):
        warp_image_dvf(img, bad_disp)


def test_compute_gamma_index_analytical_and_map() -> None:
    geom = SpatialGeometry(shape=(6, 10, 10), affine=np.diag([2.0, 2.0, 2.0, 1.0]))
    ref_arr = np.zeros((6, 10, 10), dtype=np.float32)
    ref_arr[1:5, 2:8, 2:6] = 60.0
    ref = SpatialImage(array=ref_arr, geometry=geom, intensity_unit="Gy")

    exact = compute_gamma_index(ref, ref, dd_pct=3.0, dta_mm=3.0, return_map=True)
    assert exact.pass_rate == pytest.approx(1.0)
    assert exact.mean_gamma == pytest.approx(0.0)
    assert exact.gamma_map is not None
    assert exact.gamma_map.intensity_unit == "gamma"
    assert any(f.code == "deliverability_not_inferred" for f in exact.findings)

    # Shift predicted dose by 1 voxel (2.0 mm): passes 3%/3mm, fails 1%/1mm
    pred_arr = np.roll(ref_arr, shift=1, axis=2)
    pred_arr[:, :, 0] = 0.0
    pred = SpatialImage(array=pred_arr, geometry=geom, intensity_unit="Gy")

    g_33 = compute_gamma_index(pred, ref, dd_pct=3.0, dta_mm=3.0)
    g_11 = compute_gamma_index(pred, ref, dd_pct=1.0, dta_mm=1.0)
    g_local = compute_gamma_index(pred, ref, dd_pct=3.0, dta_mm=3.0, local_normalization=True)
    assert g_33.pass_rate == pytest.approx(1.0)
    assert g_11.pass_rate < 1.0
    assert g_local.local_normalization is True
    assert g_11.to_dict()["dta_mm"] == 1.0

    with pytest.raises(ContractViolationError, match="dd_pct"):
        compute_gamma_index(pred, ref, dd_pct=0.0)
    with pytest.raises(ContractViolationError, match="dose_threshold_pct"):
        compute_gamma_index(pred, ref, dose_threshold_pct=100.0)
    with pytest.raises(ContractViolationError, match="search_radius_factor"):
        compute_gamma_index(pred, ref, search_radius_factor=0.5)

    # Zero dose edge case
    zero = SpatialImage(
        array=np.zeros((6, 10, 10), dtype=np.float32), geometry=geom, intensity_unit="Gy"
    )
    g_zero = compute_gamma_index(zero, zero)
    assert g_zero.pass_rate == 0.0
    assert any(f.code == "zero_reference_dose" for f in g_zero.findings)


def test_added_path_length_analytical_and_empty_cases() -> None:
    # 1 slice, 3x4 box at spacing (2.0, 1.5, 1.0) -> perimeter = 2*(3*1.5 + 4*1.0) = 17.0 mm
    ref = np.zeros((3, 6, 8), dtype=bool)
    ref[1, 1:4, 2:6] = True
    sp = (2.0, 1.5, 1.0)

    identical = evaluate_segmentation(ref, ref, spacing_mm=sp, tolerance_mm=1.0)
    assert identical.added_path_length_mm == pytest.approx(0.0)

    empty = np.zeros_like(ref)
    pred_empty = evaluate_segmentation(empty, ref, spacing_mm=sp, tolerance_mm=1.0)
    assert pred_empty.added_path_length_mm == pytest.approx(17.0)

    # Shift box by 5 cols (5.0 mm > tolerance 1.0 mm) so all exposed ref edges on the trailing
    # side exceed tolerance, yielding positive APL
    shifted = np.zeros_like(ref)
    shifted[1, 1:4, 4:8] = True
    m_shift = evaluate_segmentation(shifted, ref, spacing_mm=sp, tolerance_mm=1.0)
    assert m_shift.added_path_length_mm > 0.0


def test_decision_curve_analysis_analytical_net_benefit() -> None:
    # 4 patients: y=[1, 1, 0, 0], p=[0.8, 0.6, 0.4, 0.1]
    # At threshold pt = 0.5 (odds = 1.0): pred_pos=[1,1,0,0] -> TP=2, FP=0 -> NB = 2/4 - 0 = 0.5
    # Treat-all at pt=0.5: prev - (1-prev)*1 = 0.5 - 0.5 = 0.0
    y = np.array([1, 1, 0, 0])
    p = np.array([0.8, 0.6, 0.4, 0.1])
    res = decision_curve_analysis(y, p, thresholds=[0.5])
    assert res.net_benefit_model[0] == pytest.approx(0.5)
    assert res.net_benefit_all[0] == pytest.approx(0.0)
    assert res.net_benefit_none[0] == pytest.approx(0.0)
    assert res.net_interventions_avoided_per_100[0] == pytest.approx(50.0)
    assert res.to_dict()["n_samples"] == 4

    # Always-predict-1 miscalibrated probabilities at pt=0.8 (odds=4.0) give negative NB
    res_bad = decision_curve_analysis(y, np.array([0.9, 0.9, 0.9, 0.9]), thresholds=[0.8])
    assert res_bad.net_benefit_model[0] < 0.0
    assert any(f.code == "negative_net_benefit_thresholds" for f in res_bad.findings)

    with pytest.raises(ContractViolationError, match="strictly within"):
        decision_curve_analysis(y, p, thresholds=[0.0, 0.5])
    with pytest.raises(InputError, match="within"):
        decision_curve_analysis(y, [1.2, 0.5, 0.4, 0.1])
    # Default thresholds and boolean y_true + additional input validations
    res_def = decision_curve_analysis(y.astype(bool), p)
    assert len(res_def.thresholds) == 19
    with pytest.raises(InputError, match="equal length"):
        decision_curve_analysis([1, 0], [0.5])
    with pytest.raises(ContractViolationError, match="not booleans"):
        decision_curve_analysis(y, [True, False, True, False])
    with pytest.raises(InputError, match="binary"):
        decision_curve_analysis([0, 2, 1, 0], p)
    with pytest.raises(ContractViolationError, match="non-empty 1D"):
        decision_curve_analysis(y, p, thresholds=[])


def test_competing_risks_aalen_johansen_exact() -> None:
    # 4 patients: t=[1, 2, 3, 4], event_types=[2, 1, 0, 1]
    # t=1: S_overall 1->0.75, CIF=0; t=2: CIF+=0.75*(1/3)=0.25, S_overall=0.50
    # t=4: CIF+=0.50*(1/1)=0.75 vs naive(1-KM)=1.0
    times = [1.0, 2.0, 3.0, 4.0]
    etypes = [2, 1, 0, 1]
    res = evaluate_competing_risks(
        times, etypes, target_event=1, risk_scores=[0.1, 0.9, 0.3, 0.7], horizons=[2.0, 5.0]
    )
    assert res.n_target_events == 2
    assert res.n_competing_events == 1
    assert res.n_censored == 1
    assert res.aalen_johansen_cif[-1] == pytest.approx(0.75)
    assert res.naive_one_minus_km[-1] == pytest.approx(1.0)
    assert res.cif_by_horizon[2.0] == pytest.approx(0.25)
    assert res.cif_by_horizon[5.0] == pytest.approx(0.75)
    assert res.cause_specific_c_index == pytest.approx(1.0)
    assert any(f.code == "naive_km_competing_risk_upward_bias" for f in res.findings)
    assert res.to_dict()["target_event"] == 1

    with pytest.raises(InputError, match="equal length"):
        evaluate_competing_risks([1.0], [1, 2])
    with pytest.raises(ContractViolationError, match="target_event"):
        evaluate_competing_risks(times, etypes, target_event=0)
    with pytest.raises(InputError, match="non-negative"):
        evaluate_competing_risks([-1.0, 2.0, 3.0, 4.0], etypes)
    with pytest.raises(InputError, match="non-negative integers"):
        evaluate_competing_risks(times, [0.5, 1.0, 0.0, 1.0])
    with pytest.raises(ContractViolationError, match="risk_scores"):
        evaluate_competing_risks(times, etypes, risk_scores=[0.1, 0.2])
    with pytest.raises(ContractViolationError, match="horizon"):
        evaluate_competing_risks(times, etypes, horizons=[-1.0])


def test_inter_rater_cohen_kappa_and_bootstrap() -> None:
    # Hand-derived 2x2 table: a=[0,0,1,1], b=[0,1,0,1] -> po=0.5, pe=0.5 -> kappa=0.0
    res_zero = compute_inter_rater_agreement([0, 0, 1, 1], [0, 1, 0, 1], weighting="none")
    assert res_zero.kappa == pytest.approx(0.0)

    # Ordinal ratings [0, 1, 2, 2] vs [0, 1, 1, 2]: quadratic kappa > linear kappa
    r_a = [0, 1, 2, 2, 0, 2]
    r_b = [0, 1, 1, 2, 0, 2]
    pids = ["P1", "P1", "P2", "P2", "P3", "P3"]
    lin = compute_inter_rater_agreement(r_a, r_b, weighting="linear", categories=[0, 1, 2])
    quad = compute_inter_rater_agreement(
        r_a,
        r_b,
        weighting="quadratic",
        categories=[0, 1, 2],
        patient_ids=pids,
        n_bootstrap=50,
        seed=7,
    )
    assert 0.0 < lin.kappa < quad.kappa < 1.0
    assert quad.n_patients == 3
    assert quad.ci_low is not None
    assert quad.ci_high is not None
    assert quad.ci_low <= quad.kappa <= quad.ci_high
    assert quad.to_dict()["weighting"] == "quadratic"

    single = compute_inter_rater_agreement(["yes", "yes"], ["yes", "yes"], n_bootstrap=10)
    assert single.kappa == pytest.approx(1.0)
    with pytest.raises(InputError, match="equal length"):
        compute_inter_rater_agreement([0], [0, 1])
    with pytest.raises(ContractViolationError, match="weighting"):
        compute_inter_rater_agreement([0, 1], [0, 1], weighting="cubic")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="categories"):
        compute_inter_rater_agreement([0, 1], [0, 2], categories=[0, 1])
    with pytest.raises(InputError, match="patient_ids"):
        compute_inter_rater_agreement([0, 1], [0, 1], patient_ids=["P1"])
