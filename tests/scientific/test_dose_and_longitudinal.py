# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from pynumbra import (
    AffineTransform,
    CaseRef,
    LongitudinalSeries,
    SpatialGeometry,
    SpatialImage,
    TimepointRecord,
    build_dose_difference_map,
    compute_displacement_jacobian,
    evaluate_dose_prediction,
    evaluate_longitudinal_change,
    evaluate_registration_qc,
)
from pynumbra.errors import ContractViolationError, GeometryError, InputError


def _lps_geom(shape: tuple[int, int, int] = (4, 8, 8)) -> SpatialGeometry:
    affine = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return SpatialGeometry(shape=shape, affine=affine, coordinate_system="LPS")


def test_dose_prediction_analytical_errors_and_guardrails() -> None:
    geom = _lps_geom()
    ref_arr = np.linspace(10.0, 60.0, int(np.prod(geom.shape)), dtype=np.float32).reshape(
        geom.shape
    )
    ref_dose = SpatialImage(array=ref_arr, geometry=geom, intensity_unit="Gy")
    pred_dose = SpatialImage(array=(ref_arr + 2.0), geometry=geom, intensity_unit="Gy")

    roi_arr = np.zeros(geom.shape, dtype=np.bool_)
    roi_arr[1:3, 2:6, 2:6] = True
    roi_img = SpatialImage(array=roi_arr, geometry=geom, intensity_unit="mask")
    empty_roi = SpatialImage(
        array=np.zeros(geom.shape, dtype=np.bool_), geometry=geom, intensity_unit="mask"
    )

    body_arr = np.zeros(geom.shape, dtype=np.bool_)
    body_arr[1:3, 1:7, 1:7] = True
    body_img = SpatialImage(array=body_arr, geometry=geom, intensity_unit="mask")

    diff_map = build_dose_difference_map(pred_dose, ref_dose)
    assert diff_map.intensity_unit == "Gy"
    assert np.allclose(diff_map.array, 2.0, atol=1e-5)

    res = evaluate_dose_prediction(
        pred_dose,
        ref_dose,
        rois={"ptv": roi_img, "empty": empty_roi},
        body_mask=body_img,
        case_ref=CaseRef(case_id="DOSE-01"),
    )
    assert res.evaluated_region == "body_mask"
    assert res.global_mae_gy == pytest.approx(2.0, abs=1e-5)
    assert res.global_rmse_gy == pytest.approx(2.0, abs=1e-5)
    assert res.global_bias_gy == pytest.approx(2.0, abs=1e-5)
    assert res.dvh_score_gy == pytest.approx(2.0, abs=1e-5)
    assert res.roi_errors["ptv"].dmean_error_gy == pytest.approx(2.0, abs=1e-5)
    assert res.roi_errors["ptv"].d95_error_gy == pytest.approx(2.0, abs=1e-5)
    assert "empty" not in res.roi_errors
    assert any(f.code == "empty_roi_skipped" for f in res.findings)
    assert any(f.code == "deliverability_not_inferred" for f in res.findings)
    assert res.to_dict()["dvh_score_gy"] == pytest.approx(2.0, abs=1e-5)

    neg_dose = SpatialImage(array=(ref_arr - 20.0), geometry=geom, intensity_unit="Gy")
    neg_res = evaluate_dose_prediction(neg_dose, ref_dose)
    assert any(f.code == "negative_predicted_dose" for f in neg_res.findings)
    assert neg_res.dvh_score_gy is None

    # Guardrails
    bad_unit = SpatialImage(array=ref_arr, geometry=geom, intensity_unit="HU")
    with pytest.raises(ContractViolationError, match="intensity_unit='Gy'"):
        evaluate_dose_prediction(bad_unit, ref_dose)
    wrong_shape_dose = SpatialImage(
        array=np.zeros((2, 8, 8), dtype=np.float32),
        geometry=_lps_geom((2, 8, 8)),
        intensity_unit="Gy",
    )
    with pytest.raises(GeometryError, match="shape"):
        evaluate_dose_prediction(wrong_shape_dose, ref_dose)
    with pytest.raises(InputError, match="at least one True"):
        evaluate_dose_prediction(pred_dose, ref_dose, body_mask=empty_roi)


def test_displacement_jacobian_and_registration_qc_analytical() -> None:
    spacing = (2.0, 1.5, 1.0)
    shape = (4, 5, 6)
    kk, jj, ii = np.meshgrid(
        np.arange(shape[0], dtype=np.float64) * spacing[0],
        np.arange(shape[1], dtype=np.float64) * spacing[1],
        np.arange(shape[2], dtype=np.float64) * spacing[2],
        indexing="ij",
    )

    # Constant shift -> det(J) == 1.0 everywhere
    const_disp = np.zeros((3, *shape), dtype=np.float64)
    const_disp[0] = 3.0
    const_disp[1] = -2.0
    det_const = compute_displacement_jacobian(const_disp, spacing)
    assert det_const.flags.writeable is False
    assert np.allclose(det_const, 1.0)

    # Linear scaling u_a = alpha_a * x_a -> det(J) == (1+0.2)*(1-0.1)*(1+0.5) == 1.62
    scale_disp = np.stack([0.2 * kk, -0.1 * jj, 0.5 * ii], axis=0)
    det_scale = compute_displacement_jacobian(scale_disp, spacing)
    assert np.allclose(det_scale, 1.62)

    # Axis inversion u_0 = -2.0 * x_0 -> det(J) == -1.0 -> folding == 1.0
    fold_disp = np.stack([-2.0 * kk, np.zeros_like(jj), np.zeros_like(ii)], axis=0)
    det_fold = compute_displacement_jacobian(fold_disp, spacing)
    assert np.allclose(det_fold, -1.0)

    geom = _lps_geom((4, 8, 8))
    m_a = np.zeros(geom.shape, dtype=np.bool_)
    m_a[1:3, 2:4, 2:4] = True
    img_a = SpatialImage(array=m_a, geometry=geom, intensity_unit="mask")

    qc_ok = evaluate_registration_qc(
        source_timepoint="tp1",
        target_timepoint="tp0",
        source_landmarks_mm=[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        target_landmarks_mm=[[0.0, 1.0, 0.0], [10.0, 0.0, 2.0]],
        aligned_source_masks={"gtv": img_a},
        target_masks={"gtv": img_a},
        displacement_field_mm=scale_disp,
        spacing_mm=spacing,
    )
    assert qc_ok.passed is True
    assert qc_ok.max_tre_mm == pytest.approx(2.0)
    assert qc_ok.roi_dice["gtv"] == pytest.approx(1.0)
    assert qc_ok.folding_voxel_fraction == pytest.approx(0.0)
    assert qc_ok.to_dict()["passed"] is True

    qc_fail = evaluate_registration_qc(
        source_timepoint="tp1",
        target_timepoint="tp0",
        source_landmarks_mm=[[0.0, 0.0, 0.0]],
        target_landmarks_mm=[[3.0, 4.0, 0.0]],
        displacement_field_mm=fold_disp,
        spacing_mm=spacing,
        max_tre_threshold_mm=3.0,
    )
    assert qc_fail.passed is False
    assert qc_fail.max_tre_mm == pytest.approx(5.0)
    assert qc_fail.folding_voxel_fraction == pytest.approx(1.0)
    assert any(f.code == "registration_tre_exceeded" for f in qc_fail.findings)
    assert any(f.code == "registration_jacobian_folding" for f in qc_fail.findings)

    with pytest.raises(ContractViolationError, match="at least one QC signal"):
        evaluate_registration_qc(source_timepoint="tp1", target_timepoint="tp0")


def test_longitudinal_series_and_change_evaluation_analytical() -> None:
    geom = _lps_geom((4, 8, 8))
    ct_base = SpatialImage(
        array=np.zeros(geom.shape, dtype=np.float32), geometry=geom, intensity_unit="HU"
    )
    dose_base = SpatialImage(
        array=np.full(geom.shape, 50.0, dtype=np.float32), geometry=geom, intensity_unit="Gy"
    )
    dose_fu = SpatialImage(
        array=np.full(geom.shape, 55.0, dtype=np.float32), geometry=geom, intensity_unit="Gy"
    )

    bl_arr = np.zeros(geom.shape, dtype=np.bool_)
    bl_arr[1:3, 2:4, 2:4] = True  # 8 voxels = 0.016 cc
    fu_arr = np.zeros(geom.shape, dtype=np.bool_)
    # Shifted +1 row (+1 mm P) and +2 col (+2 mm L) -> disjoint overlap
    fu_arr[1:3, 3:5, 4:6] = True

    bl_mask = SpatialImage(array=bl_arr, geometry=geom, intensity_unit="mask")
    fu_mask = SpatialImage(array=fu_arr, geometry=geom, intensity_unit="mask")

    tp0 = TimepointRecord(
        case=CaseRef(case_id="P001", timepoint="tp0"),
        relative_day=0.0,
        image=ct_base,
        masks={"gtv": bl_mask},
        dose=dose_base,
    )
    tp1_unverified = TimepointRecord(
        case=CaseRef(case_id="P001", timepoint="tp1"),
        relative_day=14.0,
        image=ct_base,
        masks={"gtv": fu_mask},
        dose=dose_fu,
        registration_qc_passed=None,
    )
    series_unverified = LongitudinalSeries(patient_id="P001", timepoints=(tp0, tp1_unverified))
    assert series_unverified.elapsed_days("tp0", "tp1") == pytest.approx(14.0)
    assert series_unverified.summary()["n_timepoints"] == 2

    with pytest.raises(GeometryError, match="registration QC"):
        evaluate_longitudinal_change(series_unverified, require_registration_qc=True)

    warn_report = evaluate_longitudinal_change(series_unverified, require_registration_qc=False)
    assert warn_report.registration_qc_verified is False
    assert any(f.code == "registration_qc_unverified" for f in warn_report.findings)
    rc_raw = warn_report.roi_changes["gtv"]
    assert rc_raw.baseline_volume_cc == pytest.approx(0.016)
    assert rc_raw.followup_volume_cc == pytest.approx(0.016)
    assert rc_raw.volume_delta_cc == pytest.approx(0.0)
    assert rc_raw.centroid_shift_lps_mm == pytest.approx((2.0, 1.0, 0.0))
    assert rc_raw.centroid_shift_norm_mm == pytest.approx(np.sqrt(5.0))
    assert rc_raw.dice_between_timepoints == pytest.approx(0.0)
    assert rc_raw.dmean_delta_gy == pytest.approx(5.0)
    assert warn_report.dose_difference_mae_gy == pytest.approx(5.0)

    # Apply exact rigid correction transform mapping follow-up -> baseline (-2mm L, -1mm P)
    tp1_reg = TimepointRecord(
        case=CaseRef(case_id="P001", timepoint="tp1"),
        relative_day=14.0,
        image=ct_base,
        masks={"gtv": fu_mask},
        dose=dose_fu,
        registration_from_baseline=AffineTransform.translation(-2.0, -1.0, 0.0),
        registration_qc_passed=True,
    )
    series_ok = LongitudinalSeries(patient_id="P001", timepoints=(tp0, tp1_reg))
    ok_report = evaluate_longitudinal_change(series_ok)
    assert ok_report.registration_qc_verified is True
    assert ok_report.roi_changes["gtv"].dice_between_timepoints == pytest.approx(1.0)
    assert ok_report.roi_changes["gtv"].centroid_shift_norm_mm == pytest.approx(0.0)
    assert ok_report.to_dict()["elapsed_days"] == pytest.approx(14.0)

    # Chronological order guardrail
    with pytest.raises(ContractViolationError, match="strictly increasing"):
        LongitudinalSeries(patient_id="P001", timepoints=(tp1_reg, tp0))
    with pytest.raises(ContractViolationError, match="baseline"):
        evaluate_longitudinal_change(series_ok, followup_index=0)


def test_longitudinal_and_dose_contract_guardrails() -> None:
    geom = _lps_geom((4, 8, 8))
    ct_base = SpatialImage(
        array=np.zeros(geom.shape, dtype=np.float32), geometry=geom, intensity_unit="HU"
    )
    dose_bad_unit = SpatialImage(
        array=np.zeros(geom.shape, dtype=np.float32), geometry=geom, intensity_unit="HU"
    )

    with pytest.raises(ContractViolationError, match="timepoint identifier"):
        TimepointRecord(case=CaseRef(case_id="P001"), relative_day=0.0, image=ct_base)
    with pytest.raises(ContractViolationError, match=r">= 0\.0"):
        TimepointRecord(
            case=CaseRef(case_id="P001", timepoint="tp0"), relative_day=-1.0, image=ct_base
        )
    with pytest.raises(ContractViolationError, match="bool dtype"):
        TimepointRecord(
            case=CaseRef(case_id="P001", timepoint="tp0"),
            relative_day=0.0,
            image=ct_base,
            masks={"gtv": ct_base},
        )
    with pytest.raises(ContractViolationError, match="intensity_unit='Gy'"):
        TimepointRecord(
            case=CaseRef(case_id="P001", timepoint="tp0"),
            relative_day=0.0,
            image=ct_base,
            dose=dose_bad_unit,
        )

    tp0 = TimepointRecord(
        case=CaseRef(case_id="P001", timepoint="tp0"), relative_day=0.0, image=ct_base
    )
    tp0_dup = TimepointRecord(
        case=CaseRef(case_id="P001", timepoint="tp0"), relative_day=5.0, image=ct_base
    )
    tp1 = TimepointRecord(
        case=CaseRef(case_id="P001", timepoint="tp1"), relative_day=5.0, image=ct_base
    )

    with pytest.raises(ContractViolationError, match="at least 2"):
        LongitudinalSeries(patient_id="P001", timepoints=(tp0,))
    with pytest.raises(ContractViolationError, match="Duplicate timepoint"):
        LongitudinalSeries(patient_id="P001", timepoints=(tp0, tp0_dup))

    series = LongitudinalSeries(patient_id="P001", timepoints=(tp0, tp1))
    with pytest.raises(InputError, match="Unknown timepoint"):
        series.get_timepoint("missing")
    no_roi_report = evaluate_longitudinal_change(series, require_registration_qc=False)
    assert any(f.code == "no_shared_rois" for f in no_roi_report.findings)

    with pytest.raises(ContractViolationError, match="shape"):
        compute_displacement_jacobian(np.zeros((3, 1, 2, 2)), (1.0, 1.0, 1.0))
    with pytest.raises(ContractViolationError, match="positive floats"):
        compute_displacement_jacobian(np.zeros((3, 2, 2, 2)), (1.0, 0.0, 1.0))

    # Low ROI Dice failure in registration QC
    m1 = np.zeros(geom.shape, dtype=np.bool_)
    m1[1:3, 1:3, 1:3] = True
    m2 = np.zeros(geom.shape, dtype=np.bool_)
    m2[1:3, 5:7, 5:7] = True
    qc_low_dice = evaluate_registration_qc(
        source_timepoint="tp1",
        target_timepoint="tp0",
        aligned_source_masks={"gtv": SpatialImage(array=m1, geometry=geom, intensity_unit="mask")},
        target_masks={"gtv": SpatialImage(array=m2, geometry=geom, intensity_unit="mask")},
        min_roi_dice=0.7,
    )
    assert qc_low_dice.passed is False
    assert any(f.code == "registration_roi_dice_low" for f in qc_low_dice.findings)

    with pytest.raises(InputError, match="must contain only finite"):
        compute_displacement_jacobian(np.full((3, 2, 2, 2), np.nan), (1.0, 1.0, 1.0))
    ras_geom = SpatialGeometry(shape=geom.shape, affine=geom.affine, coordinate_system="RAS")
    ras_dose = SpatialImage(
        array=np.zeros(geom.shape, dtype=np.float32), geometry=ras_geom, intensity_unit="Gy"
    )
    lps_dose = SpatialImage(
        array=np.zeros(geom.shape, dtype=np.float32), geometry=geom, intensity_unit="Gy"
    )
    with pytest.raises(GeometryError, match="coordinate_system"):
        evaluate_dose_prediction(ras_dose, lps_dose)
