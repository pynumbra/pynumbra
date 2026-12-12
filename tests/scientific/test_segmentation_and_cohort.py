# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from pynumbra.core import CaseRef, SpatialGeometry, SpatialImage
from pynumbra.errors import ContractViolationError, GeometryError, InputError
from pynumbra.evaluation import (
    CaseMetricRecord,
    aggregate_cohort_metrics,
    build_error_map,
    evaluate_segmentation,
)


def test_segmentation_identical_and_anisotropic_shifted_boxes() -> None:
    # Anisotropic grid: 3.0 mm slice, 1.0 mm row, 1.0 mm col -> voxel vol = 0.003 mL
    geom = SpatialGeometry(
        shape=(10, 12, 12),
        affine=np.diag([3.0, 1.0, 1.0, 1.0]),
        coordinate_system="LPS",
    )
    ref_arr = np.zeros((10, 12, 12), dtype=bool)
    ref_arr[2:6, 3:8, 3:8] = True  # 4 * 5 * 5 = 100 voxels -> 0.300 mL
    ref_img = SpatialImage(array=ref_arr, geometry=geom, intensity_unit="mask")

    # Identical mask
    exact = evaluate_segmentation(ref_img, ref_img, tolerance_mm=2.0, structure_name="parotid_l")
    assert exact.dice == pytest.approx(1.0)
    assert exact.surface_dice == pytest.approx(1.0)
    assert exact.hd95_mm == pytest.approx(0.0)
    assert exact.max_hausdorff_mm == pytest.approx(0.0)
    assert exact.mean_surface_distance_mm == pytest.approx(0.0)
    assert exact.pred_volume_ml == pytest.approx(0.3)
    assert exact.ref_volume_ml == pytest.approx(0.3)
    assert exact.volume_error_ml == pytest.approx(0.0)
    assert exact.empty_case_status == "non_empty"

    # Shift predicted box by 1 slice along axis 0 (3.0 mm physical shift)
    pred_arr = np.zeros((10, 12, 12), dtype=bool)
    pred_arr[3:7, 3:8, 3:8] = True
    pred_img = SpatialImage(array=pred_arr, geometry=geom, intensity_unit="mask")

    shifted_2mm = evaluate_segmentation(pred_img, ref_img, tolerance_mm=2.0)
    shifted_3mm = evaluate_segmentation(pred_img, ref_img, tolerance_mm=3.0)

    # Overlap: 3/4 of slices = 75/100 -> Dice = 150 / 200 = 0.75
    assert shifted_2mm.dice == pytest.approx(0.75)
    assert shifted_2mm.max_hausdorff_mm == pytest.approx(3.0, abs=1e-6)
    assert shifted_2mm.surface_dice < 1.0
    # Every boundary point of pred lies within 3.0 mm of ref (either 0 mm overlap or 3.0 mm cap)
    assert shifted_3mm.surface_dice == pytest.approx(1.0)

    # Disjoint boxes: boundary col=1..2 vs col=8..9 -> max Hausdorff min(b->a)=9-2=7.0 mm
    a = np.zeros((6, 6, 12), dtype=bool)
    b = np.zeros((6, 6, 12), dtype=bool)
    a[:, :, 1:3] = True
    b[:, :, 8:10] = True
    disjoint = evaluate_segmentation(a, b, spacing_mm=(2.0, 1.5, 1.0), tolerance_mm=2.0)
    assert disjoint.dice == pytest.approx(0.0)
    assert disjoint.surface_dice == pytest.approx(0.0)
    assert disjoint.max_hausdorff_mm == pytest.approx(7.0)


def test_segmentation_oblique_spatial_image_and_error_map() -> None:
    affine = np.array(
        [
            [0.0, 0.8, -0.6, 10.0],
            [0.0, 0.6, 0.8, -20.0],
            [2.0, 0.0, 0.0, 5.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    geom = SpatialGeometry(shape=(6, 8, 8), affine=affine, coordinate_system="LPS")
    ref_mask = np.zeros((6, 8, 8), dtype=bool)
    ref_mask[1:4, 2:5, 2:5] = True
    pred_mask = np.zeros((6, 8, 8), dtype=bool)
    pred_mask[1:4, 2:5, 3:6] = True  # shifted by +1 column (1.0 mm)

    ref_img = SpatialImage(array=ref_mask, geometry=geom, intensity_unit="mask")
    pred_img = SpatialImage(array=pred_mask, geometry=geom, intensity_unit="mask")

    res = evaluate_segmentation(pred_img, ref_img, tolerance_mm=1.0)
    assert res.max_hausdorff_mm == pytest.approx(1.0, abs=1e-6)
    assert res.surface_dice == pytest.approx(1.0)

    err_map = build_error_map(pred_img, ref_img)
    assert err_map.intensity_unit == "error_code"
    assert int(np.count_nonzero(err_map.array == 1)) == res.tp_voxels
    assert int(np.count_nonzero(err_map.array == 2)) == res.fp_voxels
    assert int(np.count_nonzero(err_map.array == 3)) == res.fn_voxels
    assert err_map.lineage[-1].name == "evaluation.error_map"


def test_segmentation_empty_mask_semantics_and_rejections() -> None:
    geom = SpatialGeometry(shape=(4, 5, 6), affine=np.diag([2.0, 1.0, 1.0, 1.0]))
    empty = SpatialImage(
        array=np.zeros((4, 5, 6), dtype=bool), geometry=geom, intensity_unit="mask"
    )
    non_empty_arr = np.zeros((4, 5, 6), dtype=bool)
    non_empty_arr[1:3, 1:3, 1:3] = True
    non_empty = SpatialImage(array=non_empty_arr, geometry=geom, intensity_unit="mask")

    both_e = evaluate_segmentation(empty, empty)
    assert both_e.empty_case_status == "both_empty"
    assert both_e.dice == pytest.approx(1.0)
    assert both_e.hd95_mm == pytest.approx(0.0)
    assert any(f.code == "both_masks_empty" for f in both_e.findings)

    pred_e = evaluate_segmentation(empty, non_empty)
    assert pred_e.empty_case_status == "pred_empty"
    assert pred_e.dice == pytest.approx(0.0)
    assert math.isinf(pred_e.hd95_mm)
    d_json = json.dumps(pred_e.to_dict(), allow_nan=False)
    assert "hd95_mm" in json.loads(d_json)["nonfinite_metrics"]

    ref_e = evaluate_segmentation(non_empty, empty)
    assert ref_e.empty_case_status == "ref_empty"
    assert math.isinf(ref_e.relative_volume_error)

    # Misaligned geometry fails loudly
    geom_shifted = SpatialGeometry(
        shape=(4, 5, 6),
        affine=np.diag([2.0, 1.0, 1.0, 1.0])
        + np.array([[0, 0, 0, 5.0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
    )
    shifted_img = SpatialImage(array=non_empty_arr, geometry=geom_shifted, intensity_unit="mask")
    with pytest.raises(GeometryError, match="affines do not align"):
        evaluate_segmentation(non_empty, shifted_img)
    with pytest.raises(ContractViolationError, match="tolerance_mm"):
        evaluate_segmentation(empty, empty, tolerance_mm=-1.0)
    with pytest.raises(ContractViolationError, match="spacing_mm"):
        evaluate_segmentation(non_empty_arr, non_empty_arr)


def test_cohort_aggregation_clustered_bootstrap_missingness_and_worst_cases() -> None:
    records = [
        # Two lesions inside pat_01 (clustered!)
        CaseMetricRecord(
            case_ref=CaseRef(case_id="c1", lesion_id="l1"),
            patient_id="pat_01",
            metrics={"dice": 0.90, "hd95_mm": 1.2},
            subgroup="cohort_a",
        ),
        CaseMetricRecord(
            case_ref=CaseRef(case_id="c2", lesion_id="l2"),
            patient_id="pat_01",
            metrics={"dice": 0.80, "hd95_mm": 2.4},
            subgroup="cohort_a",
        ),
        CaseMetricRecord(
            case_ref=CaseRef(case_id="c3"),
            patient_id="pat_02",
            metrics={"dice": 0.50, "hd95_mm": math.inf},  # non-finite HD95
            subgroup="cohort_b",
        ),
        CaseMetricRecord(
            case_ref=CaseRef(case_id="c4"),
            patient_id="pat_03",
            metrics={"dice": 0.70, "hd95_mm": 3.0},
            subgroup="cohort_b",
        ),
        CaseMetricRecord(
            case_ref=CaseRef(case_id="c_excl"),
            patient_id="pat_04",
            metrics={"dice": None, "hd95_mm": None},
            excluded_reason="corrupt_dicom",
        ),
    ]

    res1 = aggregate_cohort_metrics(records, ci_level=0.95, n_bootstrap=200, seed=11)
    res2 = aggregate_cohort_metrics(
        list(reversed(records)), ci_level=0.95, n_bootstrap=200, seed=11
    )

    assert res1.to_dict() == res2.to_dict()
    assert len(res1.records) == 4
    assert len(res1.excluded_records) == 1
    dice_sum = res1.overall["dice"]
    assert dice_sum.n_cases == 4
    assert dice_sum.n_patients == 3
    assert dice_sum.n_finite == 4
    assert dice_sum.mean is not None
    assert dice_sum.mean == pytest.approx(0.725)
    assert dice_sum.ci_low is not None
    assert dice_sum.ci_high is not None
    assert dice_sum.ci_low <= dice_sum.mean <= dice_sum.ci_high

    hd_sum = res1.overall["hd95_mm"]
    assert hd_sum.n_finite == 3
    assert hd_sum.n_missing_or_nonfinite == 1

    # Single-patient subgroup omits CI cleanly with a warning finding
    assert res1.by_subgroup["cohort_a"]["dice"].ci_low is None
    assert any(f.code == "insufficient_patients_for_ci" for f in res1.findings)

    worst_dice = res1.worst_cases("dice", k=2, lower_is_better=False)
    assert [r.case_ref.case_id for r in worst_dice] == ["c3", "c4"]

    worst_hd = res1.worst_cases("hd95_mm", k=2, lower_is_better=True)
    # Non-finite inf ranks worst, then largest finite (3.0 mm)
    assert [r.case_ref.case_id for r in worst_hd] == ["c3", "c4"]

    with pytest.raises(InputError, match="Unknown metric"):
        res1.worst_cases("missing_metric")
