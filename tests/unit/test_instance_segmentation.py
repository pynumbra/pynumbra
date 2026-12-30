# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from pynumbra.core import SpatialGeometry, SpatialImage, analyze_mask_instances
from pynumbra.errors import ContractViolationError, GeometryError, InputError
from pynumbra.evaluation import (
    CohortInstanceSegmentationResult,
    InstanceMatchRecord,
    InstanceSegmentationResult,
    SizeBinInstanceMetrics,
    aggregate_cohort_instance_segmentation,
    evaluate_instance_segmentation,
    evaluate_segmentation,
)

BoxSpec = tuple[int, int, int, int, int, int]


def _geom(shape: tuple[int, int, int]) -> SpatialGeometry:
    return SpatialGeometry(shape=shape, affine=np.eye(4))


def _mask(arr: np.ndarray, geom: SpatialGeometry | None = None) -> SpatialImage:
    array = np.asarray(arr, dtype=np.bool_)
    return SpatialImage(
        array=array,
        geometry=_geom(array.shape) if geom is None else geom,
        intensity_unit="mask",
    )


def _place(arr: np.ndarray, spec: BoxSpec) -> None:
    z0, y0, x0, nz, ny, nx = spec
    arr[z0 : z0 + nz, y0 : y0 + ny, x0 : x0 + nx] = True


def _block(spec: BoxSpec, shape: tuple[int, int, int] = (32, 32, 32)) -> np.ndarray:
    arr = np.zeros(shape, dtype=np.bool_)
    _place(arr, spec)
    return arr


REF_SPECS: tuple[BoxSpec, ...] = (
    (1, 1, 1, 1, 1, 1),  # A: 1 voxel, 0 mm
    (1, 5, 1, 2, 2, 2),  # B: 2x2x2, sqrt(3)
    (1, 9, 1, 4, 3, 2),  # C: 4x3x2, sqrt(14)
    (1, 15, 1, 4, 3, 2),  # D: 4x3x2, sqrt(14)
    (12, 1, 1, 5, 4, 3),  # E: 5x4x3, sqrt(29)
    (12, 8, 1, 5, 4, 3),  # F: 5x4x3, sqrt(29)
    (22, 1, 1, 3, 3, 3),  # G: 3x3x3, sqrt(12)
    (22, 6, 1, 3, 3, 3),  # H: 3x3x3, sqrt(12)
    (28, 22, 1, 2, 2, 8),  # S: 2x2x8, sqrt(51)
    (1, 22, 1, 9, 7, 5),  # I: 9x7x5, sqrt(116)
)

PRED_SPECS: tuple[BoxSpec, ...] = (
    (1, 1, 1, 1, 1, 1),  # A matched
    (1, 15, 1, 4, 3, 2),  # D matched
    (12, 8, 1, 5, 4, 3),  # F matched
    (22, 1, 1, 3, 8, 3),  # merged over G, gap, H
    (28, 22, 1, 2, 2, 3),  # P1 (left part of split reference, gap at x=4)
    (28, 22, 5, 2, 2, 4),  # P2 (right part, matched to S)
    (12, 22, 1, 8, 8, 8),  # FP big, sqrt(147)
    (30, 28, 28, 2, 2, 2),  # FP small, sqrt(3)
    (1, 22, 1, 9, 7, 5),  # I matched
)


def _scenario_mask_images() -> tuple[SpatialImage, SpatialImage]:
    shape = (32, 32, 32)
    pred_arr = np.zeros(shape, dtype=np.bool_)
    ref_arr = np.zeros(shape, dtype=np.bool_)
    for spec in PRED_SPECS:
        _place(pred_arr, spec)
    for spec in REF_SPECS:
        _place(ref_arr, spec)
    return _mask(pred_arr), _mask(ref_arr)


def test_full_synthetic_scenario_counts_bins_and_matches() -> None:
    pred_mask, ref_mask = _scenario_mask_images()
    res = evaluate_instance_segmentation(pred_mask, ref_mask)
    assert isinstance(res, InstanceSegmentationResult)
    assert res.true_positives == 6
    assert res.false_positives == 3
    assert res.false_negatives == 4
    assert res.reference_count == 10
    assert res.prediction_count == 9
    assert res.count_error == -1
    assert res.abs_count_error == 1
    assert res.precision == pytest.approx(6.0 / 9.0)
    assert res.recall == pytest.approx(6.0 / 10.0)
    assert res.f1_score == pytest.approx(12.0 / 19.0)
    assert res.mean_matched_dice == pytest.approx(86.0 / 99.0)
    assert res.penalized_instance_dice == pytest.approx(172.0 / 429.0)
    assert res.reference_total_volume_cc == pytest.approx(0.578)
    assert res.prediction_total_volume_cc == pytest.approx(1.020)
    assert res.total_volume_error_cc == pytest.approx(0.442)
    assert res.relative_volume_error == pytest.approx(442.0 / 578.0)
    assert res.merged_prediction_count == 1
    assert res.split_reference_count == 1
    finding_codes = [finding.code for finding in res.findings]
    assert finding_codes == ["merged_predicted_instances", "split_reference_instances"]
    assert len(res.matches) == 6
    assert len({m.reference_id for m in res.matches}) == 6
    assert len({m.prediction_id for m in res.matches}) == 6
    assert len(res.unmatched_reference_ids) == 4
    assert len(res.unmatched_prediction_ids) == 3

    ref_raw = analyze_mask_instances(ref_mask).instances
    ref_voxels_by_id = {rec.instance_id: rec.voxel_count for rec in ref_raw}
    assert sorted(ref_voxels_by_id[i] for i in res.unmatched_reference_ids) == [8, 24, 27, 60]
    pred_raw = analyze_mask_instances(pred_mask).instances
    pred_voxels_by_id = {rec.instance_id: rec.voxel_count for rec in pred_raw}
    assert sorted(pred_voxels_by_id[i] for i in res.unmatched_prediction_ids) == [8, 12, 512]

    matches_by_size = {round(m.reference_size_mm, 9): m for m in res.matches}
    assert set(matches_by_size) == {
        0,
        round(math.sqrt(12.0), 9),
        round(math.sqrt(14.0), 9),
        round(math.sqrt(29.0), 9),
        round(math.sqrt(51.0), 9),
        round(math.sqrt(116.0), 9),
    }
    for size, voxel_count in (
        (0.0, 1),
        (math.sqrt(14.0), 24),
        (math.sqrt(29.0), 60),
        (math.sqrt(116.0), 315),
    ):
        match = matches_by_size[round(size, 9)]
        assert match.dice == pytest.approx(1.0)
        assert match.iou == pytest.approx(1.0)
        assert match.intersection_voxels == voxel_count
        assert match.hd95_mm == 0.0
        assert dict(match.surface_dice_mm) == pytest.approx({"1 mm": 1.0, "2 mm": 1.0})
        assert match.reference_volume_cc == pytest.approx(voxel_count * 0.001)
        assert match.prediction_volume_cc == pytest.approx(voxel_count * 0.001)

    merged_match = matches_by_size[round(math.sqrt(12.0), 9)]
    assert merged_match.dice == pytest.approx(6.0 / 11.0)
    assert merged_match.iou == pytest.approx(3.0 / 8.0)
    assert merged_match.intersection_voxels == 27
    assert merged_match.reference_volume_cc == pytest.approx(0.027)
    assert merged_match.prediction_volume_cc == pytest.approx(0.072)
    assert isinstance(merged_match.surface_dice_mm, type(res.mean_matched_surface_dice_mm))

    split_match = matches_by_size[round(math.sqrt(51.0), 9)]
    assert split_match.dice == pytest.approx(2.0 / 3.0)
    assert split_match.iou == pytest.approx(0.5)
    assert split_match.intersection_voxels == 16
    assert split_match.reference_volume_cc == pytest.approx(0.032)
    assert split_match.prediction_volume_cc == pytest.approx(0.016)

    for ref_spec, pred_spec, match in (
        ((22, 1, 1, 3, 3, 3), (22, 1, 1, 3, 8, 3), merged_match),
        ((28, 22, 1, 2, 2, 8), (28, 22, 5, 2, 2, 4), split_match),
    ):
        ref_block = _block(ref_spec)
        pred_block = _block(pred_spec)
        coords = np.argwhere(ref_block | pred_block)
        low = coords.min(axis=0)
        high = coords.max(axis=0) + 1
        ref_crop = ref_block[low[0] : high[0], low[1] : high[1], low[2] : high[2]]
        pred_crop = pred_block[low[0] : high[0], low[1] : high[1], low[2] : high[2]]
        crop_geom = _geom(ref_crop.shape)
        baseline = evaluate_segmentation(
            _mask(pred_crop, crop_geom), _mask(ref_crop, crop_geom), tolerance_mm=1.0
        )
        assert match.hd95_mm == pytest.approx(baseline.hd95_mm, rel=1e-12, abs=1e-12)
        assert match.surface_dice_mm["1 mm"] == pytest.approx(
            baseline.surface_dice, rel=1e-12, abs=1e-12
        )
        assert match.hd95_mm > 0.0
        assert 0.0 < match.surface_dice_mm["1 mm"] < 1.0

    expected_mean_hd95 = (merged_match.hd95_mm + split_match.hd95_mm) / 6.0
    assert res.mean_matched_hd95_mm == pytest.approx(expected_mean_hd95, rel=1e-12)
    expected_sd_1 = (
        4.0 + merged_match.surface_dice_mm["1 mm"] + split_match.surface_dice_mm["1 mm"]
    ) / 6.0
    expected_sd_2 = (
        4.0 + merged_match.surface_dice_mm["2 mm"] + split_match.surface_dice_mm["2 mm"]
    ) / 6.0
    assert dict(res.mean_matched_surface_dice_mm) == pytest.approx(
        {"1 mm": expected_sd_1, "2 mm": expected_sd_2}, rel=1e-12
    )

    bins = res.size_stratified
    assert list(bins) == ["[0, 3) mm", "[3, 5) mm", "[5, 10) mm", "[10, inf) mm"]
    expected_bins = {
        "[0, 3) mm": (2, 1, 1, 2, 0.5, 1.0 / 3.0, 2.0 / 5.0, 1.0),
        "[3, 5) mm": (4, 2, 2, 0, 0.5, 1.0, 2.0 / 3.0, 17.0 / 22.0),
        "[5, 10) mm": (3, 2, 1, 0, 2.0 / 3.0, 1.0, 4.0 / 5.0, 5.0 / 6.0),
        "[10, inf) mm": (1, 1, 0, 1, 1.0, 0.5, 2.0 / 3.0, 1.0),
    }
    for label, expected in expected_bins.items():
        metrics = bins[label]
        assert isinstance(metrics, SizeBinInstanceMetrics)
        assert (
            metrics.reference_count,
            metrics.true_positives,
            metrics.false_negatives,
            metrics.false_positives,
        ) == expected[:4]
        assert metrics.sensitivity == pytest.approx(expected[4])
        assert metrics.precision == pytest.approx(expected[5])
        assert metrics.f1_score == pytest.approx(expected[6])
        assert metrics.mean_matched_dice == pytest.approx(expected[7])
        assert metrics.bin_label == label
    assert math.isinf(bins["[10, inf) mm"].max_mm)
    assert bins["[10, inf) mm"].to_dict()["max_mm"] is None
    assert bins["[0, 3) mm"].to_dict()["min_mm"] == 0.0

    payload = json.loads(json.dumps(res.to_dict(), allow_nan=False))
    assert payload["true_positives"] == 6
    assert payload["size_stratified"]["[10, inf) mm"]["max_mm"] is None
    assert len(payload["matches"]) == 6
    assert payload["unmatched_reference_ids"] == list(res.unmatched_reference_ids)
    match_payload = merged_match.to_dict()
    json.dumps(match_payload, allow_nan=False)
    assert match_payload["surface_dice_mm"]["1 mm"] == pytest.approx(
        merged_match.surface_dice_mm["1 mm"]
    )


def test_match_criteria_and_greedy_ordering() -> None:
    shape = (16, 16, 16)
    ref = _mask(_block((2, 2, 2, 2, 2, 2), shape))
    pred = _mask(_block((2, 2, 3, 2, 2, 2), shape))

    iou_fail = evaluate_instance_segmentation(pred, ref, match_criterion="iou", match_threshold=0.5)
    assert (iou_fail.true_positives, iou_fail.false_positives, iou_fail.false_negatives) == (
        0,
        1,
        1,
    )
    assert iou_fail.precision == 0.0
    assert iou_fail.recall == 0.0
    assert iou_fail.f1_score == 0.0
    assert iou_fail.penalized_instance_dice == 0.0
    assert iou_fail.mean_matched_dice is None
    assert iou_fail.mean_matched_hd95_mm is None
    assert dict(iou_fail.mean_matched_surface_dice_mm) == {"1 mm": None, "2 mm": None}
    assert iou_fail.matches == ()
    assert iou_fail.unmatched_reference_ids == (1,)
    assert iou_fail.unmatched_prediction_ids == (1,)
    assert not any(f.code.endswith("_empty") for f in iou_fail.findings)

    iou_pass = evaluate_instance_segmentation(
        pred, ref, match_criterion="iou", match_threshold=1.0 / 3.0
    )
    assert iou_pass.true_positives == 1
    match = iou_pass.matches[0]
    assert match.intersection_voxels == 4
    assert match.dice == pytest.approx(0.5)
    assert match.iou == pytest.approx(1.0 / 3.0)
    assert match.hd95_mm > 0.0
    assert iou_pass.penalized_instance_dice == pytest.approx(0.5)

    dice_fail = evaluate_instance_segmentation(
        pred, ref, match_criterion="dice", match_threshold=0.51
    )
    assert dice_fail.true_positives == 0
    dice_pass = evaluate_instance_segmentation(
        pred, ref, match_criterion="dice", match_threshold=0.5
    )
    assert dice_pass.true_positives == 1
    assert dice_pass.matches[0].dice == pytest.approx(0.5)
    any_overlap = evaluate_instance_segmentation(pred, ref)
    assert any_overlap.true_positives == 1

    ref_dot = _mask(_block((10, 10, 10, 1, 1, 1), shape))
    pred_dot = _mask(_block((10, 10, 12, 1, 1, 1), shape))
    centroid_fail = evaluate_instance_segmentation(
        pred_dot, ref_dot, match_criterion="centroid_distance_mm", match_threshold=1.99
    )
    assert (
        centroid_fail.true_positives,
        centroid_fail.false_positives,
        centroid_fail.false_negatives,
    ) == (
        0,
        1,
        1,
    )
    centroid_pass = evaluate_instance_segmentation(
        pred_dot, ref_dot, match_criterion="centroid_distance_mm", match_threshold=2.0
    )
    assert centroid_pass.true_positives == 1
    dot_match = centroid_pass.matches[0]
    assert dot_match.intersection_voxels == 0
    assert dot_match.dice == 0.0
    assert dot_match.iou == 0.0
    assert dot_match.hd95_mm == pytest.approx(2.0, rel=1e-12)
    assert dict(dot_match.surface_dice_mm) == pytest.approx({"1 mm": 0.0, "2 mm": 1.0})
    assert centroid_pass.penalized_instance_dice == 0.0

    ref_anchor = _mask(_block((5, 5, 5, 1, 1, 1), shape))
    pred_arr = np.zeros(shape, dtype=np.bool_)
    _place(pred_arr, (5, 5, 7, 1, 1, 2))  # near: 2 voxels, centroid distance 2.5
    _place(pred_arr, (5, 8, 5, 1, 1, 1))  # far: 1 voxel, centroid distance 3.0
    pred_multi = _mask(pred_arr)
    greedy = evaluate_instance_segmentation(
        pred_multi,
        ref_anchor,
        match_criterion="centroid_distance_mm",
        match_threshold=3.5,
    )
    assert greedy.true_positives == 1
    assert greedy.false_positives == 1
    assert greedy.matches[0].prediction_volume_cc == pytest.approx(0.002)
    assert greedy.matches[0].intersection_voxels == 0
    assert len(greedy.unmatched_prediction_ids) == 1
    pred_records = {rec.instance_id: rec for rec in analyze_mask_instances(pred_multi).instances}
    assert pred_records[greedy.unmatched_prediction_ids[0]].voxel_count == 1


def test_empty_mask_regimes_and_json_serialization() -> None:
    shape = (8, 8, 8)
    geom = _geom(shape)
    empty_img = _mask(np.zeros(shape, dtype=np.bool_), geom)
    cube_arr = _block((1, 1, 1, 2, 2, 2), shape)
    cube_img = _mask(cube_arr, geom)

    both = evaluate_instance_segmentation(empty_img, empty_img)
    assert (both.true_positives, both.false_positives, both.false_negatives) == (0, 0, 0)
    assert both.precision == 1.0
    assert both.recall == 1.0
    assert both.f1_score == 1.0
    assert both.penalized_instance_dice == 1.0
    assert both.mean_matched_dice is None
    assert both.mean_matched_hd95_mm is None
    assert dict(both.mean_matched_surface_dice_mm) == {"1 mm": None, "2 mm": None}
    assert both.reference_total_volume_cc == 0.0
    assert both.prediction_total_volume_cc == 0.0
    assert both.total_volume_error_cc == 0.0
    assert both.relative_volume_error == 0.0
    assert [f.code for f in both.findings] == ["both_masks_empty"]
    assert both.findings[0].severity == "info"
    assert both.matches == ()
    assert both.unmatched_reference_ids == ()
    assert both.unmatched_prediction_ids == ()
    assert both.merged_prediction_count == 0
    assert both.split_reference_count == 0
    for metrics in both.size_stratified.values():
        assert metrics.reference_count == 0
        assert metrics.true_positives == 0
        assert metrics.false_negatives == 0
        assert metrics.false_positives == 0
        assert metrics.sensitivity == 0.0
        assert metrics.precision == 0.0
        assert metrics.f1_score == 0.0
        assert metrics.mean_matched_dice is None
    json.dumps(both.to_dict(), allow_nan=False)

    ref_empty = evaluate_instance_segmentation(cube_img, empty_img)
    assert (ref_empty.true_positives, ref_empty.false_positives, ref_empty.false_negatives) == (
        0,
        1,
        0,
    )
    assert ref_empty.reference_count == 0
    assert ref_empty.prediction_count == 1
    assert ref_empty.count_error == 1
    assert ref_empty.abs_count_error == 1
    assert ref_empty.precision == 0.0
    assert ref_empty.recall == 0.0
    assert ref_empty.f1_score == 0.0
    assert ref_empty.penalized_instance_dice == 0.0
    assert ref_empty.mean_matched_dice is None
    assert ref_empty.mean_matched_hd95_mm is None
    assert dict(ref_empty.mean_matched_surface_dice_mm) == {"1 mm": None, "2 mm": None}
    assert ref_empty.reference_total_volume_cc == 0.0
    assert ref_empty.prediction_total_volume_cc == pytest.approx(0.008)
    assert ref_empty.total_volume_error_cc == pytest.approx(0.008)
    assert ref_empty.relative_volume_error is None
    assert [f.code for f in ref_empty.findings] == ["reference_mask_empty"]
    assert ref_empty.unmatched_reference_ids == ()
    assert ref_empty.unmatched_prediction_ids == (1,)
    bin_zero = ref_empty.size_stratified["[0, 3) mm"]
    assert (bin_zero.reference_count, bin_zero.false_positives) == (0, 1)
    assert bin_zero.sensitivity == 0.0
    assert bin_zero.precision == 0.0
    assert bin_zero.f1_score == 0.0
    json.dumps(ref_empty.to_dict(), allow_nan=False)

    pred_empty = evaluate_instance_segmentation(empty_img, cube_img)
    assert (pred_empty.true_positives, pred_empty.false_positives, pred_empty.false_negatives) == (
        0,
        0,
        1,
    )
    assert pred_empty.reference_count == 1
    assert pred_empty.prediction_count == 0
    assert pred_empty.count_error == -1
    assert pred_empty.abs_count_error == 1
    assert pred_empty.precision == 0.0
    assert pred_empty.recall == 0.0
    assert pred_empty.f1_score == 0.0
    assert pred_empty.penalized_instance_dice == 0.0
    assert pred_empty.reference_total_volume_cc == pytest.approx(0.008)
    assert pred_empty.prediction_total_volume_cc == 0.0
    assert pred_empty.total_volume_error_cc == pytest.approx(-0.008)
    assert pred_empty.relative_volume_error == -1.0
    assert [f.code for f in pred_empty.findings] == ["prediction_mask_empty"]
    assert pred_empty.unmatched_reference_ids == (1,)
    assert pred_empty.unmatched_prediction_ids == ()
    bin_zero_fn = pred_empty.size_stratified["[0, 3) mm"]
    assert (bin_zero_fn.reference_count, bin_zero_fn.false_negatives) == (1, 1)
    assert bin_zero_fn.sensitivity == 0.0
    json.dumps(pred_empty.to_dict(), allow_nan=False)


def test_min_voxels_filters_tiny_components() -> None:
    shape = (10, 10, 10)
    ref_arr = _block((1, 1, 1, 2, 2, 2), shape)
    ref_arr[7, 7, 7] = True
    pred_arr = _block((1, 1, 1, 2, 2, 2), shape)
    ref = _mask(ref_arr)
    pred = _mask(pred_arr)

    default_res = evaluate_instance_segmentation(pred, ref)
    assert default_res.reference_count == 2
    assert default_res.prediction_count == 1
    assert (default_res.true_positives, default_res.false_negatives) == (1, 1)
    assert default_res.f1_score == pytest.approx(2.0 / 3.0)

    filtered = evaluate_instance_segmentation(pred, ref, min_voxels=2)
    assert filtered.reference_count == 1
    assert filtered.prediction_count == 1
    assert filtered.true_positives == 1
    assert filtered.false_negatives == 0
    assert filtered.false_positives == 0
    assert filtered.f1_score == 1.0
    assert filtered.penalized_instance_dice == 1.0
    bin_zero = filtered.size_stratified["[0, 3) mm"]
    assert (bin_zero.reference_count, bin_zero.true_positives) == (1, 1)


def test_size_metric_equivalent_spherical_diameter_bin_assignment() -> None:
    shape = (10, 10, 10)
    img = _mask(_block((2, 2, 2, 4, 4, 4), shape))
    esd = ((6.0 * 64.0) / math.pi) ** (1.0 / 3.0)
    assert math.sqrt(27.0) >= 5.0
    assert 3.0 <= esd < 5.0

    by_diameter = evaluate_instance_segmentation(img, img)
    assert by_diameter.size_stratified["[5, 10) mm"].true_positives == 1
    assert by_diameter.size_stratified["[5, 10) mm"].reference_count == 1
    assert by_diameter.size_stratified["[3, 5) mm"].reference_count == 0
    assert by_diameter.matches[0].reference_size_mm == pytest.approx(math.sqrt(27.0))

    by_esd = evaluate_instance_segmentation(
        img, img, size_metric="equivalent_spherical_diameter_mm"
    )
    assert by_esd.size_stratified["[3, 5) mm"].true_positives == 1
    assert by_esd.size_stratified["[3, 5) mm"].reference_count == 1
    assert by_esd.size_stratified["[5, 10) mm"].reference_count == 0
    assert by_esd.matches[0].reference_size_mm == pytest.approx(esd)
    json.dumps(by_esd.to_dict(), allow_nan=False)


def test_custom_bins_and_out_of_range_sizes() -> None:
    shape = (8, 8, 8)
    ref_arr = _block((1, 1, 1, 2, 2, 2), shape)
    pred_arr = _block((1, 1, 1, 2, 2, 2), shape)
    _place(pred_arr, (5, 5, 5, 2, 2, 2))
    res = evaluate_instance_segmentation(
        _mask(pred_arr),
        _mask(ref_arr),
        size_bins_mm=((0.0, 1.0),),
        surface_tolerances_mm=(0.0, 5.0, 1.0),
    )
    assert res.true_positives == 1
    assert res.false_positives == 1
    assert list(res.size_stratified) == ["[0, 1) mm"]
    tiny_bin = res.size_stratified["[0, 1) mm"]
    assert tiny_bin.reference_count == 0
    assert tiny_bin.true_positives == 0
    assert tiny_bin.false_negatives == 0
    assert tiny_bin.false_positives == 0
    assert tiny_bin.mean_matched_dice is None
    assert list(res.matches[0].surface_dice_mm) == ["0 mm", "5 mm", "1 mm"]
    assert res.matches[0].surface_dice_mm["0 mm"] == pytest.approx(1.0)
    assert list(res.mean_matched_surface_dice_mm) == ["0 mm", "5 mm", "1 mm"]


def test_aggregate_cohort_instance_segmentation_pooling() -> None:
    pred_mask, ref_mask = _scenario_mask_images()
    case_one = evaluate_instance_segmentation(pred_mask, ref_mask)

    shape = (10, 10, 10)
    ref_arr = np.zeros(shape, dtype=np.bool_)
    ref_arr[1, 1, 1] = True
    _place(ref_arr, (5, 5, 5, 2, 2, 2))
    pred_arr = np.zeros(shape, dtype=np.bool_)
    pred_arr[1, 1, 1] = True
    case_two = evaluate_instance_segmentation(_mask(pred_arr), _mask(ref_arr))
    assert case_two.true_positives == 1
    assert case_two.false_negatives == 1
    assert case_two.false_positives == 0
    assert case_two.penalized_instance_dice == pytest.approx(0.5)
    assert case_two.total_volume_error_cc == pytest.approx(-0.008)

    cohort = aggregate_cohort_instance_segmentation(
        [("case_one", case_one), ("case_two", case_two)]
    )
    assert isinstance(cohort, CohortInstanceSegmentationResult)
    assert cohort.n_cases == 2
    assert cohort.precision == pytest.approx(7.0 / 10.0)
    assert cohort.recall == pytest.approx(7.0 / 12.0)
    assert cohort.f1_score == pytest.approx(7.0 / 11.0)
    assert cohort.mean_false_positives_per_case == pytest.approx(1.5)
    assert cohort.mean_abs_count_error == pytest.approx(1.0)
    assert cohort.count_bias == pytest.approx(-1.0)
    assert cohort.total_volume_mae_cc == pytest.approx(0.45 / 2.0)
    assert cohort.total_volume_bias_cc == pytest.approx(0.434 / 2.0)
    assert cohort.mean_penalized_instance_dice == pytest.approx((172.0 / 429.0 + 0.5) / 2.0)
    assert cohort.findings == ()

    pooled = cohort.size_stratified
    assert list(pooled) == ["[0, 3) mm", "[3, 5) mm", "[5, 10) mm", "[10, inf) mm"]
    zero_bin = pooled["[0, 3) mm"]
    assert (zero_bin.reference_count, zero_bin.true_positives) == (4, 2)
    assert (zero_bin.false_negatives, zero_bin.false_positives) == (2, 2)
    assert zero_bin.sensitivity == pytest.approx(0.5)
    assert zero_bin.precision == pytest.approx(0.5)
    assert zero_bin.f1_score == pytest.approx(0.5)
    assert zero_bin.mean_matched_dice == pytest.approx(1.0)

    one_bin = pooled["[3, 5) mm"]
    assert (one_bin.reference_count, one_bin.true_positives) == (4, 2)
    assert (one_bin.false_negatives, one_bin.false_positives) == (2, 0)
    assert one_bin.sensitivity == pytest.approx(0.5)
    assert one_bin.precision == 1.0
    assert one_bin.f1_score == pytest.approx(2.0 / 3.0)
    assert one_bin.mean_matched_dice == pytest.approx(17.0 / 22.0)

    two_bin = pooled["[5, 10) mm"]
    assert (two_bin.reference_count, two_bin.true_positives) == (3, 2)
    assert (two_bin.false_negatives, two_bin.false_positives) == (1, 0)
    assert two_bin.sensitivity == pytest.approx(2.0 / 3.0)
    assert two_bin.precision == 1.0
    assert two_bin.f1_score == pytest.approx(4.0 / 5.0)
    assert two_bin.mean_matched_dice == pytest.approx(5.0 / 6.0)

    three_bin = pooled["[10, inf) mm"]
    assert (three_bin.reference_count, three_bin.true_positives) == (1, 1)
    assert three_bin.false_positives == 1
    assert three_bin.mean_matched_dice == pytest.approx(1.0)
    assert pooled["[10, inf) mm"].to_dict()["max_mm"] is None

    payload = json.loads(json.dumps(cohort.to_dict(), allow_nan=False))
    assert payload["n_cases"] == 2
    assert payload["precision"] == pytest.approx(0.7)


def test_aggregate_cohort_edge_cases_and_validation() -> None:
    shape = (8, 8, 8)
    empty_img = _mask(np.zeros(shape, dtype=np.bool_))
    cube_img = _mask(_block((1, 1, 1, 2, 2, 2), shape))
    both_empty = evaluate_instance_segmentation(empty_img, empty_img)

    empty_cohort = aggregate_cohort_instance_segmentation(
        [("case_a", both_empty), ("case_b", both_empty)]
    )
    assert empty_cohort.n_cases == 2
    assert empty_cohort.precision == 1.0
    assert empty_cohort.recall == 1.0
    assert empty_cohort.f1_score == 1.0
    assert empty_cohort.mean_penalized_instance_dice == 1.0
    assert empty_cohort.mean_false_positives_per_case == 0.0
    assert empty_cohort.mean_abs_count_error == 0.0
    assert empty_cohort.count_bias == 0.0
    assert empty_cohort.total_volume_mae_cc == 0.0
    assert empty_cohort.total_volume_bias_cc == 0.0
    assert empty_cohort.findings == ()
    assert all(m.mean_matched_dice is None for m in empty_cohort.size_stratified.values())
    json.dumps(empty_cohort.to_dict(), allow_nan=False)

    ref_empty_case = evaluate_instance_segmentation(cube_img, empty_img)
    ref_empty_cohort = aggregate_cohort_instance_segmentation(
        [("case_a", ref_empty_case), ("case_b", both_empty)]
    )
    assert ref_empty_cohort.precision == 0.0
    assert ref_empty_cohort.recall == 0.0
    assert ref_empty_cohort.f1_score == 0.0
    assert ref_empty_cohort.mean_false_positives_per_case == pytest.approx(0.5)
    assert ref_empty_cohort.mean_penalized_instance_dice == pytest.approx(0.5)
    assert [f.code for f in ref_empty_cohort.findings] == ["cohort_reference_empty"]

    pred_empty_case = evaluate_instance_segmentation(empty_img, cube_img)
    pred_empty_cohort = aggregate_cohort_instance_segmentation([("case_a", pred_empty_case)])
    assert pred_empty_cohort.precision == 0.0
    assert pred_empty_cohort.recall == 0.0
    assert pred_empty_cohort.f1_score == 0.0
    assert pred_empty_cohort.mean_abs_count_error == pytest.approx(1.0)
    assert pred_empty_cohort.count_bias == pytest.approx(-1.0)
    assert [f.code for f in pred_empty_cohort.findings] == ["cohort_prediction_empty"]

    with pytest.raises(InputError):
        aggregate_cohort_instance_segmentation([])
    with pytest.raises(ContractViolationError):
        aggregate_cohort_instance_segmentation([("", both_empty)])
    with pytest.raises(ContractViolationError):
        aggregate_cohort_instance_segmentation([(1, both_empty)])  # type: ignore[list-item]
    with pytest.raises(ContractViolationError):
        aggregate_cohort_instance_segmentation([("case_a", object())])  # type: ignore[list-item]
    with pytest.raises(ContractViolationError):
        aggregate_cohort_instance_segmentation([("case_a", both_empty, "extra")])  # type: ignore[list-item]
    other_bins = evaluate_instance_segmentation(
        empty_img, empty_img, size_bins_mm=((0.0, 4.0), (4.0, float("inf")))
    )
    with pytest.raises(InputError):
        aggregate_cohort_instance_segmentation([("case_a", both_empty), ("case_b", other_bins)])


def test_evaluate_instance_segmentation_validation_and_alignment() -> None:
    shape = (8, 8, 8)
    geom = _geom(shape)
    arr = np.zeros(shape, dtype=np.bool_)
    arr[1, 1, 1] = True
    mask = _mask(arr)

    with pytest.raises(ContractViolationError):
        evaluate_instance_segmentation(arr, mask)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        evaluate_instance_segmentation(mask, arr)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        evaluate_instance_segmentation(
            SpatialImage(array=arr.astype(np.uint8), geometry=geom, intensity_unit="mask"),
            mask,
        )
    with pytest.raises(ContractViolationError):
        evaluate_instance_segmentation(
            SpatialImage(array=arr, geometry=geom, intensity_unit="HU"), mask
        )
    with pytest.raises(GeometryError):
        evaluate_instance_segmentation(_mask(np.zeros((8, 8, 7), dtype=np.bool_)), mask)
    bad_axes = SpatialGeometry(shape=shape, affine=np.eye(4), axes=("row", "column", "slice"))
    with pytest.raises(GeometryError):
        evaluate_instance_segmentation(_mask(arr, bad_axes), mask)
    shifted = np.eye(4)
    shifted[0, 3] = 0.01
    with pytest.raises(GeometryError):
        evaluate_instance_segmentation(
            _mask(arr, SpatialGeometry(shape=shape, affine=shifted)), mask
        )
    ras = SpatialGeometry(shape=shape, affine=np.eye(4), coordinate_system="RAS")
    with pytest.raises(GeometryError):
        evaluate_instance_segmentation(_mask(arr, ras), mask)

    for bad_tol in (0.0, -1.0, float("nan"), float("inf"), True, "x"):
        with pytest.raises(InputError):
            evaluate_instance_segmentation(mask, mask, affine_atol=bad_tol)  # type: ignore[arg-type]
    with pytest.raises(InputError):
        evaluate_instance_segmentation(mask, mask, match_criterion="jaccard")  # type: ignore[arg-type]
    with pytest.raises(InputError):
        evaluate_instance_segmentation(mask, mask, match_threshold=-0.1)
    with pytest.raises(InputError):
        evaluate_instance_segmentation(mask, mask, match_criterion="iou", match_threshold=1.5)
    with pytest.raises(InputError):
        evaluate_instance_segmentation(mask, mask, match_criterion="dice", match_threshold=1.5)
    for bad_threshold in (float("nan"), float("inf"), True, "0.5"):
        with pytest.raises(InputError):
            evaluate_instance_segmentation(mask, mask, match_threshold=bad_threshold)  # type: ignore[arg-type]
    with pytest.raises(InputError):
        evaluate_instance_segmentation(
            mask, mask, match_criterion="centroid_distance_mm", match_threshold=float("inf")
        )

    bad_bins: list[Any] = [
        (),
        ((0.0, 1.0, 2.0),),
        (("a", 1.0),),
        ((1.0, 1.0),),
        ((2.0, 1.0),),
        ((-1.0, 1.0),),
        ((float("nan"), 1.0),),
        ((0.0, float("nan")),),
        ((float("inf"), float("inf")),),
        ((0.0, 3.0), (2.0, 4.0)),
        ((0.0, 3.0), (1.0, 2.0)),
        (1.0,),
    ]
    for bins in bad_bins:
        with pytest.raises(InputError):
            evaluate_instance_segmentation(mask, mask, size_bins_mm=bins)
    with pytest.raises(InputError):
        evaluate_instance_segmentation(mask, mask, size_metric="volume")  # type: ignore[arg-type]
    for tolerances in ((), (-1.0,), (1.0, 1.0), (float("nan"),), ("x",), (True,)):
        with pytest.raises(InputError):
            evaluate_instance_segmentation(mask, mask, surface_tolerances_mm=tolerances)  # type: ignore[arg-type]
    with pytest.raises(InputError):
        evaluate_instance_segmentation(mask, mask, connectivity=8)  # type: ignore[arg-type]
    with pytest.raises(InputError):
        evaluate_instance_segmentation(mask, mask, min_voxels=0)


def test_result_dataclass_validation_and_serialization() -> None:
    shape = (8, 8, 8)
    cube = _mask(_block((1, 1, 1, 2, 2, 2), shape))
    res = evaluate_instance_segmentation(cube, cube)
    match = res.matches[0]
    bin_zero = res.size_stratified["[0, 3) mm"]

    assert match.to_dict()["reference_id"] == match.reference_id
    invalid_matches: list[dict[str, Any]] = [
        {"reference_id": 0},
        {"reference_id": True},
        {"reference_id": 1.5},
        {"prediction_id": 0},
        {"intersection_voxels": -1},
        {"intersection_voxels": True},
        {"dice": 1.5},
        {"dice": -0.1},
        {"dice": float("nan")},
        {"iou": -0.1},
        {"iou": float("nan")},
        {"hd95_mm": -1.0},
        {"hd95_mm": float("inf")},
        {"surface_dice_mm": {"": 1.0}},
        {"surface_dice_mm": {"1 mm": 1.2}},
        {"surface_dice_mm": {"1 mm": -0.1}},
        {"surface_dice_mm": {"1 mm": float("nan")}},
        {"reference_size_mm": -1.0},
        {"reference_size_mm": float("nan")},
        {"reference_volume_cc": -0.1},
        {"reference_volume_cc": float("inf")},
        {"prediction_volume_cc": -0.1},
        {"prediction_volume_cc": float("nan")},
    ]
    for override in invalid_matches:
        with pytest.raises(ContractViolationError):
            replace(match, **override)

    invalid_bins: list[dict[str, Any]] = [
        {"bin_label": ""},
        {"min_mm": -1.0},
        {"min_mm": float("nan")},
        {"max_mm": float("nan")},
        {"max_mm": 0.0},
        {"max_mm": -1.0},
        {"reference_count": -1},
        {"reference_count": True},
        {"reference_count": 3},
        {"true_positives": -1},
        {"false_negatives": -1},
        {"false_positives": -1},
        {"false_positives": True},
        {"sensitivity": 1.5},
        {"sensitivity": -0.1},
        {"precision": float("nan")},
        {"f1_score": 1.2},
        {"mean_matched_dice": 1.5},
        {"mean_matched_dice": -0.1},
        {"mean_matched_dice": float("nan")},
    ]
    for override in invalid_bins:
        with pytest.raises(ContractViolationError):
            replace(bin_zero, **override)
    valid_no_dice = replace(bin_zero, mean_matched_dice=None)
    assert valid_no_dice.to_dict()["mean_matched_dice"] is None

    assert res.to_dict()["count_error"] == 0
    invalid_results: list[dict[str, Any]] = [
        {"true_positives": -1},
        {"true_positives": True},
        {"false_positives": -1},
        {"false_negatives": -1},
        {"reference_count": 2},
        {"prediction_count": 2},
        {"count_error": 1},
        {"abs_count_error": 1},
        {"precision": 1.5},
        {"recall": -0.1},
        {"f1_score": float("nan")},
        {"penalized_instance_dice": 2.0},
        {"mean_matched_dice": 1.5},
        {"mean_matched_dice": float("nan")},
        {"mean_matched_hd95_mm": -1.0},
        {"mean_matched_hd95_mm": float("nan")},
        {"mean_matched_hd95_mm": float("inf")},
        {"mean_matched_surface_dice_mm": {"": 1.0}},
        {"mean_matched_surface_dice_mm": {"1 mm": 1.5}},
        {"mean_matched_surface_dice_mm": {"1 mm": -0.1}},
        {"mean_matched_surface_dice_mm": {"1 mm": float("nan")}},
        {"reference_total_volume_cc": float("inf")},
        {"prediction_total_volume_cc": float("nan")},
        {"total_volume_error_cc": float("inf")},
        {"relative_volume_error": float("inf")},
        {"relative_volume_error": float("nan")},
        {"merged_prediction_count": -1},
        {"split_reference_count": True},
        {"size_stratified": {"": bin_zero}},
        {"size_stratified": {"[0, 3) mm": object()}},
    ]
    for override in invalid_results:
        with pytest.raises(ContractViolationError):
            replace(res, **override)
    valid_none_mean = replace(res, mean_matched_surface_dice_mm={"1 mm": None})
    assert valid_none_mean.to_dict()["mean_matched_surface_dice_mm"] == {"1 mm": None}
    assert replace(res, mean_matched_dice=None).to_dict()["mean_matched_dice"] is None
    assert replace(res, mean_matched_hd95_mm=None).to_dict()["mean_matched_hd95_mm"] is None
    assert replace(res, relative_volume_error=None).to_dict()["relative_volume_error"] is None

    cohort = aggregate_cohort_instance_segmentation([("case_a", res)])
    assert cohort.to_dict()["n_cases"] == 1
    invalid_cohorts: list[dict[str, Any]] = [
        {"n_cases": 0},
        {"n_cases": True},
        {"n_cases": 1.5},
        {"precision": 1.5},
        {"recall": -0.1},
        {"f1_score": float("nan")},
        {"mean_penalized_instance_dice": 2.0},
        {"mean_false_positives_per_case": float("inf")},
        {"mean_abs_count_error": float("nan")},
        {"count_bias": float("inf")},
        {"total_volume_mae_cc": float("nan")},
        {"total_volume_bias_cc": float("inf")},
        {"size_stratified": {"": bin_zero}},
        {"size_stratified": {"[0, 3) mm": object()}},
    ]
    for override in invalid_cohorts:
        with pytest.raises(ContractViolationError):
            replace(cohort, **override)
    assert isinstance(cohort.size_stratified, type(res.size_stratified))


def test_match_record_type_exports() -> None:
    shape = (4, 4, 4)
    cube = _mask(_block((1, 1, 1, 2, 2, 2), shape))
    res = evaluate_instance_segmentation(cube, cube)
    assert isinstance(res.matches[0], InstanceMatchRecord)
    assert isinstance(res, InstanceSegmentationResult)
    record = InstanceMatchRecord(
        reference_id=1,
        prediction_id=2,
        intersection_voxels=3,
        dice=0.75,
        iou=0.6,
        hd95_mm=0.5,
        surface_dice_mm={"1 mm": 0.9},
        reference_size_mm=2.0,
        reference_volume_cc=0.008,
        prediction_volume_cc=0.008,
    )
    assert record.to_dict()["surface_dice_mm"] == {"1 mm": 0.9}
    assert isinstance(record.surface_dice_mm, type(res.mean_matched_surface_dice_mm))


def test_aggregate_cohort_instance_segmentation_patient_clustered_bootstrap() -> None:
    shape = (8, 8, 8)
    perfect = evaluate_instance_segmentation(
        _mask(_block((1, 1, 1, 2, 2, 2), shape)),
        _mask(_block((1, 1, 1, 2, 2, 2), shape)),
    )
    partial_ref = np.zeros(shape, dtype=np.bool_)
    _place(partial_ref, (1, 1, 1, 2, 2, 2))
    _place(partial_ref, (5, 5, 5, 2, 2, 2))
    partial_pred = _block((1, 1, 1, 2, 2, 2), shape)
    partial = evaluate_instance_segmentation(_mask(partial_pred), _mask(partial_ref))
    missed = evaluate_instance_segmentation(
        _mask(np.zeros(shape, dtype=np.bool_)),
        _mask(_block((1, 1, 1, 2, 2, 2), shape)),
    )

    # Backward compatibility: patient_ids=None, n_bootstrap=None -> no CIs, n_patients=None.
    plain = aggregate_cohort_instance_segmentation([("c0", perfect), ("c1", missed)])
    assert plain.n_patients is None
    assert plain.f1_score_ci_low is None
    assert plain.f1_score_ci_high is None
    assert plain.mean_penalized_instance_dice_ci_low is None
    assert plain.mean_penalized_instance_dice_ci_high is None
    assert plain.to_dict()["n_patients"] is None

    # 20 patients x 5 duplicated rows = 100 cases.
    pattern = [perfect, partial, missed]
    case_results: list[tuple[str, InstanceSegmentationResult]] = []
    pid_map: dict[str, str] = {}
    pid_seq: list[str] = []
    for p_idx in range(20):
        res_p = pattern[p_idx % 3]
        pid = f"PAT_{p_idx:02d}"
        for r_idx in range(5):
            cid = f"CASE_{p_idx:02d}_{r_idx}"
            case_results.append((cid, res_p))
            pid_map[cid] = pid
            pid_seq.append(pid)

    unclustered = aggregate_cohort_instance_segmentation(
        case_results, n_bootstrap=500, ci_level=0.95, seed=7
    )
    clustered_map = aggregate_cohort_instance_segmentation(
        case_results, patient_ids=pid_map, n_bootstrap=500, ci_level=0.95, seed=7
    )
    clustered_seq = aggregate_cohort_instance_segmentation(
        case_results, patient_ids=pid_seq, n_bootstrap=500, ci_level=0.95, seed=7
    )
    assert clustered_map == clustered_seq
    assert clustered_map.n_cases == 100
    assert clustered_map.n_patients == 20
    assert clustered_map.f1_score == pytest.approx(unclustered.f1_score)
    assert clustered_map.mean_penalized_instance_dice == pytest.approx(
        unclustered.mean_penalized_instance_dice
    )
    assert clustered_map.f1_score_ci_low is not None
    assert clustered_map.f1_score_ci_high is not None
    assert unclustered.f1_score_ci_low is not None
    assert unclustered.f1_score_ci_high is not None
    assert (clustered_map.f1_score_ci_high - clustered_map.f1_score_ci_low) > (
        unclustered.f1_score_ci_high - unclustered.f1_score_ci_low
    )
    assert clustered_map.mean_penalized_instance_dice_ci_low is not None
    assert clustered_map.mean_penalized_instance_dice_ci_high is not None
    assert unclustered.mean_penalized_instance_dice_ci_low is not None
    assert unclustered.mean_penalized_instance_dice_ci_high is not None
    assert (
        clustered_map.mean_penalized_instance_dice_ci_high
        - clustered_map.mean_penalized_instance_dice_ci_low
    ) > (
        unclustered.mean_penalized_instance_dice_ci_high
        - unclustered.mean_penalized_instance_dice_ci_low
    )
    decoded = json.loads(json.dumps(clustered_map.to_dict(), allow_nan=False))
    assert decoded["n_patients"] == 20

    # Single patient cluster leaves CIs None cleanly.
    single_pat = aggregate_cohort_instance_segmentation(
        [("c0", perfect), ("c1", partial)], patient_ids={"c0": "P0", "c1": "P0"}
    )
    assert single_pat.n_patients == 1
    assert single_pat.f1_score_ci_low is None

    # Validation guards.
    with pytest.raises(InputError, match="missing entry"):
        aggregate_cohort_instance_segmentation([("c0", perfect)], patient_ids={"other": "P0"})
    with pytest.raises(InputError, match="length"):
        aggregate_cohort_instance_segmentation([("c0", perfect)], patient_ids=["P0", "P1"])
    with pytest.raises(InputError, match="scalar string"):
        aggregate_cohort_instance_segmentation([("c0", perfect)], patient_ids="P0")
    with pytest.raises(InputError, match="1D"):
        aggregate_cohort_instance_segmentation(
            [("c0", perfect), ("c1", partial)], patient_ids=np.array("P0")
        )
    with pytest.raises(InputError, match="1D"):
        aggregate_cohort_instance_segmentation(
            [("c0", perfect), ("c1", partial)], patient_ids=np.array([["P0"], ["P1"]])
        )
    with pytest.raises(InputError, match="non-empty string"):
        aggregate_cohort_instance_segmentation([("c0", perfect)], patient_ids=["  "])
    with pytest.raises(InputError, match="Mapping"):
        aggregate_cohort_instance_segmentation(
            [("c0", perfect)],
            patient_ids=123,  # type: ignore[arg-type]
        )
    with pytest.raises(ContractViolationError, match="n_bootstrap"):
        aggregate_cohort_instance_segmentation([("c0", perfect)], n_bootstrap=5)
    with pytest.raises(ContractViolationError, match="seed"):
        aggregate_cohort_instance_segmentation([("c0", perfect)], seed=-1)
    with pytest.raises(ContractViolationError, match="ci_level"):
        aggregate_cohort_instance_segmentation([("c0", perfect)], ci_level=1.0)
