# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydicom.uid import generate_uid

from fixtures.rt import (
    build_synthetic_rtdose,
    build_synthetic_rtplan,
    build_synthetic_rtstruct,
    rect_contour_lps,
    save_rt_dataset,
)
from pynumbra.cli import main
from pynumbra.core import compute_dvh
from pynumbra.imaging import load_rtdose, load_rtplan, load_rtstruct


def test_analytical_uniform_dose_and_dvh(tmp_path: Path) -> None:
    # 6 x 20 x 20 grid at 2.5 x 1.0 x 1.0 mm -> voxel vol = 2.5 mm^3 = 0.0025 cc
    dose_arr = np.full((6, 20, 20), 60.0, dtype=np.float64)
    dose_path = save_rt_dataset(
        build_synthetic_rtdose(dose_arr, pixel_spacing=(1.0, 1.0), slice_spacing=2.5),
        tmp_path / "rtdose.dcm",
    )
    dose = load_rtdose(dose_path)

    # ROI spans slices 1..4 (4 slices) and j in [5..14], i in [4..13] (10x10) => 400 voxels = 1.0 cc
    polys = [
        rect_contour_lps(dose.image.geometry, k, (4.5, 14.5), (3.5, 13.5)) for k in range(1, 5)
    ]
    struct_path = save_rt_dataset(
        build_synthetic_rtstruct([(1, "PTV_60", "PTV", polys)]),
        tmp_path / "rtstruct.dcm",
    )
    rtstruct = load_rtstruct(struct_path)
    mask = rtstruct.rasterize("PTV_60", dose.image.geometry)

    dvh = compute_dvh(dose.image, mask, roi_name="PTV_60", bin_width_gy=0.5)
    assert dvh.voxel_count == 400
    assert dvh.volume_cc == pytest.approx(1.0, abs=1e-9)
    assert dvh.min_gy == pytest.approx(60.0)
    assert dvh.max_gy == pytest.approx(60.0)
    assert dvh.mean_gy == pytest.approx(60.0)
    assert dvh.d98_gy == pytest.approx(60.0)
    assert dvh.d95_gy == pytest.approx(60.0)
    assert dvh.d50_gy == pytest.approx(60.0)
    assert dvh.d2_gy == pytest.approx(60.0)
    assert dvh.volume_at_dose(60.0) == pytest.approx(100.0)
    assert dvh.volume_at_dose(60.0, relative=False) == pytest.approx(1.0)
    assert dvh.volume_at_dose(60.1) == pytest.approx(0.0)


def test_analytical_linear_dose_gradient_dvh(tmp_path: Path) -> None:
    # 5 slices with exact doses [10, 20, 30, 40, 50] Gy
    dose_arr = np.zeros((5, 10, 10), dtype=np.float64)
    for k, val in enumerate((10.0, 20.0, 30.0, 40.0, 50.0)):
        dose_arr[k, :, :] = val
    dose_path = save_rt_dataset(
        build_synthetic_rtdose(dose_arr, pixel_spacing=(1.0, 1.0), slice_spacing=2.0),
        tmp_path / "grad_dose.dcm",
    )
    dose = load_rtdose(dose_path)

    # 4x4 ROI on all 5 slices -> 80 voxels, voxel vol = 2 mm^3 -> 0.160 cc
    polys = [rect_contour_lps(dose.image.geometry, k, (1.5, 5.5), (1.5, 5.5)) for k in range(5)]
    struct_path = save_rt_dataset(
        build_synthetic_rtstruct([(1, "OAR_Grad", "ORGAN", polys)]),
        tmp_path / "grad_struct.dcm",
    )
    mask = load_rtstruct(struct_path).rasterize("OAR_Grad", dose.image.geometry)
    dvh = compute_dvh(dose.image, mask, roi_name="OAR_Grad", bin_width_gy=1.0)

    assert dvh.voxel_count == 80
    assert dvh.volume_cc == pytest.approx(0.16, abs=1e-9)
    assert dvh.mean_gy == pytest.approx(30.0)
    assert dvh.d50_gy == pytest.approx(30.0)
    assert dvh.dose_at_volume(95.0) == pytest.approx(10.0)
    assert dvh.dose_at_volume(2.0) == pytest.approx(50.0)
    assert dvh.volume_at_dose(30.0) == pytest.approx(60.0)
    assert dvh.volume_at_dose(50.0) == pytest.approx(20.0)
    assert dvh.volume_at_dose(10.0) == pytest.approx(100.0)


def test_rtstruct_xor_hole_rasterization(tmp_path: Path) -> None:
    # Inner 2x2 hole has 100 Gy; outer ring has 40 Gy
    dose_arr = np.full((3, 12, 12), 40.0, dtype=np.float64)
    dose_arr[1, 5:7, 5:7] = 100.0
    dose_path = save_rt_dataset(
        build_synthetic_rtdose(dose_arr, pixel_spacing=(1.0, 1.0), slice_spacing=2.0),
        tmp_path / "ring_dose.dcm",
    )
    dose = load_rtdose(dose_path)

    # Outer 6x6 (j,i in 3..8) XOR inner 2x2 hole (j,i in 5..6) -> 36 - 4 = 32 voxels
    outer = rect_contour_lps(dose.image.geometry, 1, (2.5, 8.5), (2.5, 8.5))
    inner = rect_contour_lps(dose.image.geometry, 1, (4.5, 6.5), (4.5, 6.5))
    struct_path = save_rt_dataset(
        build_synthetic_rtstruct([(1, "Ring_OAR", "ORGAN", [outer, inner])]),
        tmp_path / "ring_struct.dcm",
    )
    mask = load_rtstruct(struct_path).rasterize("Ring_OAR", dose.image.geometry)
    dvh = compute_dvh(dose.image, mask, roi_name="Ring_OAR")

    assert dvh.voxel_count == 32
    assert dvh.max_gy == pytest.approx(40.0)
    assert dvh.mean_gy == pytest.approx(40.0)


def test_rtdose_descending_offsets_reordering(tmp_path: Path) -> None:
    dose_arr = np.zeros((4, 6, 6), dtype=np.float64)
    for k in range(4):
        dose_arr[k] = 10.0 * (k + 1)
    # Offsets descending: frame 0 at z=0 (10 Gy), frame 3 at z=-7.5 (40 Gy)
    dose_path = save_rt_dataset(
        build_synthetic_rtdose(
            dose_arr,
            origin=(0.0, 0.0, 0.0),
            offsets=[0.0, -2.5, -5.0, -7.5],
        ),
        tmp_path / "desc_dose.dcm",
    )
    dose = load_rtdose(dose_path)
    assert any(f.code == "rtdose_frames_reordered" for f in dose.findings)
    assert dose.image.geometry.origin[2] == pytest.approx(-7.5)
    assert float(dose.image.array[0, 0, 0]) == pytest.approx(40.0)
    assert float(dose.image.array[3, 0, 0]) == pytest.approx(10.0)


def test_rtplan_cli_and_privacy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dose_arr = np.full((3, 10, 10), 50.0, dtype=np.float64)
    for_uid = generate_uid(entropy_srcs=["rt-cli-frame"])
    dose_ds = build_synthetic_rtdose(dose_arr, frame_of_reference_uid=for_uid)
    dose_ds.PatientName = "SENTINEL_RT_PATIENT"
    dose_ds.PatientID = "SENTINEL_RT_MRN"
    dose_path = save_rt_dataset(dose_ds, tmp_path / "SENTINEL_DOSE.dcm")

    dose = load_rtdose(dose_path)
    poly = rect_contour_lps(dose.image.geometry, 1, (2.5, 6.5), (2.5, 6.5))
    struct_ds = build_synthetic_rtstruct(
        [(1, "CTV", "CTV", [poly])], frame_of_reference_uid=for_uid
    )
    struct_ds.PatientName = "SENTINEL_RT_PATIENT"
    struct_path = save_rt_dataset(struct_ds, tmp_path / "SENTINEL_STRUCT.dcm")

    plan_ds = build_synthetic_rtplan(
        n_fractions=25, prescription_gy=50.0, frame_of_reference_uid=for_uid
    )
    plan_ds.PatientName = "SENTINEL_RT_PATIENT"
    plan_ds.RTPlanLabel = "SENTINEL_PLAN"
    plan_path = save_rt_dataset(plan_ds, tmp_path / "SENTINEL_PLAN.dcm")

    plan = load_rtplan(plan_path)
    assert plan.n_fractions == 25
    assert plan.n_beams == 2
    assert plan.prescription_dose_gy == pytest.approx(50.0)

    outputs: list[str] = []
    for argv in (
        ["rt", "inspect-dose", str(dose_path)],
        ["rt", "inspect-dose", str(dose_path), "--json"],
        ["rt", "inspect-struct", str(struct_path)],
        ["rt", "inspect-struct", str(struct_path), "--json"],
        ["rt", "inspect-plan", str(plan_path)],
        ["rt", "inspect-plan", str(plan_path), "--json"],
        ["rt", "dvh", "--dose", str(dose_path), "--struct", str(struct_path), "--roi", "CTV"],
        [
            "rt",
            "dvh",
            "--dose",
            str(dose_path),
            "--struct",
            str(struct_path),
            "--roi",
            "CTV",
            "--json",
        ],
    ):
        assert main(argv) == 0
        outputs.append(capsys.readouterr().out)

    dvh_json = json.loads(outputs[-1])
    assert dvh_json["voxel_count"] == 16
    assert dvh_json["mean_gy"] == pytest.approx(50.0)

    for text in outputs:
        for secret in (
            "SENTINEL_RT_PATIENT",
            "SENTINEL_RT_MRN",
            "SENTINEL_PLAN",
            "SENTINEL_DOSE",
            for_uid,
        ):
            assert secret not in text
