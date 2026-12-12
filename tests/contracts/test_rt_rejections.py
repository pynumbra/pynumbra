# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydicom.uid import generate_uid
from pydicom.valuerep import DSfloat

from fixtures.rt import (
    build_synthetic_rtdose,
    build_synthetic_rtstruct,
    rect_contour_lps,
    save_rt_dataset,
)
from pynumbra.core import SpatialGeometry, SpatialImage, compute_dvh
from pynumbra.errors import (
    ContractViolationError,
    GeometryError,
    InputError,
    MissingMetadataError,
    UnsupportedInputError,
)
from pynumbra.imaging import load_rtdose, load_rtplan, load_rtstruct


def test_rtdose_rejections(tmp_path: Path) -> None:
    arr = np.full((3, 6, 6), 10.0, dtype=np.float64)

    # Non-GY DoseUnits
    ds1 = build_synthetic_rtdose(arr)
    ds1.DoseUnits = "RELATIVE"
    p1 = save_rt_dataset(ds1, tmp_path / "rel.dcm")
    with pytest.raises(UnsupportedInputError, match="DoseUnits"):
        load_rtdose(p1)

    # Missing DoseUnits
    ds2 = build_synthetic_rtdose(arr)
    del ds2["DoseUnits"]
    p2 = save_rt_dataset(ds2, tmp_path / "no_units.dcm")
    with pytest.raises(MissingMetadataError) as exc_info:
        load_rtdose(p2)
    assert exc_info.value.attribute == "DoseUnits"

    # Zero DoseGridScaling
    ds3 = build_synthetic_rtdose(arr)
    ds3.DoseGridScaling = DSfloat(0.0)
    p3 = save_rt_dataset(ds3, tmp_path / "zero_scale.dcm")
    with pytest.raises(InputError, match="positive"):
        load_rtdose(p3)

    # Non-zero first GridFrameOffsetVector
    ds4 = build_synthetic_rtdose(arr, offsets=[5.0, 7.5, 10.0])
    p4 = save_rt_dataset(ds4, tmp_path / "abs_offset.dcm")
    with pytest.raises(UnsupportedInputError, match="Non-zero first"):
        load_rtdose(p4)

    # Irregular GridFrameOffsetVector
    ds5 = build_synthetic_rtdose(arr, offsets=[0.0, 2.5, 6.0])
    p5 = save_rt_dataset(ds5, tmp_path / "irreg.dcm")
    with pytest.raises(GeometryError, match="Irregular"):
        load_rtdose(p5)

    # NumberOfFrames = 1, wrong modality, wrong BitsAllocated, wrong PixelRepresentation
    ds6 = build_synthetic_rtdose(arr[:1], offsets=[0.0])
    p6 = save_rt_dataset(ds6, tmp_path / "one_frame.dcm")
    with pytest.raises(GeometryError, match="at least 2 frames"):
        load_rtdose(p6)

    ds7 = build_synthetic_rtdose(arr)
    ds7.Modality = "CT"
    p7 = save_rt_dataset(ds7, tmp_path / "wrong_mod.dcm")
    with pytest.raises(UnsupportedInputError, match="Expected Modality 'RTDOSE'"):
        load_rtdose(p7)

    with pytest.raises(UnsupportedInputError, match="Expected Modality 'RTSTRUCT'"):
        load_rtstruct(p7)
    with pytest.raises(UnsupportedInputError, match="Expected Modality 'RTPLAN'"):
        load_rtplan(p7)
    with pytest.raises(InputError, match="does not exist"):
        load_rtdose(tmp_path / "nope.dcm")


def test_rtstruct_and_dvh_rejections(tmp_path: Path) -> None:
    arr = np.full((4, 8, 8), 20.0, dtype=np.float64)
    for_a = generate_uid(entropy_srcs=["for-a"])
    for_b = generate_uid(entropy_srcs=["for-b"])

    dose = load_rtdose(
        save_rt_dataset(
            build_synthetic_rtdose(arr, frame_of_reference_uid=for_a), tmp_path / "d.dcm"
        )
    )
    poly = rect_contour_lps(dose.image.geometry, 1, (1.5, 4.5), (1.5, 4.5))

    # Mismatched FrameOfReferenceUID
    s_bad_for = load_rtstruct(
        save_rt_dataset(
            build_synthetic_rtstruct([(1, "PTV", "PTV", [poly])], frame_of_reference_uid=for_b),
            tmp_path / "s_for.dcm",
        )
    )
    with pytest.raises(GeometryError, match="FrameOfReferenceUID mismatch"):
        s_bad_for.rasterize("PTV", dose.image.geometry)

    # Non-planar / oblique contour relative to reference slice plane
    oblique_poly = poly.copy()
    oblique_poly[0, 2] += 1.0
    s_obl = load_rtstruct(
        save_rt_dataset(
            build_synthetic_rtstruct(
                [(1, "PTV", "PTV", [oblique_poly])], frame_of_reference_uid=for_a
            ),
            tmp_path / "s_obl.dcm",
        )
    )
    with pytest.raises(GeometryError, match="co-planar"):
        s_obl.rasterize("PTV", dose.image.geometry)

    # Unsupported ContourGeometricType
    ds_pt = build_synthetic_rtstruct([(1, "PTV", "PTV", [poly])], frame_of_reference_uid=for_a)
    ds_pt.ROIContourSequence[0].ContourSequence[0].ContourGeometricType = "POINT"
    s_pt = load_rtstruct(save_rt_dataset(ds_pt, tmp_path / "s_pt.dcm"))
    with pytest.raises(UnsupportedInputError, match="CLOSED_PLANAR"):
        s_pt.rasterize("PTV", dose.image.geometry)

    # Unknown ROI name
    with pytest.raises(InputError, match="not found"):
        s_pt.get_structure("NO_SUCH_ROI")

    # DVH misaligned affine and empty mask rejections
    shifted_affine = dose.image.geometry.affine.copy()
    shifted_affine[0, 3] += 5.0
    shifted_geom = SpatialGeometry(shape=dose.image.geometry.shape, affine=shifted_affine)
    shifted_mask = SpatialImage(
        array=np.ones(dose.image.geometry.shape, dtype=np.bool_),
        geometry=shifted_geom,
        intensity_unit="mask",
    )
    with pytest.raises(GeometryError, match="misaligned"):
        compute_dvh(dose.image, shifted_mask)

    empty_mask = SpatialImage(
        array=np.zeros(dose.image.geometry.shape, dtype=np.bool_),
        geometry=dose.image.geometry,
        intensity_unit="mask",
    )
    with pytest.raises(ContractViolationError, match="empty"):
        compute_dvh(dose.image, empty_mask, roi_name="Empty")

    # Non-Gy dose, non-boolean mask, invalid bin width, coordinate mismatch, bad queries
    hu_img = SpatialImage(
        array=np.ones(dose.image.geometry.shape, dtype=np.float32),
        geometry=dose.image.geometry,
        intensity_unit="HU",
    )
    ok_mask = SpatialImage(
        array=np.ones(dose.image.geometry.shape, dtype=np.bool_),
        geometry=dose.image.geometry,
        intensity_unit="mask",
    )
    with pytest.raises(ContractViolationError, match="Gy"):
        compute_dvh(hu_img, ok_mask)
    with pytest.raises(ContractViolationError, match="boolean mask"):
        compute_dvh(dose.image, hu_img)
    with pytest.raises(ContractViolationError, match="bin_width_gy"):
        compute_dvh(dose.image, ok_mask, bin_width_gy=0.0)

    ras_mask = SpatialImage(
        array=np.ones(dose.image.geometry.shape, dtype=np.bool_),
        geometry=dose.image.geometry.to_coordinate_system("RAS"),
        intensity_unit="mask",
    )
    with pytest.raises(GeometryError, match="coordinate system"):
        compute_dvh(dose.image, ras_mask)

    dvh = compute_dvh(dose.image, ok_mask, roi_name="Full")
    with pytest.raises(ContractViolationError, match="volume_percent"):
        dvh.dose_at_volume(105.0)
    with pytest.raises(ContractViolationError, match="finite"):
        dvh.volume_at_dose(float("nan"))
