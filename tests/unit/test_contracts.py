# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import pytest

from fixtures.dicom import copy_pydicom_ct_small
from pynumbra.core import (
    CaseRef,
    Finding,
    GeometryTolerance,
    ProcessingStep,
    SpatialGeometry,
    SpatialImage,
    lps_to_ras_points,
)
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.imaging import SyntheticCTSpec, phantom_stored_values, write_synthetic_ct_series
from pynumbra.imaging.dicom_geometry import slice_normal, stack_affine, validate_orientation


def test_geometry_contract_validation_errors() -> None:
    valid_affine = np.diag([2.5, 0.8, 0.6, 1.0])

    with pytest.raises(ContractViolationError, match="shape"):
        SpatialGeometry(shape=(0, 4, 4), affine=valid_affine)

    with pytest.raises(ContractViolationError, match="shape"):
        SpatialGeometry(shape=cast(Any, (True, 4, 4)), affine=valid_affine)

    with pytest.raises(ContractViolationError, match="axes"):
        SpatialGeometry(shape=(2, 3, 4), affine=valid_affine, axes=("a", "a", "b"))

    with pytest.raises(ContractViolationError, match="coordinate_system"):
        SpatialGeometry(
            shape=(2, 3, 4),
            affine=valid_affine,
            coordinate_system=cast(Any, "XYZ"),
        )

    bad_nan = valid_affine.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ContractViolationError, match="finite"):
        SpatialGeometry(shape=(2, 3, 4), affine=bad_nan)

    bad_row = valid_affine.copy()
    bad_row[3, 0] = 0.5
    with pytest.raises(ContractViolationError, match="last row"):
        SpatialGeometry(shape=(2, 3, 4), affine=bad_row)

    singular = valid_affine.copy()
    singular[2, 2] = 0.0
    with pytest.raises(ContractViolationError, match="singular"):
        SpatialGeometry(shape=(2, 3, 4), affine=singular)


def test_tolerance_validation() -> None:
    with pytest.raises(ContractViolationError, match="position_mm"):
        GeometryTolerance(position_mm=0.0)
    with pytest.raises(ContractViolationError, match="orientation"):
        GeometryTolerance(orientation=float("nan"))


def test_geometry_roundtrip_and_lps_ras_and_orientation() -> None:
    # Axial identity: slice->+Z(S), row->+Y(P), col->+X(L)
    affine = np.array(
        [
            [0.0, 0.0, 0.8, -100.0],
            [0.0, 0.5, 0.0, -50.0],
            [3.0, 0.0, 0.0, 20.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    geom = SpatialGeometry(shape=(5, 4, 3), affine=affine)
    assert geom.orientation_codes == "SPL"
    assert geom.spacing == pytest.approx((3.0, 0.5, 0.8))
    assert geom.max_obliquity_deg == pytest.approx(0.0)

    world = geom.index_to_world([4, 2, 1])
    assert world == pytest.approx([-99.2, -49.0, 32.0])
    assert geom.world_to_index(world) == pytest.approx([4.0, 2.0, 1.0])

    # Batch round-trip
    indices = np.array([[0, 0, 0], [4, 2, 1], [1.5, 2.5, 0.25]])
    pts = geom.index_to_world(indices)
    assert pts.shape == (3, 3)
    assert geom.world_to_index(pts) == pytest.approx(indices)

    # LPS <-> RAS literal point conversion
    ras_pt = lps_to_ras_points([-99.2, -49.0, 32.0])
    assert ras_pt == pytest.approx([99.2, 49.0, 32.0])
    assert lps_to_ras_points(ras_pt) == pytest.approx([-99.2, -49.0, 32.0])

    ras_geom = geom.to_coordinate_system("RAS")
    assert ras_geom.coordinate_system == "RAS"
    # Anatomical orientation of the voxel axes is invariant to LPS vs RAS basis choice.
    assert ras_geom.orientation_codes == "SPL"
    assert ras_geom.index_to_world([4, 2, 1]) == pytest.approx([99.2, 49.0, 32.0])
    assert ras_geom.to_coordinate_system("LPS").index_to_world([4, 2, 1]) == pytest.approx(
        [-99.2, -49.0, 32.0]
    )

    # Immutability of exposed arrays
    with pytest.raises(ValueError, match="read-only"):
        geom.affine[0, 0] = 999.0


def test_geometry_obliquity() -> None:
    theta = math.radians(30.0)
    affine = np.eye(4, dtype=np.float64)
    # Rotate slice & row axes by 30 degrees around column axis
    affine[0, 0] = math.cos(theta)
    affine[1, 0] = math.sin(theta)
    affine[0, 1] = -math.sin(theta)
    affine[1, 1] = math.cos(theta)
    geom = SpatialGeometry(shape=(2, 2, 2), affine=affine)
    assert geom.max_obliquity_deg == pytest.approx(30.0, abs=1e-9)


def test_spatial_image_freezes_view_without_mutating_caller_array() -> None:
    arr = np.zeros((2, 3, 4), dtype=np.float32)
    geom = SpatialGeometry(shape=(2, 3, 4), affine=np.eye(4))
    step = ProcessingStep(name="test.step", parameters={"alpha": 1.5, "tags": ["a"]})
    img = SpatialImage(array=arr, geometry=geom, intensity_unit="HU", lineage=(step,))

    assert arr.flags.writeable is True
    assert img.array.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        img.array[0, 0, 0] = 42.0

    assert step.to_dict() == {"name": "test.step", "parameters": {"alpha": 1.5, "tags": ["a"]}}

    with pytest.raises(ContractViolationError, match="3D"):
        SpatialImage(array=np.zeros((3, 4)), geometry=geom, intensity_unit="HU")

    with pytest.raises(ContractViolationError, match="match"):
        SpatialImage(array=np.zeros((2, 3, 5)), geometry=geom, intensity_unit="HU")


def test_case_ref_and_finding_contracts() -> None:
    ref = CaseRef(case_id="CASE-001", timepoint="tp_01", lesion_id="L1.a")
    assert ref.to_dict() == {"case_id": "CASE-001", "timepoint": "tp_01", "lesion_id": "L1.a"}

    for bad in ("", "CASE 01", "Doe^John", "-bad", "a" * 65, "2026/12/11"):
        with pytest.raises(ContractViolationError):
            CaseRef(case_id=bad)

    finding = Finding(code="pixel_padding_present", message="Padded voxels found.", severity="info")
    assert finding.to_dict() == {
        "code": "pixel_padding_present",
        "severity": "info",
        "message": "Padded voxels found.",
    }


def test_pydicom_ct_small_inplane_mapping(tmp_path) -> None:
    _, ds = copy_pydicom_ct_small(tmp_path)
    iop = [float(v) for v in ds.ImageOrientationPatient]
    ipp = np.array([float(v) for v in ds.ImagePositionPatient], dtype=np.float64)
    ps = (float(ds.PixelSpacing[0]), float(ds.PixelSpacing[1]))
    rows, cols = int(ds.Rows), int(ds.Columns)

    row_dir, col_dir = validate_orientation(iop, GeometryTolerance())
    normal = slice_normal(row_dir, col_dir)
    affine = stack_affine(
        row_dir=row_dir,
        col_dir=col_dir,
        pixel_spacing_rc=ps,
        first_ipp=ipp,
        slice_spacing=1.0,
        normal=normal,
    )
    geom = SpatialGeometry(shape=(1, rows, cols), affine=affine)

    # Pixel (k=0, row=127, col=127) -> IPP + 127 * 0.661468 * (X + Y)
    world_last = geom.index_to_world([0, rows - 1, cols - 1])
    assert world_last == pytest.approx([-74.129367, -95.029361, -75.699997], abs=1e-6)


def test_synthetic_spec_validation_and_uint16_phantom(tmp_path) -> None:
    u16_spec = SyntheticCTSpec(
        shape=(4, 16, 16),
        rescale_intercept=0.0,
        rescale_slope=1.0,
        pixel_representation=0,
        rescale_type="HU",
    )
    with pytest.raises(ContractViolationError, match="uint16"):
        phantom_stored_values(u16_spec)

    ok_u16 = SyntheticCTSpec(
        shape=(4, 16, 16),
        rescale_intercept=-1024.0,
        rescale_slope=1.0,
        pixel_representation=0,
        rescale_type="HU",
    )
    vals = phantom_stored_values(ok_u16)
    assert vals.dtype == np.uint16
    assert int(np.min(vals)) == 24

    with pytest.raises(ContractViolationError, match="shape"):
        SyntheticCTSpec(shape=(0, 4, 4))
    with pytest.raises(ContractViolationError, match="pixel_spacing"):
        SyntheticCTSpec(pixel_spacing=(0.0, 1.0))
    with pytest.raises(ContractViolationError, match="slice_spacing"):
        SyntheticCTSpec(slice_spacing=0.0)
    with pytest.raises(ContractViolationError, match="rescale_slope"):
        SyntheticCTSpec(rescale_slope=0.0)
    with pytest.raises(ContractViolationError, match="pixel_representation"):
        SyntheticCTSpec(pixel_representation=2)

    out_dir = tmp_path / "nonempty"
    out_dir.mkdir()
    (out_dir / "existing.txt").write_text("x", encoding="utf-8")
    with pytest.raises(InputError, match="empty"):
        write_synthetic_ct_series(out_dir, ok_u16)
