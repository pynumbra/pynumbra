# SPDX-License-Identifier: Apache-2.0
"""Unit and analytical tests for ADR-0032 PR 1 Tier-1 micro-connectors."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.image import ProcessingStep
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import ContractViolationError, InputError


def _rotation_matrix_z(angle_deg: float) -> np.ndarray:
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def test_spatial_geometry_with_spacing_isotropic_and_anisotropic() -> None:
    affine = np.diag([2.5, 0.5, 0.5, 1.0])
    affine[:3, 3] = [-10.0, 20.0, -30.0]
    geom = SpatialGeometry(
        shape=(10, 40, 60),
        affine=affine,
        axes=("slice", "row", "column"),
        coordinate_system="LPS",
        frame_of_reference_uid="1.2.3.4",
    )

    iso = geom.with_spacing(1.0)
    assert iso.shape == (25, 20, 30)
    assert np.allclose(iso.spacing, (1.0, 1.0, 1.0), atol=1e-12)
    assert np.allclose(iso.origin, geom.origin, atol=1e-12)
    assert np.allclose(iso.direction, geom.direction, atol=1e-12)
    assert iso.axes == geom.axes
    assert iso.coordinate_system == "LPS"
    assert iso.frame_of_reference_uid == "1.2.3.4"

    aniso = geom.with_spacing((2.0, 1.0, 0.25), shape_rounding="round")
    assert aniso.shape == (12, 20, 120)
    assert np.allclose(aniso.spacing, (2.0, 1.0, 0.25), atol=1e-12)

    aniso_ceil = geom.with_spacing((2.0, 1.0, 0.25), shape_rounding="ceil")
    assert aniso_ceil.shape == (13, 20, 120)

    # Origin-anchored upsampling preserves voxel (0, 0, 0) world origin (CA-006).
    up = geom.with_spacing((1.25, 0.5, 0.5))
    assert up.shape == (20, 40, 60)
    assert np.allclose(up.origin, geom.origin, atol=1e-12)
    assert np.allclose(up.index_to_world([0, 0, 0]), geom.index_to_world([0, 0, 0]), atol=1e-12)


def test_spatial_geometry_with_spacing_oblique_and_ceil_tolerance() -> None:
    rot = _rotation_matrix_z(30.0)
    old_spacing = np.array([2.0, 0.75, 0.75], dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rot * old_spacing[None, :]
    affine[:3, 3] = [12.5, -45.0, 100.25]
    geom = SpatialGeometry(
        shape=(10, 40, 40),
        affine=affine,
        axes=("slice", "row", "column"),
        coordinate_system="RAS",
    )

    res = geom.with_spacing((1.0, 1.5, 1.5), shape_rounding="ceil")
    assert res.shape == (20, 20, 20)
    assert res.coordinate_system == "RAS"
    assert np.allclose(res.origin, geom.origin, atol=1e-12)
    assert np.allclose(res.direction, geom.direction, atol=1e-12)
    assert np.allclose(res.spacing, (1.0, 1.5, 1.5), atol=1e-12)
    assert np.allclose(res.index_to_world([0, 0, 0]), geom.index_to_world([0, 0, 0]), atol=1e-12)

    tiny = geom.with_spacing(1000.0)
    assert tiny.shape == (1, 1, 1)


@pytest.mark.parametrize(
    "bad_spacing",
    [
        True,
        False,
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
        (1.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, True, 1.0),
        (1.0, float("nan"), 1.0),
        "1.0",
    ],
)
def test_spatial_geometry_with_spacing_rejects_invalid_inputs(bad_spacing: object) -> None:
    geom = SpatialGeometry(shape=(4, 4, 4), affine=np.eye(4))
    with pytest.raises(ContractViolationError):
        geom.with_spacing(bad_spacing)  # type: ignore[arg-type]


def test_spatial_geometry_with_spacing_rejects_invalid_rounding() -> None:
    geom = SpatialGeometry(shape=(4, 4, 4), affine=np.eye(4))
    with pytest.raises(ContractViolationError, match="shape_rounding"):
        geom.with_spacing(1.0, shape_rounding="floor")  # type: ignore[arg-type]


def test_feature_table_column_mapping_round_trip_and_missingness() -> None:
    columns = {
        "case_id": ["c1", "c2", "c3"],
        "patient_id": ["p1", "p1", "p2"],
        "f_a": [1.5, None, 3.5],
        "f_b": np.array([10.0, np.nan, 30.0], dtype=np.float64),
    }
    step = ProcessingStep(name="source.load", parameters={"rows": 3})
    table = FeatureTable.from_column_mapping(
        columns,
        sample_id_col="case_id",
        patient_id_col="patient_id",
        feature_cols=("f_a", "f_b"),
        modality="clinical",
        units={"f_a": "mm"},
        lineage=(step,),
    )
    assert table.modality == "clinical"
    assert table.sample_ids == ("c1", "c2", "c3")
    assert table.patient_ids == ("p1", "p1", "p2")
    assert table.units["f_a"] == "mm"
    assert len(table.lineage) == 1
    assert math.isnan(float(table.values[1, 0]))
    assert math.isnan(float(table.values[1, 1]))

    exported = table.to_column_dict()
    assert list(exported["sample_id"]) == ["c1", "c2", "c3"]
    assert list(exported["patient_id"]) == ["p1", "p1", "p2"]
    np.testing.assert_allclose(exported["f_a"], [1.5, np.nan, 3.5], equal_nan=True)
    np.testing.assert_allclose(exported["f_b"], [10.0, np.nan, 30.0], equal_nan=True)
    exported["f_a"][0] = -999.0
    assert float(table.values[0, 0]) == 1.5

    fallback = FeatureTable.from_column_mapping(
        {"cid": ["a", "b"], "x": [1, 2]},
        sample_id_col="cid",
        feature_cols=["x"],
    )
    assert fallback.patient_ids == ("a", "b")


def test_feature_table_column_mapping_validation_errors() -> None:
    with pytest.raises(ContractViolationError, match="mapping"):
        FeatureTable.from_column_mapping([], sample_id_col="id", feature_cols=["x"])  # type: ignore[arg-type]
    with pytest.raises(InputError, match="sample_id_col"):
        FeatureTable.from_column_mapping({"x": [1]}, sample_id_col="id", feature_cols=["x"])
    with pytest.raises(ContractViolationError, match="sample_id_col"):
        FeatureTable.from_column_mapping({"x": [1]}, sample_id_col=" ", feature_cols=["x"])
    with pytest.raises(ContractViolationError, match="feature_cols"):
        FeatureTable.from_column_mapping(
            {"id": ["a"], "x": [1]}, sample_id_col="id", feature_cols="x"
        )
    with pytest.raises(InputError, match="feature column"):
        FeatureTable.from_column_mapping({"id": ["a"]}, sample_id_col="id", feature_cols=["x"])
    with pytest.raises(InputError, match="patient_id_col"):
        FeatureTable.from_column_mapping(
            {"id": ["a"], "x": [1]},
            sample_id_col="id",
            patient_id_col="pid",
            feature_cols=["x"],
        )
    with pytest.raises(ContractViolationError, match="at least one row"):
        FeatureTable.from_column_mapping(
            {"id": [], "x": []}, sample_id_col="id", feature_cols=["x"]
        )
    with pytest.raises(ContractViolationError, match="boolean"):
        FeatureTable.from_column_mapping(
            {"id": ["a", "b"], "x": np.array([True, False])},
            sample_id_col="id",
            feature_cols=["x"],
        )
    with pytest.raises(ContractViolationError, match="boolean"):
        FeatureTable.from_column_mapping(
            {"id": ["a", "b"], "x": [1.0, True]},
            sample_id_col="id",
            feature_cols=["x"],
        )
    with pytest.raises(ContractViolationError, match="string"):
        FeatureTable.from_column_mapping(
            {"id": ["a", "b"], "x": [1.0, "bad"]},
            sample_id_col="id",
            feature_cols=["x"],
        )
    with pytest.raises(ContractViolationError, match="length"):
        FeatureTable.from_column_mapping(
            {"id": ["a", "b"], "x": [1.0]},
            sample_id_col="id",
            feature_cols=["x"],
        )
    with pytest.raises(ContractViolationError, match="1D"):
        FeatureTable.from_column_mapping(
            {"id": [["a"], ["b"]], "x": [1.0, 2.0]},
            sample_id_col="id",
            feature_cols=["x"],
        )
    with pytest.raises(ContractViolationError, match="non-empty string"):
        FeatureTable.from_column_mapping(
            {"id": ["a", None], "x": [1.0, 2.0]},
            sample_id_col="id",
            feature_cols=["x"],
        )
    with pytest.raises(ContractViolationError, match="not numeric"):
        FeatureTable.from_column_mapping(
            {"id": ["a"], "x": [object()]},
            sample_id_col="id",
            feature_cols=["x"],
        )
    with pytest.raises(ContractViolationError, match="length"):
        FeatureTable.from_column_mapping(
            {"id": ["a", "b"], "pid": ["p1"], "x": [1.0, 2.0]},
            sample_id_col="id",
            patient_id_col="pid",
            feature_cols=["x"],
        )

    collision = FeatureTable(
        modality="m",
        sample_ids=("c1",),
        patient_ids=("p1",),
        feature_names=("sample_id",),
        values=np.array([[1.0]]),
    )
    with pytest.raises(ContractViolationError, match="reserved keys"):
        collision.to_column_dict()
