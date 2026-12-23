# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json

import numpy as np
import pytest

from pynumbra.analysis import (
    AttributionLocalizationResult,
    ROIAttributionSummary,
    audit_feature_signals,
    summarize_attribution_by_roi,
)
from pynumbra.core import (
    MultimodalRadiomicsResult,
    SpatialGeometry,
    SpatialImage,
    build_radiomics_feature_table,
    extract_multimodal_radiomics,
    sanitize_identifiers,
)
from pynumbra.errors import ContractViolationError, GeometryError, InputError
from pynumbra.models import (
    ActivationSummary,
    InspectionResult,
    ModelTask,
    PredictionBundle,
)


def _make_geom(shape: tuple[int, int, int] = (8, 8, 8)) -> SpatialGeometry:
    return SpatialGeometry(shape=shape, affine=np.diag([2.0, 1.0, 1.0, 1.0]))


def test_multimodal_radiomics_shape_deduplication_and_audit_pipeline() -> None:
    rng = np.random.default_rng(17)
    geom = _make_geom((8, 8, 8))
    m_main = np.zeros((8, 8, 8), dtype=np.bool_)
    m_main[2:6, 2:6, 2:6] = True
    m_tiny = np.zeros((8, 8, 8), dtype=np.bool_)
    m_tiny[0, 0, 0:3] = True  # Only 3 voxels (< min_voxels=10)

    masks = {
        "roi_main": SpatialImage(array=m_main, geometry=geom, intensity_unit="mask"),
        "roi_tiny": SpatialImage(array=m_tiny, geometry=geom, intensity_unit="mask"),
    }

    records: list[tuple[str, str, MultimodalRadiomicsResult]] = []
    y_list: list[int] = []
    site_list: list[str] = []
    imgs: dict[str, SpatialImage] = {}
    for idx in range(40):
        lbl = idx % 2
        site = "SiteA" if idx < 20 else "SiteB"
        y_list.append(lbl)
        site_list.append(site)
        a_arr = (rng.normal(20.0 + 30.0 * lbl, 8.0, size=(8, 8, 8))).astype(np.float32)
        b_arr = (rng.normal(100.0, 15.0, size=(8, 8, 8))).astype(np.float32)
        imgs = {
            "mod_a": SpatialImage(array=a_arr, geometry=geom, intensity_unit="u1"),
            "mod_b": SpatialImage(array=b_arr, geometry=geom, intensity_unit="u2"),
        }
        res = extract_multimodal_radiomics(
            imgs,
            masks,
            min_voxels=10,
            deduplicate_shape=True,
            include_cross_modality_deltas=True,
        )
        assert isinstance(res, MultimodalRadiomicsResult)
        assert res.skipped_rois == ("roi_tiny",)
        assert any(f.code == "roi_below_min_voxels" for f in res.findings)
        # Shape extracted ONCE per ROI (4 shape features, not 8).
        assert len(res.feature_groups["family:shape"]) == 4
        assert all(
            name.startswith("roi_main__shape_") for name in res.feature_groups["family:shape"]
        )
        assert "family:cross_modality_delta" in res.feature_groups
        records.append((f"S{idx:03d}", f"P{idx:03d}", res))

    # Compare with deduplicate_shape=False (8 shape features across 2 modalities).
    non_dedup = extract_multimodal_radiomics(
        imgs,
        {"roi_main": masks["roi_main"]},
        min_voxels=10,
        deduplicate_shape=False,
    )
    assert len(non_dedup.feature_groups["family:shape"]) == 8

    decoded = json.loads(json.dumps(records[0][2].to_dict(), allow_nan=False))
    assert decoded["skipped_rois"] == ["roi_tiny"]

    table, merged_groups = build_radiomics_feature_table(records)
    assert table.n_samples == 40
    assert "family:first_order" in merged_groups
    audit = audit_feature_signals(
        table,
        y_list,
        site_list,
        feature_groups={"ModA": merged_groups["modality:mod_a"]},
        min_site_samples=10,
        min_stratum_samples=5,
    )
    assert audit.n_samples == 40

    # Misaligned modality geometry fails loudly.
    bad_geom = SpatialGeometry(shape=(8, 8, 8), affine=np.diag([3.0, 1.0, 1.0, 1.0]))
    with pytest.raises(GeometryError, match="affine does not match"):
        extract_multimodal_radiomics(
            {
                "mod_a": imgs["mod_a"],
                "mod_bad": SpatialImage(
                    array=np.zeros((8, 8, 8), dtype=np.float32),
                    geometry=bad_geom,
                    intensity_unit="u1",
                ),
            },
            {"roi_main": masks["roi_main"]},
        )
    with pytest.raises(InputError, match="at least one"):
        build_radiomics_feature_table([])


def test_summarize_attribution_by_roi_3d_and_4d() -> None:
    # 3D known-answer: volume = 100 voxels, ROI has 10 voxels (vol_frac=0.10),
    # holding 0.80 of total abs mass -> enrichment_ratio == 8.0.
    attr_3d = np.full((10, 10), 0.0, dtype=np.float64)
    attr_3d = np.zeros((10, 10, 1), dtype=np.float64)
    attr_3d[0, :, 0] = 8.0  # 10 voxels * 8 = 80
    attr_3d[1, :, 0] = 2.0  # 10 voxels * 2 = 20 (total = 100)
    roi_m = np.zeros((10, 10, 1), dtype=np.bool_)
    roi_m[0, :, 0] = True
    empty_m = np.zeros((10, 10, 1), dtype=np.bool_)

    geom = _make_geom((10, 10, 1))
    res_3d = summarize_attribution_by_roi(
        attr_3d,
        {
            "target": SpatialImage(array=roi_m, geometry=geom, intensity_unit="mask"),
            "empty": empty_m,
        },
    )
    assert isinstance(res_3d, AttributionLocalizationResult)
    by_roi = {r.roi_name: r for r in res_3d.roi_summaries}
    assert isinstance(by_roi["target"], ROIAttributionSummary)
    assert by_roi["target"].volume_fraction == pytest.approx(0.10)
    assert by_roi["target"].abs_mass_fraction == pytest.approx(0.80)
    assert by_roi["target"].enrichment_ratio == pytest.approx(8.0)
    assert by_roi["target"].signed_sum == pytest.approx(80.0)
    assert by_roi["target"].signed_mean == pytest.approx(8.0)
    assert by_roi["empty"].enrichment_ratio is None
    assert dict(res_3d.channel_abs_shares) == {}

    # 4D (C, D, H, W) channel shares sum to 1.0.
    attr_4d = np.zeros((2, 4, 4, 2), dtype=np.float64)
    attr_4d[0, 0, 0, 0] = -3.0
    attr_4d[1, 0, 0, 0] = 1.0
    roi_4d = np.zeros((4, 4, 2), dtype=np.bool_)
    roi_4d[0, 0, 0] = True
    res_4d = summarize_attribution_by_roi(
        attr_4d,
        {"hotspot": roi_4d},
        channel_names=("ch_alpha", "ch_beta"),
    )
    assert res_4d.channel_abs_shares["ch_alpha"] == pytest.approx(0.75)
    assert res_4d.channel_abs_shares["ch_beta"] == pytest.approx(0.25)
    assert sum(res_4d.channel_abs_shares.values()) == pytest.approx(1.0)
    decoded = json.loads(json.dumps(res_4d.to_dict(), allow_nan=False))
    assert decoded["total_abs_attribution"] == pytest.approx(4.0)

    # Zero attribution map emits warning.
    z_res = summarize_attribution_by_roi(np.zeros((4, 4, 2)), {"hotspot": roi_4d})
    assert any(f.code == "zero_attribution_map" for f in z_res.findings)

    with pytest.raises(InputError, match="channel_names length"):
        summarize_attribution_by_roi(attr_4d, {"hotspot": roi_4d}, channel_names=("only_one",))
    with pytest.raises(InputError, match="only valid for 4D"):
        summarize_attribution_by_roi(attr_3d, {"target": roi_m}, channel_names=("a",))


def test_sanitize_identifiers_and_inspection_result_json_safety() -> None:
    sanitized = sanitize_identifiers(["Case 01/A", "  case_02  ", "!!!", "Case 01/A"], prefix="ID_")
    assert sanitized["Case 01/A"] == "Case_01_A"
    assert sanitized["  case_02  "] == "case_02"
    assert sanitized["!!!"] == "ID_item"

    # Collision rejected loudly.
    with pytest.raises(ContractViolationError, match="collision"):
        sanitize_identifiers(["Case A", "Case/A"])
    with pytest.raises(ContractViolationError, match="prefix"):
        sanitize_identifiers(["a"], prefix="_bad")

    # InspectionResult.to_dict() / to_summary_dict() handle non-finite floats safely.
    bundle = PredictionBundle(
        model_name="m",
        task=ModelTask.SEGMENTATION,
        probabilities={"seg": np.full((2, 2, 2), 0.5, dtype=np.float32)},
    )
    act = ActivationSummary(
        layer_name="conv0",
        call_index=0,
        shape=(1, 2, 2, 2),
        dtype="float32",
        nbytes=32,
        mean=float("nan"),
        std=1.0,
        min=-1.0,
        max=float("inf"),
        l2_norm=2.0,
        zero_fraction=0.0,
        nonfinite_count=1,
        channel_means=(0.5, float("nan")),
    )
    insp = InspectionResult(
        prediction=bundle,
        activations=(act,),
        total_captured_nbytes=32,
        total_retained_nbytes=0,
    )
    assert insp.to_summary_dict() == insp.to_dict()
    parsed = json.loads(json.dumps(insp.to_dict(), allow_nan=False))
    assert parsed["activations"][0]["mean"] is None
    assert parsed["activations"][0]["max"] is None
    assert parsed["activations"][0]["channel_means"] == [0.5, None]
