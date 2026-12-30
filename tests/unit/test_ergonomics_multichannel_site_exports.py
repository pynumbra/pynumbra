# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib
import json
import types
from typing import Any, Literal

import numpy as np
import pytest

import pynumbra
from pynumbra import (
    AuditReport,
    CaseManifest,
    CaseMetricRecord,
    CaseRecord,
    CaseRef,
    FeatureTable,
    Finding,
    ModelTask,
    MonaiBundleAdapter,
    MonaiSlidingWindowAdapter,
    MultimodalCase,
    NNUNetV2Adapter,
    ProcessingStep,
    PyTorchModelAdapter,
    SpatialGeometry,
    SpatialImage,
    TabularCohort,
    TargetSpec,
    aggregate_cohort_metrics,
    build_audit_report,
    integrated_gradients,
    load_cohort_csv,
    run_occlusion_intervention,
    write_audit_report_csv_dir,
    write_audit_report_json,
    write_audit_report_markdown,
)
from pynumbra.analysis.attribution import IntegratedGradientsPlugin
from pynumbra.analysis.contracts import AnalysisRequest
from pynumbra.analysis.interventions import OcclusionInterventionPlugin
from pynumbra.errors import ContractViolationError, GeometryError, InputError


def _make_geom(
    shape: tuple[int, int, int] = (2, 3, 4),
    *,
    spacing: tuple[float, float, float] = (2.0, 1.5, 1.0),
    origin: tuple[float, float, float] = (10.0, -5.0, 3.0),
    axes: tuple[str, str, str] = ("slice", "row", "column"),
    coordinate_system: Literal["LPS", "RAS"] = "LPS",
) -> SpatialGeometry:
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0], affine[1, 1], affine[2, 2] = spacing
    affine[:3, 3] = origin
    return SpatialGeometry(
        shape=shape,
        affine=affine,
        axes=axes,
        coordinate_system=coordinate_system,
    )


def _make_four_channel_case() -> tuple[MultimodalCase, dict[str, SpatialImage], SpatialGeometry]:
    geom = _make_geom((2, 3, 4))
    modalities = ("t1", "t1c", "t2", "flair")
    images: dict[str, SpatialImage] = {}
    for ch_idx, mod in enumerate(modalities):
        arr = np.full((2, 3, 4), fill_value=float(ch_idx + 1), dtype=np.float32)
        arr[0, 1, 2] = float(10 * (ch_idx + 1))
        arr[1, 2, 1] = float(5 * (ch_idx + 1))
        images[mod] = SpatialImage(array=arr, geometry=geom, intensity_unit="a.u.")
    table = FeatureTable(
        modality="clinical",
        sample_ids=("CASE_01",),
        patient_ids=("PAT_01",),
        feature_names=("age",),
        values=np.array([[60.0]], dtype=np.float64),
    )
    case = MultimodalCase(
        case=CaseRef(case_id="CASE_01"),
        expected_modalities=(*modalities, "missing_pet", "clinical"),
        images=images,
        tables={"clinical": table},
    )
    return case, images, geom


class _LinearConv3dStub:
    """Stub nnU-Net predictor returning foreground mask and bounded probability map."""

    def __init__(self, weights: tuple[float, float, float, float]) -> None:
        self.weights = np.asarray(weights, dtype=np.float32)
        self.last_input: np.ndarray | None = None
        self.last_spacing: tuple[float, float, float] | None = None

    def predict_single_npy_array(
        self,
        input_image: Any,
        image_properties: Any,
        segmentation_previous_stage: Any = None,
        output_file_truncated: Any = None,
        save_or_return_probabilities: bool = False,
    ) -> Any:
        del segmentation_previous_stage, output_file_truncated
        arr = np.asarray(input_image, dtype=np.float32)
        self.last_input = arr.copy()
        sp = image_properties["spacing"]
        self.last_spacing = (float(sp[0]), float(sp[1]), float(sp[2]))
        weighted = np.tensordot(self.weights, arr, axes=([0], [0]))
        labels = (weighted > 0.5).astype(np.int32)
        if save_or_return_probabilities:
            prob = np.clip(weighted / 1000.0, 0.0, 1.0).astype(np.float32)
            return labels, prob[np.newaxis, ...]
        return labels


def test_aud35a_multimodal_case_stack_images_and_validations() -> None:
    case, images, geom = _make_four_channel_case()
    stacked, shared_geom = case.stack_images(("t1", "t1c", "t2", "flair"))
    assert stacked.shape == (4, 2, 3, 4)
    assert stacked.dtype == np.float32
    assert stacked.flags.c_contiguous is True
    assert shared_geom.shape == geom.shape
    assert np.allclose(shared_geom.affine, geom.affine)
    for idx, mod in enumerate(("t1", "t1c", "t2", "flair")):
        assert np.array_equal(stacked[idx], images[mod].array)

    # Channel order follows caller specification.
    reordered, _ = case.stack_images(("flair", "t1"))
    assert np.array_equal(reordered[0], images["flair"].array)
    assert np.array_equal(reordered[1], images["t1"].array)

    # Existing MultimodalCase methods remain intact.
    assert case.present_modalities == ("t1", "t1c", "t2", "flair", "clinical")
    assert case.missing_modalities == ("missing_pet",)
    assert case.has_modality("t1") is True
    ablated = case.with_ablated_modalities(("t2",))
    assert ablated.has_modality("t2") is False
    assert case.summary()["image_shapes"]["t1"] == [2, 3, 4]

    # Small affine drift within affine_atol passes; drift beyond fails.
    drifted_geom = _make_geom((2, 3, 4), origin=(10.0 + 5e-5, -5.0, 3.0))
    drifted_case = MultimodalCase(
        case=CaseRef(case_id="CASE_02"),
        expected_modalities=("t1", "t2"),
        images={
            "t1": images["t1"],
            "t2": SpatialImage(
                array=images["t2"].array, geometry=drifted_geom, intensity_unit="a.u."
            ),
        },
    )
    ok_arr, _ = drifted_case.stack_images(("t1", "t2"), affine_atol=1e-4)
    assert ok_arr.shape == (2, 2, 3, 4)
    with pytest.raises(GeometryError, match="affine"):
        drifted_case.stack_images(("t1", "t2"), affine_atol=1e-5)

    # Invalid modalities / affine_atol / missing / tabular / mismatched geometry.
    for non_seq in ("t1", {"t1", "t2"}, {"t1": 1, "t2": 2}, (m for m in ("t1", "t2"))):
        with pytest.raises(ContractViolationError, match="ordered sequence"):
            case.stack_images(non_seq)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="at least one"):
        case.stack_images(())
    with pytest.raises(ContractViolationError, match="duplicate"):
        case.stack_images(("t1", "t1"))
    with pytest.raises(ContractViolationError, match="Unknown modality"):
        case.stack_images(("t1", "ct"))
    with pytest.raises(ContractViolationError, match="tabular FeatureTable"):
        case.stack_images(("t1", "clinical"))
    with pytest.raises(InputError, match="Missing image modality"):
        case.stack_images(("t1", "missing_pet"))
    for bad_atol in (-1e-4, float("nan"), float("inf"), True, "1e-4"):
        with pytest.raises(ContractViolationError, match="affine_atol"):
            case.stack_images(("t1", "t2"), affine_atol=bad_atol)  # type: ignore[arg-type]

    # Mismatched shape, axes, coordinate_system.
    for bad_geom, match in (
        (_make_geom((2, 3, 5)), "geometry"),
        (_make_geom((2, 3, 4), axes=("row", "slice", "column")), "geometry"),
        (_make_geom((2, 3, 4), coordinate_system="RAS"), "coordinate_system"),
    ):
        mismatch_case = MultimodalCase(
            case=CaseRef(case_id="CASE_03"),
            expected_modalities=("t1", "t2"),
            images={
                "t1": images["t1"],
                "t2": SpatialImage(
                    array=np.zeros(bad_geom.shape, dtype=np.float32),
                    geometry=bad_geom,
                    intensity_unit="a.u.",
                ),
            },
        )
        with pytest.raises(GeometryError, match=match):
            mismatch_case.stack_images(("t1", "t2"))


def test_aud35bc_multichannel_roundtrip_all_3d_adapters_and_analysis() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")

    case, images, geom = _make_four_channel_case()
    modalities = ("t1", "t1c", "t2", "flair")
    stacked_4d, shared_geom = case.stack_images(modalities)
    img_seq = [images[m] for m in modalities]
    img_map = {m: images[m] for m in modalities}
    assert shared_geom.shape == geom.shape

    weights = (1.0, 2.0, -1.0, 0.5)

    class Linear4To1(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv3d(4, 1, kernel_size=1, bias=False)
            with torch.no_grad():
                w = torch.tensor(weights, dtype=torch.float32).view(1, 4, 1, 1, 1)
                self.conv.weight.copy_(w)

        def forward(self, x: Any) -> Any:
            return self.conv(x)

    module = Linear4To1()
    pt_adapter = PyTorchModelAdapter(
        module,
        name="pt-4ch",
        task=ModelTask.SEGMENTATION,
        output_name="logits",
        output_kind="logits",
    )
    monai_sw = MonaiSlidingWindowAdapter(
        module,
        name="monai-sw-4ch",
        roi_size=(2, 2, 2),
        overlap=0.0,
        output_name="logits",
        output_kind="logits",
    )
    monai_bundle = MonaiBundleAdapter(
        module,
        name="monai-bundle-4ch",
        output_name="logits",
        output_kind="logits",
    )
    nnunet_stub = _LinearConv3dStub(weights)
    nnunet_adapter = NNUNetV2Adapter(
        nnunet_stub,
        name="nnunet-4ch",
        return_probabilities=True,
        output_name="probabilities",
    )

    expected_logits = np.tensordot(
        np.asarray(weights, dtype=np.float32), stacked_4d, axes=([0], [0])
    )

    # PyTorchModelAdapter: 4D array, Sequence, Mapping + inspect + input_gradient.
    pt_arr = pt_adapter.predict(stacked_4d)
    pt_seq = pt_adapter.predict(img_seq)
    pt_map = pt_adapter.predict(img_map)
    assert pt_arr.geometry is None
    assert pt_seq.geometry is geom
    assert pt_map.geometry is geom
    for bundle in (pt_arr, pt_seq, pt_map):
        assert np.allclose(bundle.logits["logits"][0, 0], expected_logits, atol=1e-5)

    insp_seq = pt_adapter.inspect(img_seq, layers=("conv",), retain_arrays=True)
    assert insp_seq.prediction.geometry is geom
    assert insp_seq.activations[0].shape == (1, 1, 2, 3, 4)

    target = TargetSpec(output_name="logits", source="logits", class_index=0, reduction="mean")
    grad_map = pt_adapter.input_gradient(img_map, target)
    assert grad_map.prediction.geometry is geom
    assert grad_map.input_gradient.shape == (4, 2, 3, 4)
    n_vox = float(2 * 3 * 4)
    for ch_idx, w_val in enumerate(weights):
        assert np.allclose(grad_map.input_gradient[ch_idx], w_val / n_vox, atol=1e-6)

    # MonaiSlidingWindowAdapter & MonaiBundleAdapter: 4D array, Sequence, Mapping.
    for adapter in (monai_sw, monai_bundle):
        b_arr = adapter.predict(stacked_4d)
        b_seq = adapter.predict(img_seq)
        b_map = adapter.predict(img_map)
        assert b_arr.geometry is None
        assert b_seq.geometry is geom
        assert b_map.geometry is geom
        for bundle in (b_arr, b_seq, b_map):
            assert np.allclose(bundle.logits["logits"][0, 0], expected_logits, atol=1e-5)

    # Geometry dropped if spatial output shape changes.
    class Pooling4To1(torch.nn.Module):
        def forward(self, x: Any) -> Any:
            return x[:, :1, :1, :1, :1]

    pool_bundle = MonaiBundleAdapter(Pooling4To1(), name="pool-4ch", output_name="logits")
    assert pool_bundle.predict(img_seq).geometry is None

    # NNUNetV2Adapter roundtrip with spacing=None via Sequence and Mapping.
    nn_seq = nnunet_adapter.predict(img_seq)
    nn_map = nnunet_adapter.predict(img_map)
    assert nn_seq.geometry is geom
    assert nn_map.geometry is geom
    expected_prob = np.clip(expected_logits / 1000.0, 0.0, 1.0)
    assert np.allclose(nn_seq.probabilities["probabilities"][0], expected_prob, atol=1e-6)
    assert np.allclose(nn_map.probabilities["probabilities"][0], expected_prob, atol=1e-6)

    # Analytical occlusion intervention with per-channel fill_value across all 4 adapters.
    mask = np.zeros((2, 3, 4), dtype=np.bool_)
    mask[0, 1, 2] = True
    mask[1, 2, 1] = True
    fills = (0.0, -2.0, 3.0, 4.0)

    occ_arr = stacked_4d.copy()
    for ch_idx, fill_val in enumerate(fills):
        occ_arr[ch_idx][mask] = fill_val
    occ_logits = np.tensordot(np.asarray(weights, dtype=np.float32), occ_arr, axes=([0], [0]))
    exact_delta = float(np.mean(occ_logits) - np.mean(expected_logits))

    for adapter in (pt_adapter, monai_sw, monai_bundle):
        res_seq = run_occlusion_intervention(
            adapter, img_seq, target, mask, fill_value=fills, matched_random_controls=2, seed=7
        )
        res_map = run_occlusion_intervention(adapter, img_map, target, mask, fill_value=fills)
        res_4d = run_occlusion_intervention(adapter, stacked_4d, target, mask, fill_value=fills)
        for res in (res_seq, res_map, res_4d):
            assert res.metrics["baseline_target"] == pytest.approx(
                float(np.mean(expected_logits)), abs=1e-5
            )
            assert res.metrics["occluded_target"] == pytest.approx(
                float(np.mean(occ_logits)), abs=1e-5
            )
            assert res.metrics["target_delta"] == pytest.approx(exact_delta, abs=1e-5)
            assert res.request.parameters["fill_value"] == list(fills)
            assert res.request.baseline_description == f"per_channel:{list(fills)}"
        assert "delta_vs_control" in res_seq.metrics

    # Full-shape 4D mask with per-channel fill_value.
    mask_4d = np.zeros((4, 2, 3, 4), dtype=np.bool_)
    mask_4d[1, 0, 1, 2] = True
    mask_4d[2, 1, 2, 1] = True
    occ_4d = stacked_4d.copy()
    occ_4d[1, 0, 1, 2] = fills[1]
    occ_4d[2, 1, 2, 1] = fills[2]
    expected_4d_delta = float(
        np.mean(np.tensordot(np.asarray(weights, dtype=np.float32), occ_4d, axes=([0], [0])))
        - np.mean(expected_logits)
    )
    res_mask4d = run_occlusion_intervention(pt_adapter, img_map, target, mask_4d, fill_value=fills)
    assert res_mask4d.metrics["target_delta"] == pytest.approx(expected_4d_delta, abs=1e-5)

    # NNUNetV2Adapter occlusion intervention with per-channel fill_value (spacing=None!).
    nn_target = TargetSpec(
        output_name="probabilities", source="probabilities", class_index=0, reduction="mean"
    )
    nn_occ = run_occlusion_intervention(nnunet_adapter, img_map, nn_target, mask, fill_value=fills)
    occ_prob = np.clip(occ_logits / 1000.0, 0.0, 1.0)
    assert nn_occ.metrics["target_delta"] == pytest.approx(
        float(np.mean(occ_prob) - np.mean(expected_prob)), abs=1e-6
    )

    # Plugin wrapper supports list fill_value in request.parameters.
    plugin_req = AnalysisRequest(
        method="intervention.occlusion",
        target=target,
        parameters={"fill_value": list(fills)},
    )
    plugin_res = OcclusionInterventionPlugin().run(
        pt_adapter, img_seq, plugin_req, occlusion_mask=mask
    )
    assert plugin_res.metrics["target_delta"] == pytest.approx(exact_delta, abs=1e-5)

    # Integrated Gradients exact analytical check for Sequence, Mapping, and 4D baseline.
    baseline_4d = np.full_like(stacked_4d, 0.5, dtype=np.float32)
    ig_seq = integrated_gradients(pt_adapter, img_seq, target, baseline=baseline_4d, steps=16)
    ig_map = integrated_gradients(pt_adapter, img_map, target, baseline=baseline_4d, steps=16)
    ig_plugin = IntegratedGradientsPlugin().run(
        pt_adapter,
        img_map,
        AnalysisRequest(
            method="attribution.integrated_gradients", target=target, parameters={"steps": 8}
        ),
    )
    assert ig_plugin.spatial_map is not None
    assert ig_plugin.spatial_map.shape == (4, 2, 3, 4)

    for ig_res in (ig_seq, ig_map):
        assert ig_res.spatial_map is not None
        assert ig_res.spatial_map.shape == (4, 2, 3, 4)
        for ch_idx, w_val in enumerate(weights):
            expected_ch_ig = (stacked_4d[ch_idx] - baseline_4d[ch_idx]) * (w_val / n_vox)
            assert np.allclose(ig_res.spatial_map[ch_idx], expected_ch_ig, atol=1e-5)
        assert ig_res.metrics["convergence_delta"] < 1e-5
        assert not ig_res.warnings


def test_aud35b_invalid_multichannel_and_fill_value_rejections() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")

    _, images, _ = _make_four_channel_case()
    bad_geom = _make_geom((2, 3, 4), origin=(99.0, 0.0, 0.0))
    bad_img = SpatialImage(array=images["t1"].array, geometry=bad_geom, intensity_unit="a.u.")
    img_seq = [images["t1"], images["t1c"]]
    misaligned_seq = [images["t1"], bad_img]
    misaligned_map = {"a": images["t1"], "b": bad_img}

    class IdModule(torch.nn.Module):
        def forward(self, x: Any) -> Any:
            return x[:, :1]

    pt = PyTorchModelAdapter(
        IdModule(), name="pt-id", task=ModelTask.SEGMENTATION, output_name="out"
    )
    sw = MonaiSlidingWindowAdapter(IdModule(), name="sw-id", roi_size=(2, 2, 2), output_name="out")
    mb = MonaiBundleAdapter(IdModule(), name="mb-id", output_name="out")
    target = TargetSpec(output_name="out", source="logits", class_index=0, reduction="mean")
    mask = np.zeros((2, 3, 4), dtype=np.bool_)
    mask[0, 0, 0] = True

    for adapter in (pt, sw, mb):
        with pytest.raises(InputError, match="at least one"):
            adapter.predict([])
        with pytest.raises(InputError, match="at least one"):
            adapter.predict({})
        with pytest.raises(ContractViolationError, match="non-empty strings"):
            adapter.predict({" ": images["t1"]})
        with pytest.raises(ContractViolationError, match="SpatialImage"):
            adapter.predict([images["t1"], np.zeros((2, 3, 4), dtype=np.float32)])  # type: ignore[list-item]
        with pytest.raises(GeometryError, match="affine"):
            adapter.predict(misaligned_seq)
        with pytest.raises(GeometryError, match="affine"):
            adapter.predict(misaligned_map)

    with pytest.raises(InputError, match=r"3D .* 4D .* 5D"):
        sw.predict(np.zeros((2, 3), dtype=np.float32))
    with pytest.raises(InputError, match=r"3D .* 4D .* 5D"):
        mb.predict(np.zeros((2, 3), dtype=np.float32))

    # Occlusion fill_value validation.
    for bad_fill in (
        (),
        (1.0,),
        (1.0, 2.0, 3.0),
        (1.0, float("nan")),
        (1.0, float("inf")),
        (1.0, True),
        True,
        "zero",
        float("nan"),
    ):
        with pytest.raises(ContractViolationError, match="fill_value"):
            run_occlusion_intervention(pt, img_seq, target, mask, fill_value=bad_fill)  # type: ignore[arg-type]

    # Analysis geometry validation.
    with pytest.raises(GeometryError, match="affine"):
        run_occlusion_intervention(pt, misaligned_seq, target, mask)
    with pytest.raises(GeometryError, match="affine"):
        integrated_gradients(pt, misaligned_map, target, steps=2)

    # Verify 5D per-channel fill_value works cleanly.
    arr_5d = np.ones((1, 2, 2, 3, 4), dtype=np.float32)
    res_5d = run_occlusion_intervention(pt, arr_5d, target, mask, fill_value=(5.0, 9.0))
    assert res_5d.metrics["baseline_target"] == pytest.approx(1.0)
    assert res_5d.metrics["occluded_target"] == pytest.approx((5.0 + 23.0) / 24.0, abs=1e-6)


def test_aud36_site_id_propagation_distinctness_and_serialization() -> None:
    case_records = [
        CaseRecord(
            case_id="C01",
            patient_id="PAT_RAW_01",
            timepoint="tp01",
            lesion_id="L1",
            site_id="site_A",
        ),
        CaseRecord(
            case_id="C02",
            patient_id="PAT_RAW_02",
            timepoint="tp01",
            site_id="site_A",
        ),
        CaseRecord(
            case_id="C03",
            patient_id="PAT_RAW_03",
            site_id="site_B",
        ),
        CaseRecord(
            case_id="C04",
            patient_id="PAT_RAW_04",
            site_id="site_B",
        ),
        CaseRecord(
            case_id="C05",
            patient_id="PAT_RAW_05",
            site_id="site_B",
        ),
    ]
    metric_records = [
        CaseMetricRecord.from_case_record(case_records[0], {"dice": 0.80}, subgroup="roi_1"),
        CaseMetricRecord.from_case_record(case_records[1], {"dice": 0.90}, subgroup="roi_1"),
        CaseMetricRecord.from_case_record(case_records[2], {"dice": 0.60}, subgroup="roi_1"),
        CaseMetricRecord.from_case_record(case_records[3], {"dice": 0.70}, subgroup="roi_2"),
        CaseMetricRecord.from_case_record(
            case_records[4], {"dice": float("nan")}, subgroup="roi_2", excluded_reason="qc_fail"
        ),
    ]
    assert metric_records[0].site_id == "site_A"
    assert metric_records[0].subgroup == "roi_1"
    assert metric_records[0].case_ref == CaseRef(case_id="C01", timepoint="tp01", lesion_id="L1")

    # Strict RFC-8259 JSON serialization on CaseMetricRecord (even with NaN metric).
    rec_json = json.dumps(metric_records[4].to_dict(), allow_nan=False)
    rec_payload = json.loads(rec_json)
    assert rec_payload["site_id"] == "site_B"
    assert rec_payload["subgroup"] == "roi_2"
    assert rec_payload["metrics"]["dice"] is None

    cohort = aggregate_cohort_metrics(metric_records, n_bootstrap=100, seed=0)
    assert sorted(cohort.by_site.keys()) == ["site_A", "site_B"]
    assert sorted(cohort.by_subgroup.keys()) == ["roi_1", "roi_2"]
    assert cohort.by_site["site_A"]["dice"].mean == pytest.approx(0.85)
    assert cohort.by_site["site_B"]["dice"].mean == pytest.approx(0.65)
    assert cohort.by_subgroup["roi_1"]["dice"].mean == pytest.approx((0.80 + 0.90 + 0.60) / 3.0)
    assert cohort.by_subgroup["roi_2"]["dice"].mean == pytest.approx(0.70)

    cohort_dict = cohort.to_dict()
    cohort_json = json.dumps(cohort_dict, allow_nan=False)
    assert "by_site" in cohort_dict
    assert "site_A" in cohort_dict["by_site"]
    assert "PAT_RAW_" not in cohort_json

    # Backward compatibility when site_id is None.
    no_site_records = [
        CaseMetricRecord(CaseRef(case_id="N1"), "PAT_HIDDEN_1", {"dice": 0.75}, subgroup="g1"),
        CaseMetricRecord(CaseRef(case_id="N2"), "PAT_HIDDEN_2", {"dice": 0.85}, subgroup="g1"),
    ]
    no_site_cohort = aggregate_cohort_metrics(no_site_records, n_bootstrap=50, seed=0)
    assert dict(no_site_cohort.by_site) == {}
    no_site_dict = no_site_cohort.to_dict()
    assert "by_site" not in no_site_dict
    no_site_json = json.dumps(no_site_dict, allow_nan=False)
    assert "PAT_HIDDEN_" not in no_site_json

    # Validation checks.
    with pytest.raises(ContractViolationError, match="site_id"):
        CaseMetricRecord(CaseRef(case_id="X1"), "P1", {"dice": 0.5}, site_id="bad site!")
    with pytest.raises(ContractViolationError, match="string or None"):
        CaseMetricRecord(CaseRef(case_id="X2"), "P2", {"dice": 0.5}, site_id=123)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="CaseRecord"):
        CaseMetricRecord.from_case_record("not-a-record", {"dice": 0.5})  # type: ignore[arg-type]


def test_aud41_top_level_export_parity_and_flagship_symbols() -> None:
    public_attrs = {
        name
        for name, value in vars(pynumbra).items()
        if not name.startswith("_")
        and name != "annotations"
        and not isinstance(value, types.ModuleType)
    }
    all_non_module = set(pynumbra.__all__) - {"__version__", "errors"}
    assert public_attrs == all_non_module
    assert not hasattr(pynumbra, "package_version")

    report_mod = importlib.import_module("pynumbra.artifacts.report")
    manifest_mod = importlib.import_module("pynumbra.artifacts.manifest")
    findings_mod = importlib.import_module("pynumbra.core.findings")
    image_mod = importlib.import_module("pynumbra.core.image")
    datasets_mod = importlib.import_module("pynumbra.imaging.datasets")

    expected_exports = {
        "AuditReport": (AuditReport, report_mod.AuditReport),
        "build_audit_report": (build_audit_report, report_mod.build_audit_report),
        "write_audit_report_json": (write_audit_report_json, report_mod.write_audit_report_json),
        "write_audit_report_markdown": (
            write_audit_report_markdown,
            report_mod.write_audit_report_markdown,
        ),
        "write_audit_report_csv_dir": (
            write_audit_report_csv_dir,
            report_mod.write_audit_report_csv_dir,
        ),
        "CaseManifest": (CaseManifest, manifest_mod.CaseManifest),
        "Finding": (Finding, findings_mod.Finding),
        "ProcessingStep": (ProcessingStep, image_mod.ProcessingStep),
        "load_cohort_csv": (load_cohort_csv, datasets_mod.load_cohort_csv),
        "TabularCohort": (TabularCohort, datasets_mod.TabularCohort),
    }
    for name, (top_obj, canonical_obj) in expected_exports.items():
        assert name in pynumbra.__all__
        assert getattr(pynumbra, name) is canonical_obj
        assert top_obj is canonical_obj


def test_ca001_occlusion_preserves_float64_and_wide_int_collection_precision() -> None:
    torch = pytest.importorskip("torch")
    geom = _make_geom((2, 3, 4))

    val_a = 100.0 + 1e-6
    val_b = 100.5 - 3e-7
    img_a = SpatialImage(
        array=np.full((2, 3, 4), val_a, dtype=np.float64),
        geometry=geom,
        intensity_unit="a.u.",
    )
    img_b = SpatialImage(
        array=np.full((2, 3, 4), val_b, dtype=np.float64),
        geometry=geom,
        intensity_unit="a.u.",
    )
    seq_f64 = [img_a, img_b]
    map_f64 = {"ch_a": img_a, "ch_b": img_b}
    arr_f64 = np.stack([img_a.array, img_b.array], axis=0)

    class SumModule(torch.nn.Module):
        def forward(self, x: Any) -> Any:
            return x.sum(dim=1, keepdim=True)

    adapter = PyTorchModelAdapter(
        SumModule(),
        name="pt-f64-sum",
        task=ModelTask.SEGMENTATION,
        output_name="out",
        dtype="float64",
    )
    target = TargetSpec(output_name="out", source="logits", class_index=0, reduction="mean")
    mask = np.zeros((2, 3, 4), dtype=np.bool_)
    mask[0, 1, 2] = True

    res_arr = run_occlusion_intervention(adapter, arr_f64, target, mask, fill_value=(val_a, val_b))
    res_seq = run_occlusion_intervention(adapter, seq_f64, target, mask, fill_value=(val_a, val_b))
    res_map = run_occlusion_intervention(adapter, map_f64, target, mask, fill_value=(val_a, val_b))
    assert res_arr.metrics["target_delta"] == 0.0
    assert res_seq.metrics["target_delta"] == 0.0
    assert res_map.metrics["target_delta"] == 0.0
    assert res_seq.metrics["baseline_target"] == res_arr.metrics["baseline_target"]
    assert res_map.metrics["baseline_target"] == res_arr.metrics["baseline_target"]

    # Wide-integer int64 collections (> 2**24) also promote to float64 without float32 drift.
    big_a = 16_777_219  # 2**24 + 3 (not exact in float32)
    big_b = 16_777_221
    int_a = SpatialImage(
        array=np.full((2, 3, 4), big_a, dtype=np.int64),
        geometry=geom,
        intensity_unit="counts",
    )
    int_b = SpatialImage(
        array=np.full((2, 3, 4), big_b, dtype=np.int64),
        geometry=geom,
        intensity_unit="counts",
    )
    res_int = run_occlusion_intervention(
        adapter,
        [int_a, int_b],
        target,
        mask,
        fill_value=(float(big_a), float(big_b)),
    )
    assert res_int.metrics["target_delta"] == 0.0


def test_ca002_occlusion_plugin_forwards_fill_value_without_silent_coercion() -> None:
    torch = pytest.importorskip("torch")
    geom = _make_geom((2, 3, 4))
    img_a = SpatialImage(
        array=np.full((2, 3, 4), 1.0, dtype=np.float32),
        geometry=geom,
        intensity_unit="a.u.",
    )
    img_b = SpatialImage(
        array=np.full((2, 3, 4), 2.0, dtype=np.float32),
        geometry=geom,
        intensity_unit="a.u.",
    )
    img_seq = [img_a, img_b]

    class SumModule(torch.nn.Module):
        def forward(self, x: Any) -> Any:
            return x.sum(dim=1, keepdim=True)

    adapter = PyTorchModelAdapter(
        SumModule(),
        name="pt-plugin-fill",
        task=ModelTask.SEGMENTATION,
        output_name="out",
    )
    target = TargetSpec(output_name="out", source="logits", class_index=0, reduction="mean")
    mask = np.zeros((2, 3, 4), dtype=np.bool_)
    mask[0, 0, 0] = True
    plugin = OcclusionInterventionPlugin()

    # NumPy scalar np.float32(5.0) must be honored as 5.0 (not silently coerced to 0.0).
    ok_req = AnalysisRequest(
        method="intervention.occlusion",
        target=target,
        parameters={"fill_value": np.float32(5.0)},  # type: ignore[dict-item]
    )
    ok_res = plugin.run(adapter, img_seq, ok_req, occlusion_mask=mask)
    assert ok_res.request.parameters["fill_value"] == pytest.approx(5.0)
    # 1 voxel out of 24 changes from (1.0 + 2.0) = 3.0 to (5.0 + 5.0) = 10.0 -> delta = 7.0 / 24.0.
    assert ok_res.metrics["target_delta"] == pytest.approx(7.0 / 24.0, abs=1e-6)

    # Unsupported / invalid fill_value types must fail loudly with ContractViolationError.
    for bad_fill in (
        "bad",
        np.bool_(True),
        np.array([5.0, 9.0], dtype=np.float32),
        [1.0],
        [1.0, float("nan")],
        [1.0, float("inf")],
    ):
        bad_req = AnalysisRequest(
            method="intervention.occlusion",
            target=target,
            parameters={"fill_value": bad_fill},  # type: ignore[dict-item]
        )
        with pytest.raises(ContractViolationError, match="fill_value"):
            plugin.run(adapter, img_seq, bad_req, occlusion_mask=mask)
