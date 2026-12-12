# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import SpatialImage
from pynumbra.errors import CapabilityError, ContractViolationError, InputError
from pynumbra.models import (
    ActivationSummary,
    CallableModelAdapter,
    GradientResult,
    InspectionResult,
    ModelCapability,
    ModelSpec,
    ModelTask,
    PredictionBundle,
    TargetSpec,
)


def _dummy_spatial_image() -> SpatialImage:
    geom = SpatialGeometry(shape=(4, 5, 6), affine=np.eye(4, dtype=np.float64))
    arr = np.arange(120, dtype=np.float32).reshape(4, 5, 6)
    return SpatialImage(array=arr, geometry=geom, intensity_unit="HU")


def test_model_spec_validation_and_capability_negotiation() -> None:
    spec = ModelSpec(
        name="oar_seg_v1",
        adapter="callable",
        framework="python",
        task=ModelTask.SEGMENTATION,
        input_axes=("slice", "row", "column"),
        output_names=("seg",),
        capabilities=frozenset({ModelCapability.PREDICT, ModelCapability.LOGITS}),
        class_names=("background", "parotid"),
        checkpoint_sha256="a" * 64,
        metadata={"window_hu": [-160, 240]},
    )
    assert spec.supports(ModelCapability.PREDICT)
    assert not spec.supports(ModelCapability.ACTIVATIONS)
    spec.require("logits")

    with pytest.raises(CapabilityError, match="activations") as exc_info:
        spec.require(ModelCapability.ACTIVATIONS)
    assert exc_info.value.capability == "activations"
    assert exc_info.value.adapter == "callable"

    as_dict = spec.to_dict()
    assert as_dict["capabilities"] == ["logits", "predict"]
    assert as_dict["task"] == "segmentation"

    with pytest.raises(ContractViolationError, match="PREDICT"):
        ModelSpec(
            name="bad",
            adapter="callable",
            framework="python",
            task="segmentation",  # type: ignore[arg-type]
            input_axes=("slice",),
            output_names=("out",),
            capabilities=frozenset({ModelCapability.LOGITS}),
        )
    with pytest.raises(ContractViolationError, match="checkpoint_sha256"):
        ModelSpec(
            name="bad",
            adapter="callable",
            framework="python",
            task=ModelTask.SEGMENTATION,
            input_axes=("slice",),
            output_names=("out",),
            capabilities=frozenset({ModelCapability.PREDICT}),
            checkpoint_sha256="not-a-sha256",
        )


def test_prediction_bundle_rejects_logits_stored_as_probabilities() -> None:
    with pytest.raises(ContractViolationError, match="probabilities"):
        PredictionBundle(
            model_name="m1",
            task=ModelTask.SEGMENTATION,
            probabilities={"out": np.array([-3.2, 4.7], dtype=np.float32)},
        )

    with pytest.raises(ContractViolationError, match="non-finite"):
        PredictionBundle(
            model_name="m1",
            task=ModelTask.SEGMENTATION,
            probabilities={"out": np.array([0.2, np.nan], dtype=np.float32)},
        )

    with pytest.raises(ContractViolationError, match="bool dtype"):
        PredictionBundle(
            model_name="m1",
            task=ModelTask.SEGMENTATION,
            masks={"mask": np.array([0, 1], dtype=np.uint8)},  # type: ignore[dict-item]
        )

    with pytest.raises(ContractViolationError, match="at least one array"):
        PredictionBundle(model_name="m1", task=ModelTask.SEGMENTATION)


def test_prediction_bundle_freezes_arrays_and_summarizes_deterministically() -> None:
    geom = SpatialGeometry(shape=(4, 5, 6), affine=np.eye(4, dtype=np.float64))
    probs = np.full((1, 2, 4, 5, 6), 0.5, dtype=np.float32)
    mask = np.zeros((4, 5, 6), dtype=bool)
    mask[1, 2, 3] = True
    bundle = PredictionBundle(
        model_name="m1",
        task=ModelTask.SEGMENTATION,
        probabilities={"probs": probs},
        masks={"pred": mask},
        geometry=geom,
        case_ref=CaseRef(case_id="case_01"),
    )
    assert not bundle.probabilities["probs"].flags.writeable
    assert not bundle.masks["pred"].flags.writeable
    summary = bundle.to_summary_dict()
    assert summary["masks"]["pred"]["true_count"] == 1
    assert summary["probabilities"]["probs"]["mean"] == pytest.approx(0.5)
    assert len(summary["probabilities"]["probs"]["sha256"]) == 64


def test_target_spec_validation_and_roi_provenance() -> None:
    mask = np.zeros((4, 5, 6), dtype=bool)
    mask[1:3, 1:3, 1:3] = True
    target = TargetSpec(
        output_name="seg",
        source="logits",
        class_index=1,
        reduction="mean",
        roi_mask=mask,
        roi_source="ground_truth",
    )
    d = target.to_dict()
    assert d["roi_voxel_count"] == 8
    assert len(d["roi_mask_sha256"]) == 64

    with pytest.raises(ContractViolationError, match="explicit roi_source"):
        TargetSpec(output_name="seg", roi_mask=mask, roi_source="full_volume")

    with pytest.raises(ContractViolationError, match="at least one True voxel"):
        TargetSpec(
            output_name="seg",
            roi_mask=np.zeros((4, 5, 6), dtype=bool),
            roi_source="ground_truth",
        )

    with pytest.raises(ContractViolationError, match="voxel_index"):
        TargetSpec(output_name="seg", reduction="voxel", voxel_index=None)

    with pytest.raises(ContractViolationError, match="cannot combine roi_mask"):
        TargetSpec(
            output_name="seg",
            reduction="voxel",
            voxel_index=(0, 0, 0),
            roi_mask=mask,
            roi_source="prediction",
        )
    with pytest.raises(ContractViolationError, match="non-empty"):
        TargetSpec(output_name="")
    with pytest.raises(ContractViolationError, match=r"TargetSpec\.source"):
        TargetSpec(output_name="seg", source="bad")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match=r"TargetSpec\.reduction"):
        TargetSpec(output_name="seg", reduction="bad")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match=r"TargetSpec\.roi_source"):
        TargetSpec(output_name="seg", roi_source="bad")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="class_index"):
        TargetSpec(output_name="seg", class_index=-1)
    with pytest.raises(ContractViolationError, match="voxel_index coordinates"):
        TargetSpec(output_name="seg", reduction="voxel", voxel_index=(0, -1, 0))
    with pytest.raises(ContractViolationError, match="only valid when"):
        TargetSpec(output_name="seg", reduction="mean", voxel_index=(0, 0, 0))
    with pytest.raises(ContractViolationError, match="bool dtype"):
        TargetSpec(
            output_name="seg",
            roi_mask=np.ones((4, 5, 6), dtype=np.uint8),  # type: ignore[arg-type]
            roi_source="ground_truth",
        )
    with pytest.raises(ContractViolationError, match="must be 3D"):
        TargetSpec(
            output_name="seg",
            roi_mask=np.ones((4, 5), dtype=bool),
            roi_source="ground_truth",
        )
    with pytest.raises(ContractViolationError, match="must be 'full_volume'"):
        TargetSpec(output_name="seg", roi_mask=None, roi_source="ground_truth")


def test_activation_inspection_and_gradient_result_contracts() -> None:
    bundle = PredictionBundle(
        model_name="m1",
        task=ModelTask.SEGMENTATION,
        logits={"seg": np.zeros((1, 2, 4, 5, 6), dtype=np.float32)},
    )
    act = ActivationSummary(
        layer_name="enc1",
        call_index=0,
        shape=(1, 2, 4, 5, 6),
        dtype="float32",
        nbytes=960,
        mean=0.1,
        std=0.2,
        min=-0.5,
        max=0.9,
        l2_norm=3.0,
        zero_fraction=0.25,
        nonfinite_count=0,
        channel_means=(0.1, 0.2),
        array=np.ones((1, 2, 4, 5, 6), dtype=np.float32),
    )
    assert act.array is not None
    assert not act.array.flags.writeable
    assert act.to_dict()["array_retained"] is True

    insp = InspectionResult(
        prediction=bundle,
        activations=(act,),
        total_captured_nbytes=960,
        total_retained_nbytes=960,
    )
    assert insp.to_dict()["total_retained_nbytes"] == 960

    grad_res = GradientResult(
        prediction=bundle,
        target=TargetSpec(output_name="seg", class_index=0, reduction="sum"),
        target_scalar=1.5,
        input_gradient=np.ones((4, 5, 6), dtype=np.float32),
        gradient_l2_norm=float(np.sqrt(120.0)),
        gradient_max_abs=1.0,
    )
    assert not grad_res.input_gradient.flags.writeable
    assert grad_res.to_summary_dict()["gradient_shape"] == [4, 5, 6]


def test_callable_model_adapter_predicts_and_rejects_introspection() -> None:
    image = _dummy_spatial_image()
    adapter = CallableModelAdapter(
        lambda x: x > 50.0,
        name="threshold_hu50",
        task=ModelTask.SEGMENTATION,
        output_name="foreground",
        output_kind="masks",
    )
    assert adapter.capabilities() == frozenset({ModelCapability.PREDICT})

    pred = adapter.predict(image, case_ref=CaseRef(case_id="case_001"))
    assert pred.geometry == image.geometry
    assert pred.case_ref == CaseRef(case_id="case_001")
    assert pred.masks["foreground"].dtype == np.dtype(np.bool_)
    assert int(np.count_nonzero(pred.masks["foreground"])) == 69

    # Raw array also accepted (geometry None)
    pred_arr = adapter.predict(image.array)
    assert pred_arr.geometry is None

    # Dimension mismatch rejected explicitly
    with pytest.raises(InputError, match="expects 3D input"):
        adapter.predict(np.zeros((4, 5), dtype=np.float32))

    # Prediction-only adapter rejects introspection and gradient requests explicitly
    with pytest.raises(CapabilityError, match="activations"):
        adapter.inspect(image, ["layer1"])
    with pytest.raises(CapabilityError, match="gradients"):
        adapter.input_gradient(image, TargetSpec(output_name="foreground", reduction="sum"))


def test_callable_adapter_logits_probabilities_continuous_and_validation() -> None:
    image = _dummy_spatial_image()
    prob_adapter = CallableModelAdapter(
        lambda x: {"p": np.clip(x / 200.0, 0.0, 1.0)},
        name="prob_net",
        task=ModelTask.CLASSIFICATION,
        output_name="p",
        output_kind="probabilities",
        metadata={"nested": {"k": [1, 2, True, None]}},
    )
    assert prob_adapter.capabilities() == frozenset(
        {ModelCapability.PREDICT, ModelCapability.PROBABILITIES}
    )
    prob_bundle = prob_adapter.predict(image)
    assert float(np.max(prob_bundle.probabilities["p"])) <= 1.0

    logit_adapter = CallableModelAdapter(
        lambda x: x * 0.5,
        name="logit_net",
        task=ModelTask.REGRESSION,
        output_name="reg",
        output_kind="logits",
    )
    assert logit_adapter.capabilities() == frozenset(
        {ModelCapability.PREDICT, ModelCapability.LOGITS}
    )
    logit_bundle = logit_adapter.predict(image)
    assert "reg" in logit_bundle.to_summary_dict()["logits"]

    with pytest.raises(InputError, match="callable"):
        CallableModelAdapter("not_callable", name="x", task=ModelTask.REGRESSION)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="output_kind"):
        CallableModelAdapter(
            lambda x: x,
            name="x",
            task=ModelTask.REGRESSION,
            output_kind="bad",  # type: ignore[arg-type]
        )

    with pytest.raises(ContractViolationError, match="JSON-serializable"):
        ModelSpec(
            name="bad_meta",
            adapter="callable",
            framework="python",
            task=ModelTask.REGRESSION,
            input_axes=("slice",),
            output_names=("out",),
            capabilities=frozenset({ModelCapability.PREDICT}),
            metadata={"obj": object()},  # type: ignore[dict-item]
        )
    with pytest.raises(ContractViolationError, match="call_index"):
        ActivationSummary(
            layer_name="a",
            call_index=-1,
            shape=(1,),
            dtype="float32",
            nbytes=4,
            mean=0.0,
            std=0.0,
            min=0.0,
            max=0.0,
            l2_norm=0.0,
            zero_fraction=0.0,
            nonfinite_count=0,
        )
