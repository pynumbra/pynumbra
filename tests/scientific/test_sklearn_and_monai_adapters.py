# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest

from pynumbra import (
    CaseRef,
    FeatureTable,
    ModelCapability,
    ModelTask,
    MonaiSlidingWindowAdapter,
    MultimodalCase,
    ScikitLearnModelAdapter,
    SpatialGeometry,
    SpatialImage,
    TargetSpec,
)
from pynumbra.errors import CapabilityError, ContractViolationError, InputError


def test_sklearn_adapter_parity_pipeline_and_guardrails() -> None:
    pytest.importorskip("sklearn")
    sk_linear = importlib.import_module("sklearn.linear_model")
    sk_impute = importlib.import_module("sklearn.impute")
    sk_pipe = importlib.import_module("sklearn.pipeline")

    rng = np.random.default_rng(7)
    x_train = rng.normal(size=(40, 3))
    y_train = (1.2 * x_train[:, 0] - 0.8 * x_train[:, 1] > 0.0).astype(np.int64)

    unfitted = sk_linear.LogisticRegression()
    with pytest.raises(ContractViolationError, match="not fitted"):
        ScikitLearnModelAdapter(unfitted, name="unfitted", task=ModelTask.CLASSIFICATION)

    clf = sk_linear.LogisticRegression().fit(x_train, y_train)
    adapter = ScikitLearnModelAdapter(
        clf,
        name="lr-clinical",
        task=ModelTask.CLASSIFICATION,
        feature_names=("age_z", "dose_z", "mut"),
    )
    assert adapter.capabilities() == frozenset(
        {ModelCapability.PREDICT, ModelCapability.PROBABILITIES, ModelCapability.LOGITS}
    )

    test_tbl = FeatureTable(
        modality="clinical",
        sample_ids=("S1", "S2"),
        patient_ids=("P1", "P2"),
        feature_names=("age_z", "dose_z", "mut"),
        values=np.array([[0.8, -0.5, 1.0], [-1.0, 1.2, 0.0]], dtype=np.float64),
    )
    bundle = adapter.predict(test_tbl, case_ref=CaseRef(case_id="COHORT-TEST"))
    assert np.allclose(bundle.probabilities["output"], clf.predict_proba(test_tbl.values))
    assert np.allclose(bundle.logits["output"], clf.decision_function(test_tbl.values))
    assert bundle.case_ref == CaseRef(case_id="COHORT-TEST")

    # Reject silently permuted feature columns
    wrong_order = test_tbl.select_features(("dose_z", "age_z", "mut"))
    with pytest.raises(ContractViolationError, match="do not match expected feature"):
        adapter.predict(wrong_order)

    # Reject NaN when estimator has no imputer
    with_nan = FeatureTable(
        modality="clinical",
        sample_ids=("S1",),
        patient_ids=("P1",),
        feature_names=("age_z", "dose_z", "mut"),
        values=np.array([[np.nan, 0.1, 1.0]], dtype=np.float64),
    )
    with pytest.raises(InputError, match="imputer"):
        adapter.predict(with_nan)

    # Pipeline with SimpleImputer handles NaN natively and integrates with MultimodalCase
    pipe = sk_pipe.make_pipeline(
        sk_impute.SimpleImputer(strategy="median"),
        sk_linear.LogisticRegression(),
    ).fit(x_train, y_train)
    pipe_adapter = ScikitLearnModelAdapter(
        pipe,
        name="pipe-clinical",
        task=ModelTask.CLASSIFICATION,
        feature_names=("age_z", "dose_z", "mut"),
    )
    case = MultimodalCase(
        case=CaseRef(case_id="P1"),
        expected_modalities=("clinical", "transcriptomics"),
        tables={"clinical": with_nan},
    )
    case_bundle = pipe_adapter.predict_case(case, modality="clinical")
    assert np.allclose(case_bundle.probabilities["output"], pipe.predict_proba(with_nan.values))
    with pytest.raises(InputError, match="missing"):
        pipe_adapter.predict_case(case, modality="transcriptomics")

    # Continuous regression fallback (Ridge has no predict_proba or decision_function)
    reg = sk_linear.Ridge().fit(x_train, x_train[:, 0] * 2.0)
    reg_adapter = ScikitLearnModelAdapter(
        reg,
        name="ridge-reg",
        task=ModelTask.REGRESSION,
        class_names=(),
        metadata={"source": "unit"},
    )
    reg_bundle = reg_adapter.predict(test_tbl.values)
    assert np.allclose(reg_bundle.continuous_maps["output"], reg.predict(test_tbl.values))

    with pytest.raises(InputError, match="predict"):
        ScikitLearnModelAdapter(object(), name="no-pred", task=ModelTask.REGRESSION)
    with pytest.raises(ContractViolationError, match="does not match"):
        ScikitLearnModelAdapter(
            clf, name="bad-fn", task=ModelTask.CLASSIFICATION, feature_names=("a",)
        )
    with pytest.raises(ContractViolationError, match="numeric"):
        reg_adapter.predict(np.array([[True, False, True]]))
    with pytest.raises(InputError, match="2D matrix"):
        reg_adapter.predict(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ContractViolationError, match="expected 3"):
        reg_adapter.predict(np.ones((2, 4)))
    with pytest.raises(ContractViolationError, match="expected_modalities"):
        pipe_adapter.predict_case(case, modality="pet")

    with pytest.raises(CapabilityError):
        adapter.inspect(test_tbl, ("lr",))
    with pytest.raises(CapabilityError):
        adapter.input_gradient(test_tbl, TargetSpec(output_name="output", source="logits"))


def test_monai_sliding_window_adapter_parity_and_guardrails() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")
    monai_nets = importlib.import_module("monai.networks.nets")
    monai_inferers = importlib.import_module("monai.inferers")

    torch.manual_seed(0)
    net = monai_nets.UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(4, 8),
        strides=(2,),
        num_res_units=1,
    )
    net.train()  # Confirm original training mode is restored after inference

    with pytest.raises(ContractViolationError, match="roi_size"):
        MonaiSlidingWindowAdapter(net, name="bad", roi_size=(0, 16, 16))
    with pytest.raises(ContractViolationError, match="sw_batch_size"):
        MonaiSlidingWindowAdapter(net, name="bad", roi_size=(16, 16, 16), sw_batch_size=0)
    with pytest.raises(ContractViolationError, match="overlap"):
        MonaiSlidingWindowAdapter(net, name="bad", roi_size=(16, 16, 16), overlap=1.0)
    with pytest.raises(ContractViolationError, match="blend mode"):
        MonaiSlidingWindowAdapter(
            net,
            name="bad",
            roi_size=(16, 16, 16),
            mode="invalid",  # type: ignore[arg-type]
        )
    with pytest.raises(ContractViolationError, match="apply_softmax and apply_sigmoid"):
        MonaiSlidingWindowAdapter(
            net, name="bad", roi_size=(16, 16, 16), apply_softmax=True, apply_sigmoid=True
        )
    with pytest.raises(InputError, match=r"torch\.nn\.Module"):
        MonaiSlidingWindowAdapter(object(), name="bad", roi_size=(16, 16, 16))

    adapter = MonaiSlidingWindowAdapter(
        net,
        name="monai-unet3d",
        roi_size=(16, 16, 16),
        sw_batch_size=2,
        overlap=0.25,
        mode="gaussian",
        class_names=("bg", "tumor"),
        apply_softmax=True,
    )
    assert adapter.capabilities() == frozenset(
        {ModelCapability.PREDICT, ModelCapability.LOGITS, ModelCapability.PROBABILITIES}
    )

    affine = np.array(
        [
            [0.0, 0.0, 1.0, -10.0],
            [0.0, 1.0, 0.0, -10.0],
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    shape = (24, 32, 32)
    rng = np.random.default_rng(11)
    vol = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    geom = SpatialGeometry(shape=shape, affine=affine)
    img = SpatialImage(array=vol, geometry=geom, intensity_unit="HU")

    bundle = adapter.predict(img, case_ref=CaseRef(case_id="MONAI-01"))
    assert net.training is True
    assert bundle.geometry == geom
    assert bundle.lineage[-1].name == "model.monai_sliding_window"
    assert bundle.lineage[-1].parameters["roi_size"] == [16, 16, 16]

    # Compare bit-close against native monai.inferers.sliding_window_inference
    was_training = bool(net.training)
    net.eval()
    with torch.no_grad():
        x_t: Any = torch.from_numpy(vol[np.newaxis, np.newaxis, ...])
        native_logits = monai_inferers.sliding_window_inference(
            inputs=x_t,
            roi_size=(16, 16, 16),
            sw_batch_size=2,
            predictor=net,
            overlap=0.25,
            mode="gaussian",
        )
        native_probs = torch.softmax(native_logits, dim=1).numpy()
        native_np = native_logits.numpy()
    net.train(was_training)

    assert np.allclose(bundle.logits["output"], native_np, atol=1e-6)
    assert np.allclose(bundle.probabilities["output"], native_probs, atol=1e-6)

    class _DictWrapper(torch.nn.Module):  # type: ignore[misc]
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: Any) -> dict[str, Any]:
            return {"seg": self.inner(x)}

    sig_adapter = MonaiSlidingWindowAdapter(
        _DictWrapper(net),
        name="monai-sigmoid",
        roi_size=(16, 16, 16),
        preprocess=lambda arr: arr * 0.5,
        apply_sigmoid=True,
        metadata={"variant": "dict"},
    )
    sig_bundle = sig_adapter.predict(vol[np.newaxis, np.newaxis, ...])
    assert "seg" in sig_bundle.probabilities
    assert sig_bundle.lineage[0].name == "model.preprocess"

    with pytest.raises(InputError, match=r"3D \(S, R, C\), 4D \(C, S, R, C\), or 5D"):
        sig_adapter.predict(np.zeros((4, 4), dtype=np.float32))

    with pytest.raises(CapabilityError):
        adapter.inspect(img, ("model",))
    with pytest.raises(CapabilityError):
        adapter.input_gradient(
            img, TargetSpec(output_name="output", source="logits", class_index=1)
        )
